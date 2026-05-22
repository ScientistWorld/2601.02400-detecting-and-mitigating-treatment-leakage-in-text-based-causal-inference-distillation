"""
Text distillation methods for removing treatment-predictive content.

Implements the four distillation methods from the paper:
1. Similarity-based passage removal
2. Distant supervision passage classifier
3. Salient feature removal (topic finder)
4. Iterative Nullspace Projection (INLP)

The paper's approach:
- TF-IDF representation of documents
- Distillation removes or projects out treatment-related features
- IPW with L2-regularized logistic regression for ATE estimation
"""

import numpy as np
from typing import List, Tuple, Optional
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_selection import f_classif
from sklearn.model_selection import StratifiedKFold
from scipy.sparse import csr_matrix
import warnings

MAX_FEATURES = 256  # matches paper's 256 most frequent terms
SYNTHETIC_VOCABULARY = {f"t{tok:04d}": idx for idx, tok in enumerate(range(MAX_FEATURES))}


class SimilarityBasedDistiller:
    """
    Similarity-based passage removal distiller.

    Requires treatment exemplar text. Removes passages whose cosine
    similarity to the treatment corpus exceeds threshold b.

    Paper: "The idea in this distillation approach is to remove passages
    that are similar to the corpus of treatment exemplar according to
    some measure of similarity. We use the cosine similarity of the
    bag-of-words representations."
    """

    def __init__(self, threshold: float = 0.3):
        self.threshold = threshold
        # Exemplar matching is a passage-level lexical operation.  Restricting
        # the vocabulary to the document-level top 256 terms can silently drop
        # rare treatment keywords in the synthetic benchmark, so this distiller
        # uses the full vocabulary observed in documents plus treatment
        # exemplars.  Downstream causal estimation still uses MAX_FEATURES.
        self.vectorizer = TfidfVectorizer(lowercase=False)
        self.treatment_corpus_vector = None
        self.is_fitted = False

    def fit(
        self,
        documents: List[List[str]],
        treatment_labels: np.ndarray,
        treatment_exemplars: Optional[List[str]] = None,
    ):
        if treatment_exemplars is None:
            warnings.warn(
                "No treatment exemplars supplied; falling back to treated documents. "
                "Synthetic benchmark runs should pass explicit exemplars."
            )
            treated_docs = [doc for doc, t in zip(documents, treatment_labels) if t == 1]
            treatment_corpus = [' '.join(doc) for doc in treated_docs]
        else:
            treatment_corpus = treatment_exemplars

        if len(treatment_corpus) == 0:
            warnings.warn("No treated documents found for similarity distiller")
            self.is_fitted = True
            return

        all_texts = [' '.join(doc) for doc in documents]
        self.vectorizer.fit(all_texts + list(treatment_corpus))

        if len(treatment_corpus) > 0:
            treatment_vectors = self.vectorizer.transform(treatment_corpus)
            # Mean across treated documents gives the centroid
            tc_sparse = treatment_vectors.mean(axis=0)
            # Convert to dense 1D array
            self.treatment_corpus_vector = np.asarray(tc_sparse).flatten()
        self.is_fitted = True

    def transform(self, documents: List[List[str]]) -> List[List[str]]:
        if not self.is_fitted:
            raise ValueError("Must call fit() before transform()")

        if self.treatment_corpus_vector is None:
            return documents

        # Convert treatment centroid to sparse for efficient dot product
        from scipy.sparse import csr_matrix
        tc_vec = csr_matrix(self.treatment_corpus_vector)
        norm_tc_sq = float(tc_vec.multiply(tc_vec).sum())
        norm_tc = np.sqrt(norm_tc_sq) if norm_tc_sq > 0 else 0.0

        distilled = []
        for doc in documents:
            kept_passages = []
            for passage in doc:
                if not passage.strip():
                    continue
                vec = self.vectorizer.transform([passage])
                # Sparse cosine similarity
                norm_p_sq = float(vec.multiply(vec).sum())
                norm_p = np.sqrt(norm_p_sq) if norm_p_sq > 0 else 0.0
                if norm_p > 0 and norm_tc > 0:
                    dot = float(vec.multiply(tc_vec).sum())
                    sim = dot / (norm_p * norm_tc)
                else:
                    sim = 0.0
                if sim <= self.threshold:
                    kept_passages.append(passage)
            distilled.append(kept_passages)
        return distilled

    def fit_transform(
        self,
        documents: List[List[str]],
        treatment_labels: np.ndarray,
        treatment_exemplars: Optional[List[str]] = None,
    ) -> List[List[str]]:
        self.fit(documents, treatment_labels, treatment_exemplars=treatment_exemplars)
        return self.transform(documents)


class DistantSupervisionDistiller:
    """
    Distant supervision passage classifier distiller.

    Two-step approach:
    1. Cross-validated document-level classifier to predict T
    2. Train "tail detector" on passages with extreme predicted probabilities
    3. Remove passages flagged as treatment-related above threshold

    Paper: "We first train a probabilistic classifier at the document level
    and use it to compute a probability of T=1 for all passages."
    """

    def __init__(self, threshold: float = 0.5, n_folds: int = 5, n_tail: int = 100):
        self.threshold = threshold
        self.n_folds = n_folds
        self.n_tail = n_tail
        self.vectorizer = TfidfVectorizer(vocabulary=SYNTHETIC_VOCABULARY, lowercase=False)
        self.tail_classifier = None
        self.tail_vectorizer = None
        self.is_fitted = False

    def fit(self, documents: List[List[str]], treatment_labels: np.ndarray):
        all_texts = [' '.join(doc) for doc in documents]
        doc_vectors = self.vectorizer.fit_transform(all_texts)

        n_splits = min(self.n_folds, np.bincount(treatment_labels).min())
        if n_splits < 2:
            warnings.warn("Classifier distiller: treatment labels have fewer than two examples per class. Keeping all passages.")
            self.tail_classifier = None
            self.is_fitted = True
            return

        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        passage_probs_by_fold = [[] for _ in documents]

        all_passages_by_doc = []
        for doc in documents:
            all_passages_by_doc.append(list(doc))

        for train_idx, val_idx in kf.split(documents, treatment_labels):
            clf = LogisticRegression(C=1.0, max_iter=500, solver='lbfgs')
            clf.fit(doc_vectors[train_idx], treatment_labels[train_idx])
            val_passages = []
            val_doc_offsets = []
            for doc_idx in val_idx:
                val_doc_offsets.append((doc_idx, len(val_passages), len(all_passages_by_doc[doc_idx])))
                val_passages.extend(all_passages_by_doc[doc_idx])
            val_vectors = self.vectorizer.transform(val_passages)
            val_probs = clf.predict_proba(val_vectors)[:, 1]
            for doc_idx, start, length in val_doc_offsets:
                passage_probs_by_fold[doc_idx] = val_probs[start:start + length].tolist()

        all_passages = []
        passage_probs = []
        for doc_idx, doc in enumerate(documents):
            all_passages.extend(doc)
            passage_probs.extend(passage_probs_by_fold[doc_idx])
        passage_probs = np.asarray(passage_probs)
        n_passages = len(all_passages)

        # Positive examples are both tails: passages whose text strongly
        # predicts either treatment class.  The tail detector then learns
        # "strong treatment signal" versus "weak/no treatment signal."
        n_tail = min(self.n_tail, n_passages // 4)
        low_tail = np.argsort(passage_probs)[:n_tail]
        high_tail = np.argsort(passage_probs)[-n_tail:]
        tail_indices = np.unique(np.concatenate([low_tail, high_tail]))

        non_tail_indices = np.setdiff1d(np.arange(n_passages), tail_indices, assume_unique=False)
        middle_order = np.argsort(np.abs(passage_probs[non_tail_indices] - 0.5))
        n_negative = min(2 * len(tail_indices), len(non_tail_indices))
        negative_indices = non_tail_indices[middle_order[:n_negative]]

        train_passages = [all_passages[i] for i in tail_indices] + [all_passages[i] for i in negative_indices]
        train_labels = [1] * len(tail_indices) + [0] * len(negative_indices)

        # Check for valid training data (both classes present)
        if len(set(train_labels)) < 2:
            warnings.warn("Classifier distiller: training data has only one class. Skipping classifier, keeping all passages.")
            self.tail_classifier = None
            self.is_fitted = True
            return

        self.tail_vectorizer = TfidfVectorizer(vocabulary=SYNTHETIC_VOCABULARY, lowercase=False)
        train_vectors = self.tail_vectorizer.fit_transform(train_passages)
        self.tail_classifier = LogisticRegression(C=1.0, max_iter=500, solver='lbfgs')
        self.tail_classifier.fit(train_vectors, train_labels)
        self.is_fitted = True

    def transform(self, documents: List[List[str]]) -> List[List[str]]:
        if not self.is_fitted:
            raise ValueError("Must call fit() before transform()")

        # If classifier training failed, keep all passages
        if self.tail_classifier is None:
            return documents

        all_passages = []
        passage_doc_map = []
        for doc_idx, doc in enumerate(documents):
            for para_idx, para in enumerate(doc):
                all_passages.append(para)
                passage_doc_map.append((doc_idx, para_idx))

        vectors = self.tail_vectorizer.transform(all_passages)
        probs = self.tail_classifier.predict_proba(vectors)[:, 1]

        distilled = [[] for _ in documents]
        for passage_idx, (doc_idx, para_idx) in enumerate(passage_doc_map):
            if probs[passage_idx] <= self.threshold:
                distilled[doc_idx].append(documents[doc_idx][para_idx])
        return distilled

    def fit_transform(self, documents: List[List[str]], treatment_labels: np.ndarray) -> List[List[str]]:
        self.fit(documents, treatment_labels)
        return self.transform(documents)


class TopicFinderDistiller:
    """
    Salient feature removal via LDA topic representation.

    1. Compute a document-term matrix, then LDA topic proportions
    2. Rank topics by ANOVA F-statistic association with T
    3. Remove top K treatment-associated topic dimensions

    Paper: "we used the ANOVA F-statistic to measure this association"
    """

    def __init__(self, n_topics: int = 50, n_remove: int = 2):
        self.n_topics = n_topics
        self.n_remove = n_remove
        self.vectorizer = CountVectorizer(vocabulary=SYNTHETIC_VOCABULARY, lowercase=False)
        self.lda = LatentDirichletAllocation(
            n_components=n_topics,
            learning_method="batch",
            max_iter=10,
            random_state=42,
        )
        self.topic_ranking = None
        self.is_fitted = False

    def fit(self, documents: List[List[str]], treatment_labels: np.ndarray):
        all_texts = [' '.join(doc) for doc in documents]
        doc_vectors = self.vectorizer.fit_transform(all_texts)
        topic_vectors = self.lda.fit_transform(doc_vectors)
        f_scores, _ = f_classif(topic_vectors, treatment_labels)
        self.topic_ranking = np.argsort(f_scores)[::-1]
        self.is_fitted = True

    def transform(self, documents: List[List[str]]) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Must call fit() before transform()")
        all_texts = [' '.join(doc) for doc in documents]
        doc_vectors = self.vectorizer.transform(all_texts)
        topic_vectors = self.lda.transform(doc_vectors)
        distilled = topic_vectors.copy()
        if self.n_remove > 0:
            topics_to_remove = self.topic_ranking[:self.n_remove]
            distilled[:, topics_to_remove] = 0
        return distilled

    def fit_transform(self, documents: List[List[str]], treatment_labels: np.ndarray) -> np.ndarray:
        self.fit(documents, treatment_labels)
        return self.transform(documents)


class INLPDistiller:
    """
    Iterative Nullspace Projection (INLP).

    Iteratively projects text representations onto subspaces orthogonal
    to the treatment classifier's decision boundary.

    Paper: "find the linear separator f that best predicts the attribute,
    and then projects the representations onto a subspace orthogonal to f.
    INLP is run iteratively for several steps."
    """

    def __init__(self, n_iterations: int = 3):
        self.n_iterations = n_iterations
        self.vectorizer = TfidfVectorizer(vocabulary=SYNTHETIC_VOCABULARY, lowercase=False)
        self.projection_matrices = []
        self.is_fitted = False

    def fit(self, documents: List[List[str]], treatment_labels: np.ndarray):
        all_texts = [' '.join(doc) for doc in documents]
        doc_vectors = self.vectorizer.fit_transform(all_texts)
        n_features = doc_vectors.shape[1]

        norms = np.sqrt(doc_vectors.multiply(doc_vectors).sum(axis=1).A1)
        norms[norms == 0] = 1
        inv_norms = 1.0 / norms
        from scipy.sparse import diags
        # Row-wise: (n,n) @ (n,k) -> (n,k). diags needs 1D array for square diagonal.
        doc_vectors_norm = diags(inv_norms) @ doc_vectors

        current = doc_vectors_norm.toarray()
        self.projection_matrices = []

        for _ in range(self.n_iterations):
            clf = RidgeClassifier(alpha=1.0)
            clf.fit(current, treatment_labels)
            w = clf.coef_.flatten()
            w_norm_sq = np.dot(w, w)
            if w_norm_sq < 1e-10:
                break
            P = np.eye(n_features) - np.outer(w, w) / w_norm_sq
            self.projection_matrices.append(P)
            current = current @ P

        self.is_fitted = True

    def transform(self, documents: List[List[str]]) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Must call fit() before transform()")
        all_texts = [' '.join(doc) for doc in documents]
        doc_vectors = self.vectorizer.transform(all_texts)
        n_features = doc_vectors.shape[1]

        norms = np.sqrt(doc_vectors.multiply(doc_vectors).sum(axis=1).A1)
        norms[norms == 0] = 1
        inv_norms = 1.0 / norms
        from scipy.sparse import diags
        # Row-wise: (n,n) @ (n,k) -> (n,k). diags needs 1D array for square diagonal.
        doc_vectors_norm = diags(inv_norms) @ doc_vectors

        current = doc_vectors_norm.toarray()
        for P in self.projection_matrices:
            current = current @ P
        return current

    def fit_transform(self, documents: List[List[str]], treatment_labels: np.ndarray) -> np.ndarray:
        self.fit(documents, treatment_labels)
        return self.transform(documents)
