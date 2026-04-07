"""
Text distillation methods for removing treatment-predictive content.

Implements the four distillation methods from the paper:
1. Similarity-based passage removal
2. Distant supervision passage classifier
3. Salient feature removal (topic finder)
4. Iterative Nullspace Projection (INLP)
"""

import numpy as np
from typing import List, Tuple, Optional, Callable
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from scipy.sparse import csr_matrix, vstack
import warnings

# Number of topics for LDA-style removal
N_TOPICS = 10
MAX_FEATURES = 512


class SimilarityBasedDistiller:
    """
    Similarity-based passage removal distiller.

    Requires treatment exemplar text. Removes passages whose cosine
    similarity to the treatment corpus exceeds threshold b.
    """

    def __init__(self, threshold: float = 0.3, vectorizer=None):
        """
        Args:
            threshold: Cosine similarity threshold b (0-1). Higher = more aggressive removal.
            vectorizer: Optional pre-fitted TfidfVectorizer
        """
        self.threshold = threshold
        self.vectorizer = vectorizer or TfidfVectorizer(
            max_features=MAX_FEATURES, lowercase=False
        )
        self.treatment_corpus_vector = None
        self.is_fitted = False

    def fit(self, documents: List[List[str]], treatment_labels: np.ndarray):
        """
        Fit the distiller.

        Args:
            documents: List of documents, each a list of paragraph strings
            treatment_labels: Binary treatment labels (0/1) for each document
        """
        # Build treatment corpus from treated documents
        treated_docs = [doc for doc, t in zip(documents, treatment_labels) if t == 1]
        treatment_corpus = [' '.join(doc) for doc in treated_docs]

        if len(treatment_corpus) == 0:
            warnings.warn("No treated documents found for similarity distiller")
            self.is_fitted = True
            return

        # Fit vectorizer and compute treatment corpus centroid
        all_texts = [' '.join(doc) for doc in documents]
        self.vectorizer.fit(all_texts)

        treatment_vectors = self.vectorizer.transform(treatment_corpus)
        self.treatment_corpus_vector = treatment_vectors.mean(axis=0)
        self.is_fitted = True

    def transform(self, documents: List[List[str]]) -> List[List[str]]:
        """
        Remove passages similar to treatment corpus.

        Returns distilled documents with passages removed.
        """
        if not self.is_fitted:
            raise ValueError("Must call fit() before transform()")

        if self.treatment_corpus_vector is None:
            return documents

        distilled = []
        for doc in documents:
            kept_passages = []
            for passage in doc:
                if not passage.strip():
                    continue
                vec = self.vectorizer.transform([passage])
                # Cosine similarity
                norm_passage = np.sqrt(vec.multiply(vec).sum())
                norm_treatment = np.sqrt(
                    np.multiply(self.treatment_corpus_vector, self.treatment_corpus_vector).sum()
                )
                if norm_passage > 0 and norm_treatment > 0:
                    sim = float(
                        vec.multiply(self.treatment_corpus_vector).sum() /
                        (norm_passage * norm_treatment)
                    )
                else:
                    sim = 0.0

                if sim <= self.threshold:
                    kept_passages.append(passage)
            distilled.append(kept_passages)

        return distilled

    def fit_transform(self, documents: List[List[str]], treatment_labels: np.ndarray) -> List[List[str]]:
        self.fit(documents, treatment_labels)
        return self.transform(documents)


class DistantSupervisionDistiller:
    """
    Distant supervision passage classifier distiller.

    Two-step approach:
    1. Train document-level classifier to predict T, use it to score passages
    2. Train "tail detector" on passages with extreme predicted probabilities
    3. Remove passages flagged as treatment-related above threshold
    """

    def __init__(self, threshold: float = 0.5, n_folds: int = 5, n_tail: int = 100):
        """
        Args:
            threshold: Probability threshold for removal (0-1). Higher = more aggressive.
            n_folds: Number of folds for cross-validation
            n_tail: Number of tail passages per class for classifier training
        """
        self.threshold = threshold
        self.n_folds = n_folds
        self.n_tail = n_tail
        self.vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, lowercase=False)
        self.tail_classifier = None
        self.is_fitted = False

    def fit(self, documents: List[List[str]], treatment_labels: np.ndarray):
        """Fit the distant supervision classifier."""
        # Step 1: Cross-validated document-level predictions
        all_texts = [' '.join(doc) for doc in documents]
        doc_vectors = self.vectorizer.fit_transform(all_texts)

        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=42)
        passage_probs = np.zeros(len(documents))

        for train_idx, val_idx in kf.split(documents):
            # Train on training fold
            X_train = doc_vectors[train_idx]
            y_train = treatment_labels[train_idx]

            clf = LogisticRegression(C=1.0, max_iter=500, solver='lbfgs')
            clf.fit(X_train, y_train)

            # Predict on validation fold
            X_val = doc_vectors[val_idx]
            probs = clf.predict_proba(X_val)[:, 1]
            passage_probs[val_idx] = probs

        # Step 2: Identify tail passages
        # Get passage-level probabilities (same as document probability for simplicity)
        paragraph_probs = []
        for doc_idx, doc in enumerate(documents):
            for _ in doc:
                paragraph_probs.append(passage_probs[doc_idx])
        paragraph_probs = np.array(paragraph_probs)

        # Select tail passages
        sorted_indices = np.argsort(np.abs(paragraph_probs - 0.5))[::-1]
        tail_indices = sorted_indices[: 2 * self.n_tail]

        # Create passage-level dataset for tail detector
        all_passages = []
        for doc in documents:
            all_passages.extend(doc)
        all_passages = np.array(all_passages)

        tail_passages = all_passages[tail_indices]
        tail_labels = (paragraph_probs[tail_indices] > 0.5).astype(int)

        # Sample non-tail passages as negative examples
        non_tail_mask = np.ones(len(all_passages), dtype=bool)
        non_tail_mask[tail_indices] = False
        non_tail_passages = all_passages[non_tail_mask]
        non_tail_probs = paragraph_probs[non_tail_mask]

        # Sample balanced negatives from middle of distribution
        middle_mask = (non_tail_probs > 0.3) & (non_tail_probs < 0.7)
        middle_passages = non_tail_passages[middle_mask]
        if len(middle_passages) > self.n_tail:
            sample_idx = np.random.choice(len(middle_passages), self.n_tail, replace=False)
            sampled_neg = middle_passages[sample_idx]
        else:
            sampled_neg = middle_passages

        # Train tail detector
        train_passages = list(tail_passages) + list(sampled_neg)
        train_labels = list(tail_labels) + [0] * len(sampled_neg)

        # Fit vectorizer on all passages
        self.tail_vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, lowercase=False)
        train_vectors = self.tail_vectorizer.fit_transform(train_passages)

        self.tail_classifier = LogisticRegression(C=1.0, max_iter=500, solver='lbfgs')
        self.tail_classifier.fit(train_vectors, train_labels)
        self.is_fitted = True

    def transform(self, documents: List[List[str]]) -> List[List[str]]:
        """Remove passages flagged as treatment-related."""
        if not self.is_fitted:
            raise ValueError("Must call fit() before transform()")

        all_passages = []
        passage_doc_map = []  # (doc_idx, para_idx) for each passage
        for doc_idx, doc in enumerate(documents):
            for para_idx, para in enumerate(doc):
                all_passages.append(para)
                passage_doc_map.append((doc_idx, para_idx))

        vectors = self.tail_vectorizer.transform(all_passages)
        probs = self.tail_classifier.predict_proba(vectors)[:, 1]

        # Build distilled documents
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
    Salient feature removal via topic-based representation.

    Computes topic representations, ranks topics by ANOVA F-statistic
    association with T, removes top K topics.
    """

    def __init__(self, n_topics: int = N_TOPICS, n_remove: int = 2, vectorizer=None):
        """
        Args:
            n_topics: Number of SVD dimensions (topics) to compute
            n_remove: Number of top treatment-associated topics to remove
            vectorizer: Optional pre-fitted TfidfVectorizer
        """
        self.n_topics = n_topics
        self.n_remove = n_remove
        self.vectorizer = vectorizer or TfidfVectorizer(max_features=MAX_FEATURES, lowercase=False)
        self.svd = TruncatedSVD(n_components=n_topics, random_state=42)
        self.topic_ranking = None
        self.is_fitted = False

    def fit(self, documents: List[List[str]], treatment_labels: np.ndarray):
        """Rank topics by treatment association using ANOVA F-statistic."""
        all_texts = [' '.join(doc) for doc in documents]
        doc_vectors = self.vectorizer.fit_transform(all_texts)

        # Project to topic space
        topic_vectors = self.svd.fit_transform(doc_vectors)

        # ANOVA F-statistic for each topic dimension
        from sklearn.feature_selection import f_classif

        f_scores, _ = f_classif(topic_vectors, treatment_labels)
        # Higher F-score = more associated with treatment
        self.topic_ranking = np.argsort(f_scores)[::-1]  # descending by F-score
        self.is_fitted = True

    def transform(self, documents: List[List[str]]) -> np.ndarray:
        """
        Return distilled document-topic matrix.
        Removes top n_remove topics from the representation.
        """
        if not self.is_fitted:
            raise ValueError("Must call fit() before transform()")

        all_texts = [' '.join(doc) for doc in documents]
        doc_vectors = self.vectorizer.transform(all_texts)
        topic_vectors = self.svd.transform(doc_vectors)

        # Zero out removed topic dimensions
        topics_to_remove = self.topic_ranking[:self.n_remove]
        distilled = topic_vectors.copy()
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
    """

    def __init__(self, n_iterations: int = 3, vectorizer=None):
        """
        Args:
            n_iterations: Number of projection iterations (higher = more aggressive)
            vectorizer: Optional pre-fitted TfidfVectorizer
        """
        self.n_iterations = n_iterations
        self.vectorizer = vectorizer or TfidfVectorizer(max_features=MAX_FEATURES, lowercase=False)
        self.projection_matrices = []
        self.is_fitted = False

    def fit(self, documents: List[List[str]], treatment_labels: np.ndarray):
        """Compute iterative projection matrices."""
        all_texts = [' '.join(doc) for doc in documents]
        doc_vectors = self.vectorizer.fit_transform(all_texts)

        # L2 normalize
        norms = np.sqrt(doc_vectors.multiply(doc_vectors).sum(axis=1))
        norms[norms == 0] = 1
        doc_vectors_norm = doc_vectors.multiply(1 / norms)

        current_vectors = doc_vectors_norm.copy()
        self.projection_matrices = []

        for i in range(self.n_iterations):
            # Train a linear classifier
            clf = RidgeClassifier(alpha=1.0)
            clf.fit(current_vectors, treatment_labels)

            # Get the weight vector (decision boundary normal)
            w = clf.coef_.flatten()

            # Project onto orthogonal complement of w
            # P = I - w*w^T / (w^T*w)
            w_norm_sq = np.dot(w, w)
            if w_norm_sq < 1e-10:
                break

            # Convert to dense if sparse
            if hasattr(current_vectors, 'toarray'):
                current_vectors = current_vectors.toarray()

            # Project: v_new = v - (v·w / ||w||^2) * w
            projected = current_vectors - (current_vectors @ w / w_norm_sq)[:, None] * w

            # Compute the projection matrix P = I - ww^T/(w^Tw)
            P = np.eye(current_vectors.shape[1]) - np.outer(w, w) / w_norm_sq
            self.projection_matrices.append(P)

            current_vectors = projected

        self.final_vectorizer_dim = current_vectors.shape[1]
        self.is_fitted = True

    def transform(self, documents: List[List[str]]) -> np.ndarray:
        """Apply iterative projection to document representations."""
        if not self.is_fitted:
            raise ValueError("Must call fit() before transform()")

        all_texts = [' '.join(doc) for doc in documents]
        doc_vectors = self.vectorizer.transform(all_texts)

        # L2 normalize
        norms = np.sqrt(doc_vectors.multiply(doc_vectors).sum(axis=1))
        norms[norms == 0] = 1
        doc_vectors_norm = doc_vectors.multiply(1 / norms)

        # Apply each projection matrix iteratively
        current = doc_vectors_norm.toarray()
        for P in self.projection_matrices:
            current = current @ P

        return current

    def fit_transform(self, documents: List[List[str]], treatment_labels: np.ndarray) -> np.ndarray:
        self.fit(documents, treatment_labels)
        return self.transform(documents)


def get_distiller(name: str, **kwargs):
    """Factory function to get a distiller by name."""
    distillers = {
        'similarity': SimilarityBasedDistiller,
        'classifier': DistantSupervisionDistiller,
        'topic_finder': TopicFinderDistiller,
        'inlp': INLPDistiller,
    }
    if name not in distillers:
        raise ValueError(f"Unknown distiller: {name}. Available: {list(distillers.keys())}")
    return distillers[name](**kwargs)


def compute_stringency_levels(
    distiller_name: str,
    n_levels: int = 5
) -> List[float]:
    """
    Get appropriate stringency levels for each distiller.

    Returns threshold/n_remove/n_iterations values ranging from lenient to stringent.
    """
    if distiller_name == 'similarity':
        # Cosine similarity threshold: 0 = keep all, 1 = remove all
        return np.linspace(0.0, 0.9, n_levels).tolist()
    elif distiller_name == 'classifier':
        # Probability threshold: 0 = remove all, 1 = keep all
        return np.linspace(0.99, 0.01, n_levels).tolist()
    elif distiller_name == 'topic_finder':
        # Number of topics to remove: 0 = none, n_topics = all
        max_remove = N_TOPICS - 1
        return list(range(0, max(max_remove, n_levels)))
    elif distiller_name == 'inlp':
        # Number of iterations: 1 = few, 7 = many
        return list(range(1, min(8, n_levels + 3)))
    else:
        return np.linspace(0, 1, n_levels).tolist()
