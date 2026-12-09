"""The paper's four text distillers (Section 4), on bag-of-words matrices.

1. Similarity-based passage distiller (4.0.2): remove passages whose cosine
   similarity to the treatment exemplars exceeds a threshold b.
2. Distant-supervision passage classifier (4.0.3): cross-validated
   document-level treatment classifier scores every passage; a "tail
   detector" learns to separate the N most extreme passages at each end from
   2N passages sampled from the rest; remove passages it scores above b.
3. Salient feature (topic) distiller (4.0.4): LDA topic proportions, rank
   topics by ANOVA F-statistic with T, remove the K most associated topics.
4. Iterative nullspace projection (4.0.5): repeatedly fit a linear treatment
   classifier on the BoW representation and project onto its nullspace,
   N times.

Each distiller exposes its stringency hyper-parameter so a sweep can reuse one
fit: passage distillers return per-passage scores (threshold applied by the
caller), the topic distiller returns a topic ranking, INLP returns the
representation after every iteration.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from text_features import MAX_FEATURES, Batch, tfidf_top_terms


def _l2_rows(M: sp.csr_matrix) -> sp.csr_matrix:
    norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sp.diags(1.0 / norms) @ M


class SimilarityDistiller:
    """Cosine similarity of each passage to the concatenated treatment exemplars.

    Passages and exemplars are represented as TF-IDF bag-of-words vectors
    (IDF over passages + exemplars; terms present in more than ``max_df`` of
    passages are dropped, the usual stop-word filter).
    """

    def __init__(self, max_df: float = 0.5):
        self.max_df = max_df

    def passage_scores(self, batch: Batch) -> np.ndarray:
        A = sp.vstack([batch.passages, batch.exemplars]).tocsr()
        N = A.shape[0]
        df = np.asarray((A > 0).sum(axis=0)).ravel()
        idf = np.log((1.0 + N) / (1.0 + df)) + 1.0
        idf[df > self.max_df * N] = 0.0  # stop-word filter
        P = _l2_rows((batch.passages @ sp.diags(idf)).tocsr())
        c_T = np.asarray(batch.exemplars.sum(axis=0)).ravel() * idf  # C_T = concatenation
        nrm = np.linalg.norm(c_T)
        if nrm == 0:
            return np.zeros(batch.passages.shape[0])
        return np.asarray(P @ (c_T / nrm)).ravel()


class DistantSupervisionDistiller:
    """Two-step passage classifier trained from document-level labels."""

    def __init__(self, n_folds: int = 5, tail_fraction: float = 0.02, seed: int = 0):
        self.n_folds = n_folds
        self.tail_fraction = tail_fraction
        self.seed = seed

    def passage_scores(self, batch: Batch) -> np.ndarray:
        T = batch.T
        totals = np.asarray(batch.docs.sum(axis=0)).ravel()
        terms = np.sort(np.argsort(-totals, kind="stable")[:MAX_FEATURES])
        tfidf = TfidfTransformer(norm="l2").fit(batch.docs[:, terms])
        D = tfidf.transform(batch.docs[:, terms])
        Pm = tfidf.transform(batch.passages[:, terms]).tocsr()
        n, K = batch.n, batch.K

        # Step 2: cross-validated P(T=1 | passage) from a document classifier.
        probs = np.empty(n * K)
        n_splits = int(min(self.n_folds, np.bincount(T, minlength=2).min()))
        if n_splits < 2:
            return np.zeros(n * K)
        folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        for tr, te in folds.split(np.zeros(n), T):
            clf = LogisticRegression(C=1.0, max_iter=1000)
            clf.fit(D[tr], T[tr])
            rows = (te[:, None] * K + np.arange(K)[None, :]).ravel()
            probs[rows] = clf.predict_proba(Pm[rows])[:, 1]

        # Step 3: N passages at each tail vs 2N sampled from the remainder.
        N = max(10, int(self.tail_fraction * n * K))
        order = np.argsort(probs, kind="stable")
        tails = np.concatenate([order[:N], order[-N:]])
        rest = np.setdiff1d(np.arange(n * K), tails)
        rng = np.random.default_rng(self.seed)
        neg = rng.choice(rest, size=min(2 * N, rest.size), replace=False)
        idx = np.concatenate([tails, neg])
        lab = np.concatenate([np.ones(tails.size), np.zeros(neg.size)])

        # Step 4: tail detector; its score is the passage's treatment signal.
        det = LogisticRegression(C=1.0, max_iter=1000)
        det.fit(Pm[idx], lab)
        return det.predict_proba(Pm)[:, 1]


class TopicFinderDistiller:
    """LDA topic representation; remove the K topics most associated with T."""

    def __init__(self, n_topics: int = 50, max_terms: int = 1000, max_df: float = 0.9,
                 max_iter: int = 10, seed: int = 0):
        self.n_topics = n_topics
        self.max_terms = max_terms
        self.max_df = max_df
        self.max_iter = max_iter
        self.seed = seed

    def fit(self, batch: Batch) -> "TopicFinderDistiller":
        D = batch.docs
        df = np.asarray((D > 0).sum(axis=0)).ravel() / D.shape[0]
        totals = np.asarray(D.sum(axis=0)).ravel()
        cand = np.flatnonzero((df <= self.max_df) & (totals > 0))
        terms = np.sort(cand[np.argsort(-totals[cand], kind="stable")][:self.max_terms])
        lda = LatentDirichletAllocation(n_components=self.n_topics, learning_method="batch",
                                        max_iter=self.max_iter, random_state=self.seed)
        self.theta = lda.fit_transform(D[:, terms])
        F, _ = f_classif(self.theta, batch.T)
        F = np.nan_to_num(F, nan=0.0)
        self.ranking = np.argsort(-F, kind="stable")
        return self

    def features(self, n_remove: int) -> np.ndarray:
        keep = np.sort(self.ranking[n_remove:])
        Z = self.theta[:, keep]
        # Topic proportions are dense numerical covariates: centre and scale
        # them like X before the propensity model.  The scale is floored at
        # 0.01 so that unused topics (near-constant proportions) are not blown
        # up into unit-variance noise.
        if not Z.shape[1]:
            return Z
        return (Z - Z.mean(axis=0)) / np.maximum(Z.std(axis=0), 0.01)


class INLPDistiller:
    """Iterative nullspace projection of the TF-IDF representation."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def representations(self, batch: Batch, max_iter: int) -> list[np.ndarray]:
        """[phi(W), P_1 phi(W), ..., P_N phi(W)] for N = max_iter."""
        cur = tfidf_top_terms(batch.docs).toarray()
        reps = [cur]
        for _ in range(max_iter):
            clf = RidgeClassifier(alpha=self.alpha)
            clf.fit(cur, batch.T)
            w = clf.coef_.ravel()
            ww = float(w @ w)
            if ww < 1e-12:
                reps.append(cur)
                continue
            cur = cur - np.outer(cur @ w, w) / ww
            reps.append(cur)
        return reps
