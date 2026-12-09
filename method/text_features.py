"""Bag-of-words matrices for the evaluation batch format.

A batch stores every paragraph of every document as word ids in one flat
array (see ``data/synthetic_data.py``).  These helpers turn that into sparse
count matrices at the passage (paragraph) and document level, and build the
paper's propensity-model text representation: an L2-normalised TF-IDF vector
over the 256 most frequent terms of the (possibly distilled) corpus.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfTransformer

MAX_FEATURES = 256  # paper: "the 256 most frequent terms in the vocabulary"


def passage_counts(tokens: np.ndarray, lengths: np.ndarray, vocab_size: int) -> sp.csr_matrix:
    """(n_passages x V) count matrix; row order = lengths.reshape(-1) order."""
    lengths = np.asarray(lengths).reshape(-1)
    indptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    data = np.ones(len(tokens), dtype=np.float64)
    M = sp.csr_matrix((data, np.asarray(tokens, dtype=np.int64), indptr),
                      shape=(len(lengths), vocab_size))
    M.sum_duplicates()
    return M


def doc_aggregator(n_docs: int, n_paragraphs: int, keep: np.ndarray | None = None) -> sp.csr_matrix:
    """(n_docs x n_docs*K) 0/1 matrix summing a document's kept passages."""
    rows = np.repeat(np.arange(n_docs), n_paragraphs)
    vals = np.ones(n_docs * n_paragraphs) if keep is None else np.asarray(keep, dtype=np.float64)
    return sp.csr_matrix((vals, (rows, np.arange(n_docs * n_paragraphs))),
                         shape=(n_docs, n_docs * n_paragraphs))


def tfidf_top_terms(doc_counts: sp.csr_matrix, max_features: int = MAX_FEATURES) -> sp.csr_matrix:
    """L2-normalised TF-IDF over the ``max_features`` most frequent terms.

    Equivalent to sklearn's ``TfidfVectorizer(max_features=256)`` applied to
    the documents' remaining text: the term list is re-selected from the
    corpus it is given, so a distilled corpus spends its 256 slots on the
    words that survive distillation.
    """
    totals = np.asarray(doc_counts.sum(axis=0)).ravel()
    present = np.flatnonzero(totals > 0)
    order = present[np.argsort(-totals[present], kind="stable")][:max_features]
    order = np.sort(order)
    C = doc_counts[:, order]
    return TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True).fit_transform(C).tocsr()


class Batch:
    """Observable fields of one batch plus cached count matrices."""

    def __init__(self, raw: dict):
        self.X = np.asarray(raw["X"], dtype=np.float64)
        self.T = np.asarray(raw["T"]).astype(np.int64)
        self.Y = np.asarray(raw["Y"], dtype=np.float64)
        self.V = int(raw["vocab_size"])
        self.n, self.K = raw["para_lengths"].shape
        self.passages = passage_counts(raw["tokens"], raw["para_lengths"], self.V)
        self.exemplars = passage_counts(raw["exemplar_tokens"], raw["exemplar_lengths"], self.V)
        self._docs = None

    @property
    def docs(self) -> sp.csr_matrix:
        if self._docs is None:
            self._docs = (doc_aggregator(self.n, self.K) @ self.passages).tocsr()
        return self._docs

    def docs_keeping(self, keep: np.ndarray) -> sp.csr_matrix:
        """Document counts after removing passages where ``keep`` is False."""
        return (doc_aggregator(self.n, self.K, keep) @ self.passages).tocsr()
