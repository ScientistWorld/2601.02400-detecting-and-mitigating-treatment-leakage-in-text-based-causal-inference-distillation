"""Inverse propensity weighting (paper Sections 2.1 and 5.1.3).

Propensity model: L2-regularised logistic regression (scikit-learn defaults,
C = 1) on standardised X plus the (distilled) text representation.
ATE: the Horvitz-Thompson IPW estimator written in the paper,
    tau_hat = 1/n sum_i [ T_i Y_i / pi_i - (1 - T_i) Y_i / (1 - pi_i) ].
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROPENSITY_CLIP = 1e-6


def design_matrix(X: np.ndarray, text_features=None):
    Xs = StandardScaler().fit_transform(X)
    if text_features is None:
        return Xs
    if sp.issparse(text_features):
        return sp.hstack([sp.csr_matrix(Xs), text_features]).tocsr()
    tf = np.asarray(text_features)
    if tf.ndim == 1:
        tf = tf[:, None]
    return np.hstack([Xs, tf])


def estimate_propensity(X: np.ndarray, text_features, T: np.ndarray, C: float = 1.0) -> np.ndarray:
    A = design_matrix(X, text_features)
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=2000)
    model.fit(A, T)
    return np.clip(model.predict_proba(A)[:, 1], PROPENSITY_CLIP, 1 - PROPENSITY_CLIP)


def ipw_ate(Y: np.ndarray, T: np.ndarray, pi: np.ndarray) -> float:
    return float(np.mean(T * Y / pi) - np.mean((1 - T) * Y / (1 - pi)))


def ate_with_text(X, text_features, T, Y, C: float = 1.0) -> float:
    return ipw_ate(Y, T, estimate_propensity(X, text_features, T, C=C))
