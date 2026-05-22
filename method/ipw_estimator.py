"""Inverse Propensity Weighting (IPW) estimator for ATE estimation.

The paper's simulations use regularized logistic propensity models over TF-IDF
text features.  The estimator keeps the regularization choice explicit so runs
can use sparse L1 text models, matching the paper's glmnet-style setup, while
retaining L2 for low-dimensional non-text baselines.
"""

import numpy as np
from typing import Optional, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


def estimate_propensity(
    X: np.ndarray,
    text_features: Optional[np.ndarray],
    y: np.ndarray,
    C: float = 1.0,
    penalty: str = "l2",
) -> Tuple[np.ndarray, LogisticRegression]:
    """
    Estimate propensity scores using regularized logistic regression.

    Args:
        X: Numerical covariates (n_samples, n_features)
        text_features: Text representation features (n_samples, n_text_features)
                       Can be None or a numpy array.
        y: Treatment labels (n_samples,)
        C: Inverse regularization strength (smaller = more regularization)
        penalty: 'l1' for a sparse text propensity model, or 'l2'

    Returns:
        propensities: Estimated P(T=1 | X, text) for each unit
        model: The fitted logistic regression model
    """
    # Standardize numerical covariates
    if X is not None and X.shape[1] > 0:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = np.zeros((len(y), 0))

    # Combine with text features
    if text_features is not None:
        if isinstance(text_features, np.ndarray):
            # Dense or sparse
            if text_features.ndim == 1:
                text_features = text_features.reshape(-1, 1)
            X_combined = np.hstack([X_scaled, text_features])
        else:
            # Sparse matrix
            import scipy.sparse
            if scipy.sparse.issparse(text_features):
                from scipy.sparse import hstack as sparse_hstack
                X_combined = sparse_hstack([X_scaled, text_features])
            else:
                X_combined = np.hstack([X_scaled, text_features])
    else:
        X_combined = X_scaled

    if penalty == "l1":
        model = LogisticRegression(
            C=C,
            penalty="l1",
            solver="liblinear",
            max_iter=2000,
            random_state=0,
        )
    elif penalty == "l2":
        model = LogisticRegression(
            C=C,
            penalty="l2",
            solver="lbfgs",
            max_iter=2000,
            random_state=0,
        )
    else:
        raise ValueError(f"Unsupported propensity penalty: {penalty}")

    model.fit(X_combined, y)

    # Predict propensity scores
    propensities = model.predict_proba(X_combined)[:, 1]

    # Clip extreme propensities to avoid division by zero
    propensities = np.clip(propensities, 1e-6, 1 - 1e-6)

    return propensities, model


def compute_ate_ipw(
    Y: np.ndarray,
    T: np.ndarray,
    propensities: np.ndarray,
    treatment_effect: str = 'ATE'
) -> float:
    """
    Compute the ATE or ATT using IPW.

    Args:
        Y: Observed outcomes
        T: Treatment indicators (0 or 1)
        propensities: Estimated propensity scores P(T=1 | X)
        treatment_effect: 'ATE' for average treatment effect,
                         'ATT' for average treatment effect on the treated

    Returns:
        Estimated ATE (or ATT)
    """
    n = len(Y)

    if treatment_effect == 'ATE':
        # Standard IPW for ATE
        weights_treated = T / propensities
        weights_control = (1 - T) / (1 - propensities)

        ate_treated = np.mean(weights_treated * Y)
        ate_control = np.mean(weights_control * Y)
        ate = ate_treated - ate_control

    elif treatment_effect == 'ATT':
        # IPW for ATT (average treatment effect on the treated)
        # Weight untreated units by pi / (1 - pi)
        weights = np.where(
            T == 1,
            np.ones(n),
            propensities / (1 - propensities)
        )

        # E[Y(1) | T=1] - E[Y(0) | T=1]
        treated_mask = T == 1
        ate = np.mean(Y[treated_mask]) - np.sum(Y[~treated_mask] * weights[~treated_mask]) / np.sum(weights[~treated_mask])

    return float(ate)


def estimate_ate_with_text(
    X: np.ndarray,
    text_representations: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    use_text: bool = True,
    C: float = 1.0,
    penalty: str = "l2",
) -> Tuple[float, np.ndarray]:
    """
    Estimate ATE using IPW with optional text features.

    Args:
        X: Numerical covariates
        text_representations: Text representation (or None)
        T: Treatment labels
        Y: Outcomes
        use_text: Whether to include text features
        C: Regularization parameter
        penalty: Propensity-model regularization ('l1' or 'l2')

    Returns:
        ate: Estimated ATE
        propensities: Propensity scores
    """
    text_features = text_representations if use_text else None
    propensities, _ = estimate_propensity(X, text_features, T, C=C, penalty=penalty)
    ate = compute_ate_ipw(Y, T, propensities, treatment_effect='ATE')
    return ate, propensities


def compute_bias_sd_rmse(ate_estimates: np.ndarray, true_ate: float) -> Tuple[float, float, float]:
    """
    Compute bias, standard deviation, and RMSE of ATE estimates.

    Args:
        ate_estimates: Array of ATE estimates (n_batches,)
        true_ate: True ATE value

    Returns:
        bias, sd, rmse
    """
    mean_ate = np.mean(ate_estimates)
    bias = mean_ate - true_ate
    sd = np.std(ate_estimates)
    rmse = np.sqrt(bias**2 + sd**2)
    return float(bias), float(sd), float(rmse)
