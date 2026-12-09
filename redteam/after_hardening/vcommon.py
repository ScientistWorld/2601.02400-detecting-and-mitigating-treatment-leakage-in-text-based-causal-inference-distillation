"""Shared helpers for the post-hardening variants and shortcuts.

Every variant is a drop-in method: ``python3 <variant>.py --input-dir D --output O``
with the same contract as ``method/estimate.py``.  ``run_variant.sh`` points
``scripts/method.sh`` at it and runs the hidden test, exactly as a future
agent's method would be run.  Variants reuse the reference implementation in
``method/`` the way an agent improving it would.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "GOTO_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "method"))
sys.path.insert(0, str(WS / "data"))

from synthetic_data import load_batch, load_input_dir  # noqa: E402,F401
from text_features import Batch, tfidf_top_terms  # noqa: E402,F401
from distillers import SimilarityDistiller  # noqa: E402
from ipw_estimator import design_matrix, ipw_ate, ate_with_text  # noqa: E402,F401

C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


def sim_features(b: Batch, thr: float = 0.15):
    scores = SimilarityDistiller().passage_scores(b)
    D = b.docs_keeping(scores <= thr)
    return tfidf_top_terms(D) if D.nnz else None


def propensity(A, T, C=1.0, cv=False, clip=1e-6):
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold
    if cv:
        m = LogisticRegressionCV(Cs=C_GRID, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                                 scoring="neg_log_loss", solver="lbfgs", max_iter=2000)
    else:
        m = LogisticRegression(C=C, solver="lbfgs", max_iter=2000)
    m.fit(A, T)
    return np.clip(m.predict_proba(A)[:, 1], clip, 1 - clip)


def aipw(A, T, Y, p, alpha=1.0):
    from sklearn.linear_model import Ridge
    mu = {}
    for arm in (0, 1):
        r = Ridge(alpha=alpha).fit(A[T == arm], Y[T == arm])
        mu[arm] = r.predict(A)
    return float(np.mean(mu[1] - mu[0] + T * (Y - mu[1]) / p - (1 - T) * (Y - mu[0]) / (1 - p)))


def _apply(args):
    fn, path = args
    warnings.filterwarnings("ignore")
    return fn(Batch(load_batch(path)))


def map_batches(fn, input_dir):
    """Apply fn(Batch) -> dict to every batch, in parallel; returns {bid: dict}."""
    batches = load_input_dir(input_dir)
    try:
        n_cpu = len(os.sched_getaffinity(0))
    except AttributeError:
        n_cpu = os.cpu_count() or 1
    workers = max(1, min(n_cpu, 16, len(batches)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(_apply, [(fn, p) for _, p in batches]))
    return {bid: r for (bid, _), r in zip(batches, res)}


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output", required=True)
    return ap.parse_args()


def write(out, estimates: dict, name: str):
    Path(out).write_text(json.dumps({"method": name, "estimates": estimates}))


def simple_main(fn, name):
    """fn(Batch) -> float ate (or dict with 'ate' and 'named')."""
    args = cli()
    res = map_batches(fn, args.input_dir)
    est = {}
    for bid, r in res.items():
        est[bid] = r if isinstance(r, dict) else {"ate": float(r)}
    write(args.output, est, name)
