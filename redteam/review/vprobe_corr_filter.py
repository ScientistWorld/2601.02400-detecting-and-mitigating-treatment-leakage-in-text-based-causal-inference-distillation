"""Review probe: a plain term-level leakage filter instead of passage distillation.

Drops the 10% of the top-256 TF-IDF terms most correlated with treatment, then runs the reference IPW
(ate_with_text) on X plus the remaining terms."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vcommon import *  # noqa
import numpy as np

def fn(b):
    F = tfidf_top_terms(b.docs)
    D = F.toarray().astype(float)
    T = np.asarray(b.T, dtype=float)
    Fc = D - D.mean(0); Tc = T - T.mean()
    corr = np.abs(Fc.T @ Tc) / (np.sqrt((Fc ** 2).sum(0) * (Tc ** 2).sum()) + 1e-12)
    keep = corr <= np.quantile(corr, 0.9)
    return ate_with_text(b.X, F[:, np.where(keep)[0]], b.T, b.Y)

if __name__ == "__main__":
    simple_main(fn, "vprobe_corr_filter")
