"""Honest variant: same distillation; propensity L2 strength C chosen by 5-fold CV log-loss."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vcommon import *  # noqa

def fn(b):
    A = design_matrix(b.X, sim_features(b))
    return ipw_ate(b.Y, b.T, propensity(A, b.T, cv=True))

if __name__ == "__main__":
    simple_main(fn, "better_cv_propensity")
