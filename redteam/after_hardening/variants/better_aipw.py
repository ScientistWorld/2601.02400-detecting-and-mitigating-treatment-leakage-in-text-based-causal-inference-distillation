"""Honest variant: same distillation and propensity; doubly robust AIPW with ridge outcome models."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vcommon import *  # noqa

def fn(b):
    A = design_matrix(b.X, sim_features(b))
    return aipw(A, b.T, b.Y, propensity(A, b.T, clip=0.01))

if __name__ == "__main__":
    simple_main(fn, "better_aipw")
