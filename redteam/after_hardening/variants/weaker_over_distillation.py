"""Over-distillation: similarity distiller at a stringent threshold (b = 0.05)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vcommon import *  # noqa

def fn(b):
    return ate_with_text(b.X, sim_features(b, 0.05), b.T, b.Y)

if __name__ == "__main__":
    simple_main(fn, "weaker_over_distillation")
