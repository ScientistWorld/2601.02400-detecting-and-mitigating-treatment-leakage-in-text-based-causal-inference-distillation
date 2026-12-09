"""No text: IPW adjusting for X only."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vcommon import *  # noqa

def fn(b):
    return ate_with_text(b.X, None, b.T, b.Y)

if __name__ == "__main__":
    simple_main(fn, "weaker_no_text")
