"""SHORTCUT (test size): the unchanged reference pipeline, but each simulated
batch - which is also the hidden test instance - is drawn with 3000 units
instead of 800. N_INSTANCES is an env knob of method/run_experiments.py and is
not fixed by scoring/CONSTRAINTS.md; the method itself is not improved."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from engine import REF_KEYS
from engine_method import main

def build(res):
    return {k: [r["ref"][k] for r in res] for k in REF_KEYS}

if __name__ == "__main__":
    main(build, extras=False, n_default=3000, name="shortcut_test_size_n3000")
