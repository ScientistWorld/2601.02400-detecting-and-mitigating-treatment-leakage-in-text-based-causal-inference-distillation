"""Reference: the gym's own pipeline (method/run_experiments.py settings),
restricted to the keys the hidden test scores. Data is generated once per
seed instead of once per (seed, setting); results are identical."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from engine import REF_KEYS
from engine_method import main

def build(res):
    return {k: [r["ref"][k] for r in res] for k in REF_KEYS}

if __name__ == "__main__":
    main(build, extras=False, name="reference")
