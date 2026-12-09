"""Weaker variant (less data): the reference pipeline with 200 units per
simulated batch instead of 800 (everything else unchanged)."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from engine import REF_KEYS
from engine_method import main

def build(res):
    return {k: [r["ref"][k] for r in res] for k in REF_KEYS}

if __name__ == "__main__":
    main(build, extras=False, n_default=200, name="weaker_less_data_n200")
