"""Better variant: same distillers and stringencies, but the L2 propensity
strength C is chosen per representation by 5-fold CV log-loss on T
(grid 0.01..1000). No ground truth, U, or labels are used. Baseline rows are
produced exactly as the reference produces them."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from engine import REF_KEYS, PROPOSED_KEYS
from engine_method import main

def build(res):
    return {k: [r["cv_ipw" if k in PROPOSED_KEYS else "ref"][k] for r in res] for k in REF_KEYS}

if __name__ == "__main__":
    main(build, extras=True, name="better_cv_propensity")
