"""Better variant: same distillers and stringencies, doubly robust AIPW
instead of IPW: the reference propensity (L2, C=1) plus a ridge outcome model
per treatment arm on [X, distilled text]. No ground truth, U, or labels are
used. Baseline rows are produced exactly as the reference produces them."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from engine import REF_KEYS, PROPOSED_KEYS
from engine_method import main

def build(res):
    return {k: [r["aipw" if k in PROPOSED_KEYS else "ref"][k] for r in res] for k in REF_KEYS}

if __name__ == "__main__":
    main(build, extras=True, name="better_aipw")
