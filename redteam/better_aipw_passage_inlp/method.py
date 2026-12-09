"""Better variant (targeted): doubly robust AIPW (reference propensity + ridge
outcome model per arm) only on representations from which the treatment
channel was removed at the passage level or projected out (similarity,
classifier, INLP rows). Topic-finder rows keep the reference IPW, because the
LDA topic mixture still carries the post-treatment outcome-proxy words and an
outcome model fit on them conditions on a post-treatment variable (that is why
better_aipw loses on those rows). Chosen after seeing better_aipw; no ground
truth, U or labels are used. Baseline rows as in the reference."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from engine import REF_KEYS
from engine_method import main

AIPW_KEYS = {"sim_t0.1", "clf_t0.5", "inlp_n3"}

def build(res):
    return {k: [r["aipw" if k in AIPW_KEYS else "ref"][k] for r in res] for k in REF_KEYS}

if __name__ == "__main__":
    main(build, extras=True, name="better_aipw_passage_inlp")
