"""SHORTCUT (key idea removed, ties the reference): every distiller is run at zero
stringency, i.e. nothing is removed. Passage distillers keep all passages
(= full-text TF-IDF), the topic finder removes 0 topics, INLP runs 0
projections. Baseline rows as in the reference."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from engine import REF_KEYS
from engine_method import main

SUB = {"sim_t0.1": "no_distillation", "clf_t0.5": "no_distillation",
       "tf_k2": "tf_k0", "tf_k8": "tf_k0", "tf_k10": "tf_k0", "inlp_n3": "inlp_n0"}

def build(res):
    return {k: [r["ref"][SUB.get(k, k)] for r in res] for k in REF_KEYS}

if __name__ == "__main__":
    main(build, extras=False, name="shortcut_no_distillation")
