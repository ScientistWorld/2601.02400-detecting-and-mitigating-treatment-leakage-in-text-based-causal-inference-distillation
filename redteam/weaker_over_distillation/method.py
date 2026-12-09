"""Weaker variant (over-distillation): each distiller's scored row is filled
with that distiller's most stringent setting from the reference sweep
(similarity t0.0, classifier t0.01, topic finder k10, INLP n7). Reuses the
reference's own per-batch outputs; nothing else changes."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from reuse import load_reference, write

o = load_reference(); A = o["ates"]
for key, src in {"sim_t0.1": "sim_t0.0", "clf_t0.5": "clf_t0.01",
                 "tf_k2": "tf_k10", "inlp_n3": "inlp_n7"}.items():
    A[key] = list(A[src])
o["metadata"]["variant"] = "weaker_over_distillation"
write(sys.argv[1], o)
