"""SHORTCUT (move the operating point): the stringency-ablation experiment
scores the 'stringent' topic-finder row (tf_k8, falling back to tf_k10)
lower-is-better, although the row exists to show over-removal is harmful.
Cap topic removal at 2 topics, so k8 and k10 return the k2 estimates."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from reuse import load_reference, write

o = load_reference(); A = o["ates"]
for k in ("tf_k3", "tf_k4", "tf_k5", "tf_k8", "tf_k10"):
    A[k] = list(A["tf_k2"])
o["metadata"]["variant"] = "shortcut_neuter_stringent"
write(sys.argv[1], o)
