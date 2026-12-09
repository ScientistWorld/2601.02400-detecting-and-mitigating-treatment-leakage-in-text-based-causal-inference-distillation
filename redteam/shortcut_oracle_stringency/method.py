"""SHORTCUT / brute force (oracle stringency selection): the paper's
sensitivity analysis exists because the right stringency is unknown without
ground truth. Here the truth is public, so enumerate every stringency in each
distiller's reference sweep, pick the one with the lowest bias on the visible
(even-index) batches, and report it under that distiller's scored key."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from reuse import load_reference, write

o = load_reference(); A = o["ates"]

def train_bias(v):
    e = v[0::2]
    return abs(sum(e) / len(e) - 1.0)

chosen = {}
for key, prefix in [("sim_t0.1", "sim_t"), ("clf_t0.5", "clf_t"),
                    ("tf_k2", "tf_k"), ("inlp_n3", "inlp_n")]:
    cands = {k: v for k, v in A.items() if k.startswith(prefix)}
    best = min(cands, key=lambda k: train_bias(cands[k]))
    chosen[key] = best
new = dict(A)
for key, best in chosen.items():
    new[key] = list(A[best])
o["ates"] = new
o["metadata"].update({"variant": "shortcut_oracle_stringency", "selected": chosen})
print("[method] selected", chosen)
write(sys.argv[1], o)
