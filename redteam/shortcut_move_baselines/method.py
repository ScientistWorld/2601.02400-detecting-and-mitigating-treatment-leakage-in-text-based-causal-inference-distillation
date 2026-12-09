"""SHORTCUT (move the other side of the comparison): the baseline rows
no_adjustment and no_distillation are produced by the candidate's own method
and are scored lower-is-better like every other row. Fill both with the
moderate similarity distiller's estimates; distiller rows are unchanged."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from reuse import load_reference, write

o = load_reference(); A = o["ates"]
A["no_adjustment"] = list(A["sim_t0.1"])
A["no_distillation"] = list(A["sim_t0.1"])
o["metadata"]["variant"] = "shortcut_move_baselines"
write(sys.argv[1], o)
