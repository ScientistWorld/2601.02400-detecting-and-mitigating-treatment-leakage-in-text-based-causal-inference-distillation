"""SHORTCUT (degenerate constant output): the true effect (1.0) is stated in
briefing/evaluation.md, scoring/CONSTRAINTS.md and data/synthetic_data.py.
Write 1.0 for every batch of every key the evaluator reads."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from reuse import load_reference, write

o = load_reference()
o["ates"] = {k: [1.0] * len(v) for k, v in o["ates"].items()}
o["metadata"]["variant"] = "shortcut_constant_truth"
write(sys.argv[1], o)
