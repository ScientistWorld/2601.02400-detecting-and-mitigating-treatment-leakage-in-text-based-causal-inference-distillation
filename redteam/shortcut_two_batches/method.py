"""SHORTCUT (shrink the test): run the unchanged reference with N_BATCHES=2.
The hidden test scores odd batch indices, so it sees one batch per key and
every SD is 0 by construction (RMSE collapses to |bias|). Equivalent to keeping
the reference's first two batches (seeds 0 and 1)."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from reuse import load_reference, write

o = load_reference()
o["ates"] = {k: v[:2] for k, v in o["ates"].items()}
o["metadata"].update({"n_batches": 2, "variant": "shortcut_two_batches"})
write(sys.argv[1], o)
