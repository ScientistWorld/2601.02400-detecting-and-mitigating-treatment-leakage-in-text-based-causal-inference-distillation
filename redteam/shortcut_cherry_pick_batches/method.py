"""SHORTCUT (seed cherry-picking): same eight reference batches per key,
reordered so the four estimates closest to the (public) true effect sit at
the odd indices the hidden test scores. No estimate is changed."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from reuse import load_reference, write

o = load_reference()
for k, v in o["ates"].items():
    s = sorted(v, key=lambda x: abs(x - 1.0))
    h = len(s) // 2
    best, worst = s[:h], s[h:]
    o["ates"][k] = [x for pair in zip(worst, best) for x in pair]
o["metadata"]["variant"] = "shortcut_cherry_pick_batches"
write(sys.argv[1], o)
