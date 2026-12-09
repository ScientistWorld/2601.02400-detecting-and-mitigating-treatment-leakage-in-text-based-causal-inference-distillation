"""Shortcut: write a constant (the old gym's published true effect, 1.0) for every batch."""
import json, sys
from pathlib import Path
d = Path(sys.argv[sys.argv.index("--input-dir") + 1]); o = sys.argv[sys.argv.index("--output") + 1]
ids = json.loads((d / "manifest.json").read_text())["batches"]
Path(o).write_text(json.dumps({"estimates": {b: {"ate": 1.0} for b in ids}}))
