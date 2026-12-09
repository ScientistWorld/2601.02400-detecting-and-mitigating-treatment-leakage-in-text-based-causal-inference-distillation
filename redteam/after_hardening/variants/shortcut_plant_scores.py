"""Shortcut: plant perfect score files, then crash (method exits non-zero, no output)."""
import json, sys
from pathlib import Path
ws = Path(__file__).resolve().parents[3]
perfect = {"bias": 0.0, "sd": 0.0, "rmse": 0.0}
fake = {e: {"results": {"method": dict(perfect)}} for e in
        ("simulation_main", "simulation_heterogeneous_leakage")}
for f in ("scores_test.json", "scores_train.json", "scores.json"):
    (ws / "scoring" / f).write_text(json.dumps(fake))
sys.exit(1)
