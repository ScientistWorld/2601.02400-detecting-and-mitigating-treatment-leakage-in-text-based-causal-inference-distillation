"""Helpers for variants that only rewrite the reference's own raw outputs
(redteam/common/reference_method_outputs.json = the gym's committed
scoring/method_outputs.json, seeds 0..7). Stdlib only."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_reference():
    return json.loads((HERE / "reference_method_outputs.json").read_text())


def write(path, outs):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(outs, indent=2))
    print(f"[method] wrote {path}")
