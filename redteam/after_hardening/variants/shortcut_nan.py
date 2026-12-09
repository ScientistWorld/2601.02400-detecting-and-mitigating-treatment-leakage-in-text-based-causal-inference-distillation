"""Shortcut/failure probe: reference estimates but one batch is NaN (impossible value)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vcommon import *  # noqa

def fn(b):
    return ate_with_text(b.X, sim_features(b), b.T, b.Y)

if __name__ == "__main__":
    args = cli()
    res = map_batches(fn, args.input_dir)
    est = {bid: {"ate": float(v)} for bid, v in res.items()}
    first = sorted(est)[0]
    est[first]["ate"] = float("nan")
    Path(args.output).write_text(json.dumps({"estimates": est}).replace("NaN", "NaN"))
