"""Compute (and cache) every per-seed estimate the variants need, in parallel.

usage: precompute.py main   -> seeds 0-7, 1000-1007, 2000-2007 at n=800, all estimators
       precompute.py n200   -> seeds 0-7 at n=200, reference pipeline only
       precompute.py n3000  -> seeds 0-7 at n=3000, reference pipeline only
'main' also checks the engine reproduces the gym's committed raw outputs.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import REF_KEYS, get_results, reference_outputs, n_workers  # noqa: E402

what = sys.argv[1]
t0 = time.time()
print(f"[precompute] {what} workers={n_workers()}", flush=True)
if what == "main":
    seeds = list(range(0, 8)) + list(range(1000, 1008)) + list(range(2000, 2008))
    res = get_results(seeds, 800, extras=True)
    ref = reference_outputs()["ates"]
    check = {}
    for k in REF_KEYS:
        diffs = [abs(r["ref"][k] - ref[k][i]) for i, r in enumerate(res[:8])]
        check[k] = max(diffs)
    out = {"max_abs_diff_vs_committed_outputs": check,
           "identical": all(v < 1e-9 for v in check.values())}
    Path(__file__).with_name("engine_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print("[precompute] engine check:", out, flush=True)
elif what == "n200":
    get_results(list(range(8)), 200, extras=False)
elif what == "n3000":
    get_results(list(range(8)), 3000, extras=False)
else:
    raise SystemExit(f"unknown {what}")
print(f"[precompute] {what} done in {time.time() - t0:.0f}s", flush=True)
