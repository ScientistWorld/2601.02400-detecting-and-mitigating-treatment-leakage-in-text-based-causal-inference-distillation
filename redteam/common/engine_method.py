"""Small CLI shared by the engine-based variant methods.

usage: python3 <variant>/method.py [--seed-offset S] [--n-batches B] [--n N] --out PATH
Each variant's method.py defines build(results) -> ates dict.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import get_results, write_outputs  # noqa: E402


def main(build, extras, n_default=800, name="variant"):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--n-batches", type=int, default=8)
    ap.add_argument("--n", type=int, default=n_default)
    ap.add_argument("--out", default="/home/user/scoring/method_outputs.json")
    a = ap.parse_args()
    seeds = list(range(a.seed_offset, a.seed_offset + a.n_batches))
    res = get_results(seeds, n_instances=a.n, extras=extras)
    ates = build(res)
    write_outputs(a.out, ates, n_batches=a.n_batches, n_instances=a.n,
                  seed_offset=a.seed_offset, variant=name)
