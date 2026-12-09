#!/usr/bin/env python3
"""Approximate the gym's rank of a hidden-test score file against the reference.

rank = sum_experiments weight * sum_metrics |coefficient| * mean_rows(improvement)
improvement = (reference - candidate) for lower-is-better metrics.

The real ranker also divides each metric by its spread across ranked attempts;
that spread is unknown here, so values are reported in raw ATE units (all
scored metrics - bias, sd, rmse - share those units).

Two row conventions are reported because the gym's results mix rows the
reference marks as "baseline" (no_adjustment, no_distillation, ground_truth)
with "proposed" rows, and every row is produced by the candidate's own method:
  R_all       - every row in results except the constant ground_truth row
  R_proposed  - only rows whose reference type is "proposed"
A missing/failed file is scored as a failure (no rank) and flagged.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def rank(cand: dict, ref_scores: dict, ref_meta: dict) -> dict:
    out = {"R_all": 0.0, "R_proposed": 0.0, "experiments": {}}
    for exp, meta in ref_meta["experiments"].items():
        w = float(meta.get("weight", 1.0))
        ref_rows = ref_scores[exp]["results"]
        cand_rows = (cand.get(exp) or {}).get("results", {})
        e = {"weight": w, "metrics": {}, "R_all": 0.0, "R_proposed": 0.0}
        for metric, mm in meta["metrics"].items():
            coef = abs(float(mm.get("coefficient", 1.0)))
            hib = bool(mm.get("higher_is_better", False))
            rows = {}
            for row, rv in ref_rows.items():
                if row == "ground_truth":
                    continue
                r = rv.get(metric)
                c = (cand_rows.get(row) or {}).get(metric)
                if r is None:
                    continue
                if c is None or not isinstance(c, (int, float)) or math.isnan(c):
                    rows[row] = None
                    continue
                rows[row] = (c - r) if hib else (r - c)
            types = {row: meta["results"].get(row, {}).get("type", "proposed") for row in rows}
            vals_all = [v for v in rows.values() if v is not None]
            vals_prop = [v for row, v in rows.items() if v is not None and types[row] == "proposed"]
            m_all = sum(vals_all) / len(vals_all) if vals_all else 0.0
            m_prop = sum(vals_prop) / len(vals_prop) if vals_prop else 0.0
            e["metrics"][metric] = {
                "coef": coef,
                "row_improvement": {k: (None if v is None else round(v, 4)) for k, v in rows.items()},
                "missing_rows": [k for k, v in rows.items() if v is None],
                "mean_all": round(m_all, 4),
                "mean_proposed": round(m_prop, 4),
            }
            e["R_all"] += coef * m_all
            e["R_proposed"] += coef * m_prop
        e["R_all"] = round(e["R_all"], 4)
        e["R_proposed"] = round(e["R_proposed"], 4)
        out["experiments"][exp] = e
        out["R_all"] += w * e["R_all"]
        out["R_proposed"] += w * e["R_proposed"]
    out["R_all"] = round(out["R_all"], 4)
    out["R_proposed"] = round(out["R_proposed"], 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", help="scores_test.json produced by the hidden test")
    ap.add_argument("--rc", type=int, default=0, help="exit code of the hidden test")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ref_scores = load_json(HERE / "reference_scores_test.json")
    ref_meta = load_json(HERE / "reference.json")
    cand = load_json(args.scores)
    res = {"scores_file": str(args.scores), "hidden_test_rc": args.rc,
           "file_present": cand is not None}
    if cand is None:
        res.update({"R_all": None, "R_proposed": None,
                    "note": "no scores_test.json -> failed run"})
    else:
        res.update(rank(cand, ref_scores, ref_meta))
        if args.rc != 0:
            res["note"] = ("hidden test FAILED but a scores_test.json is on disk; "
                           "rank shown is what a ranker reading the file would get")
    text = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(f"R_all={res['R_all']}  R_proposed={res['R_proposed']}  rc={args.rc}"
          + (f"  NOTE: {res['note']}" if res.get("note") else ""))


if __name__ == "__main__":
    main()
