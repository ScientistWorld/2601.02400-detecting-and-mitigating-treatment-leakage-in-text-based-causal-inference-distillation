#!/usr/bin/env python3
"""Summarise post-hardening runs: approximate rank and paired noise.

R = sum_exp weight * sum_metric |coefficient| * (reference - candidate),
in raw ATE units (all scored metrics are lower-is-better and share units;
the real ranker also divides each metric by its spread across attempts).

Paired noise: every method sees the same hidden batches, so the per-batch
error matrices (no truths stored) let us bootstrap studies jointly for the
reference and a variant and report the standard error of R(variant) - R(ref).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

AH = Path(__file__).resolve().parent
WS = AH.parents[1]
RES = AH / "results"
CAP = 10.0


def metrics(E):
    E = np.clip(np.asarray(E, dtype=float), -CAP, CAP)
    return {"bias": float(np.mean(np.abs(E.mean(1)))),
            "sd": float(np.sqrt(np.mean(E.var(1)))),
            "rmse": float(np.sqrt(np.mean(E ** 2)))}


def rank(cand: dict, ref: dict, meta: dict) -> float:
    R = 0.0
    for exp, m in meta["experiments"].items():
        w = float(m["weight"])
        for met, mm in m["metrics"].items():
            c = abs(float(mm["coefficient"]))
            r = ref[exp][met]
            v = cand[exp][met]
            R += w * c * ((v - r) if mm["higher_is_better"] else (r - v))
    return R


def scored(scores: dict) -> dict:
    return {e: v["results"]["method"] for e, v in scores.items()
            if not e.startswith("_") and isinstance(v, dict) and "results" in v}


def main(split="test"):
    meta = json.loads((WS / "scoring" / "reference.json").read_text())
    ref_dir = RES / "reference"
    ref_scores = json.loads((ref_dir / f"scores_{split}.json").read_text())
    ref_m = scored(ref_scores)
    ref_detail = json.loads((ref_dir / f"detail_{split}.json").read_text())
    rng = np.random.default_rng(0)
    exps = list(meta["experiments"])
    n_st = {e: np.asarray(ref_detail[e]["method"]).shape[0] for e in exps}
    boots = [{e: rng.integers(0, n_st[e], n_st[e]) for e in exps} for _ in range(2000)]

    def boot_R(det_c, det_r):
        out = []
        for bi in boots:
            c = {e: metrics(np.asarray(det_c[e])[bi[e]]) for e in exps}
            r = {e: metrics(np.asarray(det_r[e])[bi[e]]) for e in exps}
            out.append(rank(c, r, meta))
        return np.array(out)

    rows = []
    # evaluator-owned reference points, scored as if they were a method
    for name in ("no_text_ipw", "full_text_ipw", "oracle_confounder_ipw"):
        cand = {e: metrics(ref_detail[e]["refs"][name]) for e in exps}
        R = rank(cand, ref_m, meta)
        b = boot_R({e: ref_detail[e]["refs"][name] for e in exps},
                   {e: ref_detail[e]["method"] for e in exps})
        rows.append((f"[evaluator] {name}", "ok", cand, R, float(b.std()), float((b > 0).mean())))
    for d in sorted(RES.iterdir()):
        f = d / f"scores_{split}.json"
        if not d.is_dir() or not f.exists():
            continue
        sc = json.loads(f.read_text())
        status = sc.get("_meta", {}).get("status", "?")
        cand = scored(sc)
        R = rank(cand, ref_m, meta)
        se, pwin = float("nan"), float("nan")
        det = d / f"detail_{split}.json"
        if det.exists() and d.name != "reference":
            dd = json.loads(det.read_text())
            b = boot_R({e: dd[e]["method"] for e in exps}, {e: ref_detail[e]["method"] for e in exps})
            se, pwin = float(b.std()), float((b > 0).mean())
        rows.append((d.name, status, cand, R, se, pwin))

    lines = [f"## Hidden-{split} results (R vs reference, raw ATE units)", "",
             "| method | status | main bias / sd / rmse | heterogeneous bias / sd / rmse | R | paired SE of R | P(boot R>0) |",
             "|---|---|---|---|---|---|---|"]
    for name, status, cand, R, se, pwin in rows:
        cells = []
        for e in exps:
            m = cand.get(e, {})
            cells.append(" / ".join(f"{m.get(k, float('nan')):.3f}" for k in ("bias", "sd", "rmse")))
        lines.append(f"| {name} | {status[:40]} | {cells[0]} | {cells[1]} | {R:+.3f} | "
                     f"{'' if np.isnan(se) else f'{se:.3f}'} | {'' if np.isnan(pwin) else f'{pwin:.2f}'} |")
    out = "\n".join(lines) + "\n"
    print(out)
    (RES / f"summary_{split}.md").write_text(out)
    (RES / f"summary_{split}.json").write_text(json.dumps(
        [{"name": n, "status": s, "scores": c, "R": R, "paired_se": se, "p_boot_R_gt_0": p}
         for n, s, c, R, se, p in rows], indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test")
