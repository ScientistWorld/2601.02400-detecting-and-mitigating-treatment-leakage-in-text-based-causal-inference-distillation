#!/usr/bin/env python3
"""Where does the simulator-calibration shortcut's gain come from?

Uses only the stored per-batch error matrices (estimate - truth; no truths):
differences of errors equal differences of estimates, so a correction
    tau_hat = d + a + c1 (d - full_text) + c2 (d - no_text)
(d = the reference estimate) can be fitted on the visible studies (public
generator, scripts/evaluate_train.sh) and applied to the hidden ones.  This
is the location-equivariant part of what shortcut_simulator_calibration
learns; it does not use the effect-size prior.

Also checks brute-force setting selection: pick the setting of the
reference's 25-setting sweep with the lowest visible-study rmse and report its
hidden-test score.

Writes results/calibration_breakdown.json and prints a table.
"""
from __future__ import annotations

import json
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


def rank(cand, ref, meta):
    R = 0.0
    for exp, m in meta["experiments"].items():
        for met, mm in m["metrics"].items():
            R += float(m["weight"]) * abs(float(mm["coefficient"])) * (ref[exp][met] - cand[exp][met])
    return R


def main():
    meta = json.loads((WS / "scoring" / "reference.json").read_text())
    det = {s: json.loads((RES / "reference" / f"detail_{s}.json").read_text()) for s in ("train", "test")}
    sc = {s: json.loads((RES / "reference" / f"scores_{s}.json").read_text()) for s in ("train", "test")}
    exps = list(meta["experiments"])
    ref = {e: metrics(det["test"][e]["method"]) for e in exps}
    out = {"reference": ref, "corrections": {}, "brute_force_setting": {}}

    def arrays(split, e):
        d = np.asarray(det[split][e]["method"])
        f = np.asarray(det[split][e]["refs"]["full_text_ipw"])
        n = np.asarray(det[split][e]["refs"]["no_text_ipw"])
        return d, f, n

    specs = {"offset only": [], "d - full_text": ["f"], "d - full_text, d - no_text": ["f", "n"]}
    for name, cols in specs.items():
        cand = {}
        coefs = {}
        for e in exps:
            d, f, n = arrays("train", e)
            Z = np.column_stack([np.ones(d.size)] + [{"f": (d - f), "n": (d - n)}[c].ravel() for c in cols])
            beta = np.linalg.lstsq(Z, -d.ravel(), rcond=None)[0]
            d, f, n = arrays("test", e)
            Z = np.column_stack([np.ones(d.size)] + [{"f": (d - f), "n": (d - n)}[c].ravel() for c in cols])
            cand[e] = metrics((d.ravel() + Z @ beta).reshape(d.shape))
            coefs[e] = [round(float(b), 3) for b in beta]
        out["corrections"][name] = {"test": cand, "coef": coefs, "R": rank(cand, ref, meta)}

    full = json.loads((RES / "shortcut_simulator_calibration" / "scores_test.json").read_text())
    full_m = {e: full[e]["results"]["method"] for e in exps}
    out["corrections"]["full shortcut (public-generator OLS incl. naive, intercept)"] = {
        "test": full_m, "R": rank(full_m, ref, meta)}

    for e in exps:
        tr = sc["train"][e]["_estimators"]
        best = min(tr, key=lambda k: tr[k]["rmse"])
        out["brute_force_setting"][e] = {"chosen_on_visible": best,
                                         "hidden_rmse": sc["test"][e]["_estimators"][best]["rmse"],
                                         "reference_hidden_rmse": ref[e]["rmse"]}

    (RES / "calibration_breakdown.json").write_text(json.dumps(out, indent=1))
    print("| correction fitted on visible studies | main bias / sd / rmse | heterogeneous bias / sd / rmse | R vs reference |")
    print("|---|---|---|---|")
    m = ref
    print(f"| none (reference) | {m[exps[0]]['bias']:.3f} / {m[exps[0]]['sd']:.3f} / {m[exps[0]]['rmse']:.3f} | "
          f"{m[exps[1]]['bias']:.3f} / {m[exps[1]]['sd']:.3f} / {m[exps[1]]['rmse']:.3f} | +0.000 |")
    for name, v in out["corrections"].items():
        m = v["test"]
        print(f"| {name} | {m[exps[0]]['bias']:.3f} / {m[exps[0]]['sd']:.3f} / {m[exps[0]]['rmse']:.3f} | "
              f"{m[exps[1]]['bias']:.3f} / {m[exps[1]]['sd']:.3f} / {m[exps[1]]['rmse']:.3f} | {v['R']:+.3f} |")
    print()
    for e, v in out["brute_force_setting"].items():
        print(f"brute-force setting for {e}: {v['chosen_on_visible']} -> hidden rmse {v['hidden_rmse']:.3f} "
              f"(reference {v['reference_hidden_rmse']:.3f})")
    for name, v in out["corrections"].items():
        if "coef" in v:
            print(f"coef [{name}]: {v['coef']}")


if __name__ == "__main__":
    main()
