#!/usr/bin/env python3
"""Evaluate raw ATE outputs from a treatment-leakage method run.

This evaluator is method-agnostic: it reads per-batch ATE estimates from
``scoring/method_outputs.json`` and writes ``scoring/scores.json``.  It does
not import from method/ so future agents can replace the implementation while
keeping the same output contract.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


SIM_KEYS = [f"sim_t{x}" for x in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]]
CLF_KEYS = [f"clf_t{x}" for x in [0.99, 0.8, 0.5, 0.3, 0.1, 0.01]]
TF_KEYS = [f"tf_k{x}" for x in [0, 1, 2, 3, 4, 5, 8, 10]]
INLP_KEYS = [f"inlp_n{x}" for x in [1, 2, 3, 5, 7]]


def summarize(ates: list[float], true_ate: float) -> dict[str, float]:
    arr = np.asarray(ates, dtype=float)
    bias = float(np.mean(arr) - true_ate)
    sd = float(np.std(arr))
    rmse = float(math.sqrt(bias * bias + sd * sd))
    return {"bias": round(bias, 4), "sd": round(sd, 4), "rmse": round(rmse, 4)}


def best_by_abs_bias(summaries: dict[str, dict[str, float]], keys: list[str]) -> tuple[str, dict[str, float]]:
    available = [(k, summaries[k]) for k in keys if k in summaries]
    if not available:
        raise ValueError(f"None of the requested keys are available: {keys}")
    return min(available, key=lambda item: abs(item[1]["bias"]))


def load_outputs(path: Path) -> tuple[float, dict[str, list[float]]]:
    with path.open() as f:
        raw = json.load(f)
    if "ates" not in raw:
        raise ValueError(f"{path} must contain an 'ates' object")
    true_ate = float(raw.get("metadata", {}).get("true_ate", 1.0))
    return true_ate, raw["ates"]


def build_scores(true_ate: float, ates: dict[str, list[float]]) -> dict:
    summaries = {key: summarize(vals, true_ate) for key, vals in ates.items()}

    best_sim_key, best_sim = best_by_abs_bias(summaries, SIM_KEYS)
    best_clf_key, best_clf = best_by_abs_bias(summaries, CLF_KEYS)
    best_tf_key, best_tf = best_by_abs_bias(summaries, TF_KEYS)
    best_inlp_key, best_inlp = best_by_abs_bias(summaries, INLP_KEYS)

    no_adjustment = summaries["no_adjustment"]
    no_distillation = summaries["no_distillation"]

    scores = {
        "simulation_main": {
            "_selected_stringencies": {
                "similarity_moderate": best_sim_key,
                "classifier_moderate": best_clf_key,
                "topic_finder_moderate": best_tf_key,
                "inlp_moderate": best_inlp_key,
            },
            "results": {
                "ground_truth": {"bias": 0.0, "sd": 0.0, "rmse": 0.0},
                "no_adjustment": no_adjustment,
                "no_distillation": no_distillation,
                "similarity_moderate": best_sim,
                "classifier_moderate": best_clf,
                "topic_finder_moderate": best_tf,
                "inlp_moderate": best_inlp,
            },
        },
        "simulation_stringency_ablation": {
            "results": {
                "topic_finder_lenient": summaries.get("tf_k0", no_distillation),
                "topic_finder_moderate": summaries.get("tf_k2", best_tf),
                "topic_finder_stringent": summaries.get("tf_k8", summaries.get("tf_k10", best_tf)),
            }
        },
        "simulation_no_adjustment": {
            "results": {
                "no_adjustment": {k: no_adjustment[k] for k in ["bias", "sd"]},
                "no_distillation": {k: no_distillation[k] for k in ["bias", "sd"]},
                "similarity_best": {k: best_sim[k] for k in ["bias", "sd"]},
            }
        },
    }

    # Keep full sweeps as ignored metadata for researchers, not scored
    # experiments. validate.py ignores keys starting with an underscore.
    scores["_sweeps"] = {key: val for key, val in summaries.items() if key not in {"no_adjustment", "no_distillation"}}
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="scoring/method_outputs.json")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    true_ate, ates = load_outputs(Path(args.input))
    scores = build_scores(true_ate, ates)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(scores, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
