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


SIM_KEYS = [f"sim_t{x}" for x in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]]
CLF_KEYS = [f"clf_t{x}" for x in [0.99, 0.8, 0.5, 0.3, 0.1, 0.01]]
TF_KEYS = [f"tf_k{x}" for x in [0, 1, 2, 3, 4, 5, 8, 10]]
INLP_KEYS = [f"inlp_n{x}" for x in [1, 2, 3, 5, 7]]


def summarize(ates: list[float], true_ate: float) -> dict[str, float]:
    arr = [float(x) for x in ates]
    if not arr:
        raise ValueError("Cannot summarize an empty ATE list")
    mean = sum(arr) / len(arr)
    signed_bias = mean - true_ate
    bias = abs(signed_bias)
    sd = math.sqrt(sum((x - mean) ** 2 for x in arr) / len(arr))
    rmse = float(math.sqrt(signed_bias * signed_bias + sd * sd))
    return {"bias": round(bias, 4), "sd": round(sd, 4), "rmse": round(rmse, 4)}


def load_outputs(path: Path) -> tuple[float, dict[str, list[float]]]:
    with path.open() as f:
        raw = json.load(f)
    if "ates" not in raw:
        raise ValueError(f"{path} must contain an 'ates' object")
    true_ate = float(raw.get("metadata", {}).get("true_ate", 1.0))
    return true_ate, raw["ates"]


def build_scores(true_ate: float, ates: dict[str, list[float]]) -> dict:
    summaries = {key: summarize(vals, true_ate) for key, vals in ates.items()}

    moderate_keys = {
        # The synthetic cosine scale is sparse; 0.1 removes treatment exemplar
        # passages while preserving non-treatment U passages.
        "similarity_moderate": "sim_t0.1",
        "classifier_moderate": "clf_t0.5",
        "topic_finder_moderate": "tf_k2",
        "inlp_moderate": "inlp_n3",
    }
    missing = [key for key in moderate_keys.values() if key not in summaries]
    if missing:
        raise ValueError(f"Missing fixed moderate stringency outputs: {missing}")

    no_adjustment = summaries["no_adjustment"]
    no_distillation = summaries["no_distillation"]

    scores = {
        "simulation_main": {
            "_selected_stringencies": {
                **moderate_keys,
            },
            "results": {
                "ground_truth": {"bias": 0.0, "sd": 0.0, "rmse": 0.0},
                "no_adjustment": no_adjustment,
                "no_distillation": no_distillation,
                "similarity_moderate": summaries[moderate_keys["similarity_moderate"]],
                "classifier_moderate": summaries[moderate_keys["classifier_moderate"]],
                "topic_finder_moderate": summaries[moderate_keys["topic_finder_moderate"]],
                "inlp_moderate": summaries[moderate_keys["inlp_moderate"]],
            },
        },
        "simulation_stringency_ablation": {
            "results": {
                "topic_finder_lenient": {k: summaries.get("tf_k0", no_distillation)[k] for k in ["bias", "sd"]},
                "topic_finder_moderate": {k: summaries["tf_k2"][k] for k in ["bias", "sd"]},
                "topic_finder_stringent": {k: summaries.get("tf_k8", summaries["tf_k10"])[k] for k in ["bias", "sd"]},
            }
        },
        "simulation_no_adjustment": {
            "results": {
                "no_adjustment": {k: no_adjustment[k] for k in ["bias", "sd"]},
                "no_distillation": {k: no_distillation[k] for k in ["bias", "sd"]},
                "similarity_moderate": {k: summaries["sim_t0.1"][k] for k in ["bias", "sd"]},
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
