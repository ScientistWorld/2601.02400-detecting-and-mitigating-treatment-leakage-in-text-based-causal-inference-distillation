#!/usr/bin/env python3
"""Held-out test-slice evaluator for ATE distillation artifacts.

This script is method-agnostic: it reads per-batch ATE estimates from the
artifact produced by the method run and computes scores on the held-out half of
the simulation batches. It does not import from method/ or eval/train/.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable


SLICE_NAME = "test"
SPLIT_RULE = "odd batch indices from each per-method ATE list"


def summarize(ates: list[float], true_ate: float) -> dict[str, float]:
    arr = [float(x) for x in ates]
    if not arr:
        raise ValueError("Cannot summarize an empty ATE list")
    mean = sum(arr) / len(arr)
    signed_bias = mean - true_ate
    bias = abs(signed_bias)
    sd = math.sqrt(sum((x - mean) ** 2 for x in arr) / len(arr))
    rmse = math.sqrt(signed_bias * signed_bias + sd * sd)
    return {"bias": round(bias, 4), "sd": round(sd, 4), "rmse": round(rmse, 4)}


def slice_odd(values: Iterable[float]) -> list[float]:
    sliced = [float(value) for index, value in enumerate(values) if index % 2 == 1]
    if not sliced:
        raise ValueError(f"{SLICE_NAME} split is empty; need at least two ATE estimates")
    return sliced


def load_outputs(path: Path) -> tuple[float, dict[str, list[float]], dict]:
    with path.open() as f:
        raw = json.load(f)
    if "ates" not in raw or not isinstance(raw["ates"], dict):
        raise ValueError(f"{path} must contain an 'ates' object")
    true_ate = float(raw.get("metadata", {}).get("true_ate", 1.0))
    sliced_ates = {key: slice_odd(values) for key, values in raw["ates"].items()}
    metadata = dict(raw.get("metadata", {}))
    metadata.update(
        {
            "slice": SLICE_NAME,
            "split_rule": SPLIT_RULE,
            "source_batches": metadata.get("n_batches"),
            "scored_batches_per_method": {
                key: len(values) for key, values in sliced_ates.items()
            },
        }
    )
    return true_ate, sliced_ates, metadata


def build_scores(true_ate: float, ates: dict[str, list[float]], metadata: dict) -> dict:
    summaries = {key: summarize(vals, true_ate) for key, vals in ates.items()}

    moderate_keys = {
        "similarity_moderate": "sim_t0.1",
        "classifier_moderate": "clf_t0.5",
        "topic_finder_moderate": "tf_k2",
        "inlp_moderate": "inlp_n3",
    }
    required = {
        "no_adjustment",
        "no_distillation",
        "tf_k2",
        "sim_t0.1",
        *moderate_keys.values(),
    }
    missing = sorted(key for key in required if key not in summaries)
    if missing:
        raise ValueError(f"Missing required ATE outputs: {missing}")

    no_adjustment = summaries["no_adjustment"]
    no_distillation = summaries["no_distillation"]

    return {
        "_metadata": metadata,
        "simulation_main": {
            "_slice": SLICE_NAME,
            "_split_rule": SPLIT_RULE,
            "_selected_stringencies": moderate_keys,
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
            "_slice": SLICE_NAME,
            "_split_rule": SPLIT_RULE,
            "results": {
                "topic_finder_lenient": {
                    key: summaries.get("tf_k0", no_distillation)[key]
                    for key in ["bias", "sd"]
                },
                "topic_finder_moderate": {
                    key: summaries["tf_k2"][key] for key in ["bias", "sd"]
                },
                "topic_finder_stringent": {
                    key: summaries.get("tf_k8", summaries["tf_k10"])[key]
                    for key in ["bias", "sd"]
                },
            },
        },
        "simulation_no_adjustment": {
            "_slice": SLICE_NAME,
            "_split_rule": SPLIT_RULE,
            "results": {
                "no_adjustment": {key: no_adjustment[key] for key in ["bias", "sd"]},
                "no_distillation": {
                    key: no_distillation[key] for key in ["bias", "sd"]
                },
                "similarity_moderate": {
                    key: summaries["sim_t0.1"][key] for key in ["bias", "sd"]
                },
            },
        },
        "_sweeps": {
            key: val
            for key, val in summaries.items()
            if key not in {"no_adjustment", "no_distillation"}
        },
    }


def result_keys(scores: dict) -> dict[str, set[str]]:
    keys: dict[str, set[str]] = {}
    for exp_name, exp in scores.items():
        if exp_name.startswith("_") or not isinstance(exp, dict):
            continue
        results = exp.get("results")
        if isinstance(results, dict):
            keys[exp_name] = {
                method_name
                for method_name in results
                if not method_name.startswith("_")
            }
    return keys


def assert_matches_train(scores: dict, train_path: Path) -> None:
    """Fail early if held-out scoring would compare a different method set."""
    if not train_path.exists():
        return
    with train_path.open() as f:
        train_scores = json.load(f)
    train_keys = result_keys(train_scores)
    test_keys = result_keys(scores)
    if train_keys != test_keys:
        raise ValueError(
            "Test result keys do not match scoring/scores_train.json: "
            f"train={train_keys}, test={test_keys}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="scoring/method_outputs.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()

    true_ate, ates, metadata = load_outputs(Path(args.input))
    scores = build_scores(true_ate, ates, metadata)
    assert_matches_train(scores, Path("scoring/scores_train.json"))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(scores, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
