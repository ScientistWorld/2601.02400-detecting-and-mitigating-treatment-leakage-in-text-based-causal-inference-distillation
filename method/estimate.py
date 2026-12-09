#!/usr/bin/env python3
"""Reference method: text distillation + IPW (the paper's simulation pipeline).

Interface (see briefing/evaluation.md):

    python3 method/estimate.py --input-dir DIR --output OUT.json

DIR holds ``manifest.json`` and one ``<batch_id>.npz`` per batch.  For every
batch the method writes one ATE estimate ``ate`` plus, optionally, a dict of
``named`` estimates that the evaluator reports as unranked diagnostics.

The ranked estimate is the paper's similarity-based passage distiller at
moderate stringency (b = 0.15) followed by IPW with an L2 logistic propensity
model on standardised X and 256-term TF-IDF of the remaining passages.  The
named diagnostics cover all four distillers across the stringency sweep, plus
the full-text and no-text baselines, i.e. the paper's sensitivity analysis.

Environment knobs (method-side only; the evaluator fixes all data):
    TL_DIAGNOSTICS  sweep (default) | moderate | none
    TL_PRIMARY      name of the estimate reported as ``ate``
    TL_WORKERS      number of worker processes (default: available CPUs, max 16)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "GOTO_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "data"))

from synthetic_data import load_batch, load_input_dir  # noqa: E402
from text_features import Batch, tfidf_top_terms  # noqa: E402
from distillers import (DistantSupervisionDistiller, INLPDistiller,  # noqa: E402
                        SimilarityDistiller, TopicFinderDistiller)
from ipw_estimator import ate_with_text  # noqa: E402

SWEEP = {
    "similarity": [0.05, 0.1, 0.15, 0.2, 0.3, 0.5],      # remove passage if score > b
    "classifier": [0.01, 0.1, 0.3, 0.5, 0.8, 0.99],      # remove passage if score > b
    "topic_finder": [0, 1, 2, 4, 8, 16],                 # topics removed
    "inlp": [1, 2, 3, 5, 7],                             # projections
}
MODERATE = {"similarity": 0.15, "classifier": 0.5, "topic_finder": 2, "inlp": 3}
PARAM = {"similarity": "b", "classifier": "b", "topic_finder": "k", "inlp": "n"}
DEFAULT_PRIMARY = "similarity_b0.15"


def setting_name(family: str, value) -> str:
    return f"{family}_{PARAM[family]}{value:g}"


def parse_name(name: str):
    if name in ("full_text", "no_text"):
        return name, None
    family, _, rest = name.rpartition("_")
    if family not in PARAM or not rest.startswith(PARAM[family]):
        raise ValueError(f"unknown estimator name {name!r}")
    value = float(rest[len(PARAM[family]):])
    return family, (int(value) if family in ("topic_finder", "inlp") else value)


def requested_names(level: str, primary: str) -> list[str]:
    names = []
    if level == "moderate":
        names = ["no_text", "full_text"] + [setting_name(f, v) for f, v in MODERATE.items()]
    elif level == "sweep":
        names = ["no_text", "full_text"] + [setting_name(f, v) for f, vs in SWEEP.items() for v in vs]
    elif level != "none":
        raise ValueError(f"TL_DIAGNOSTICS must be sweep|moderate|none, got {level!r}")
    if primary not in names:
        names.append(primary)
    return names


def _ate_from_doc_counts(b: Batch, doc_counts) -> float:
    if doc_counts.nnz == 0:
        return ate_with_text(b.X, None, b.T, b.Y)
    return ate_with_text(b.X, tfidf_top_terms(doc_counts), b.T, b.Y)


def estimate_batch(path: str, names: list[str]) -> dict:
    warnings.filterwarnings("ignore")
    b = Batch(load_batch(path))
    wanted: dict[str, list] = {}
    for name in names:
        fam, val = parse_name(name)
        wanted.setdefault(fam, []).append((name, val))

    out: dict[str, float] = {}
    if "no_text" in wanted:
        out["no_text"] = ate_with_text(b.X, None, b.T, b.Y)
    if "full_text" in wanted:
        out["full_text"] = _ate_from_doc_counts(b, b.docs)
    for fam, distiller in (("similarity", SimilarityDistiller()),
                           ("classifier", DistantSupervisionDistiller())):
        if fam in wanted:
            scores = distiller.passage_scores(b)
            for name, thr in wanted[fam]:
                out[name] = _ate_from_doc_counts(b, b.docs_keeping(scores <= thr))
    if "topic_finder" in wanted:
        tf = TopicFinderDistiller().fit(b)
        for name, k in wanted["topic_finder"]:
            Z = tf.features(k)
            out[name] = ate_with_text(b.X, Z if Z.shape[1] else None, b.T, b.Y)
    if "inlp" in wanted:
        reps = INLPDistiller().representations(b, max(v for _, v in wanted["inlp"]))
        for name, n_iter in wanted["inlp"]:
            out[name] = ate_with_text(b.X, reps[n_iter], b.T, b.Y)
    return out


def _worker(args):
    bid, path, names = args
    return bid, estimate_batch(str(path), names)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    level = os.environ.get("TL_DIAGNOSTICS", "sweep")
    primary = os.environ.get("TL_PRIMARY", DEFAULT_PRIMARY)
    names = requested_names(level, primary)
    batches = load_input_dir(args.input_dir)
    try:
        n_cpu = len(os.sched_getaffinity(0))
    except AttributeError:
        n_cpu = os.cpu_count() or 1
    workers = max(1, min(int(os.environ.get("TL_WORKERS", min(n_cpu, 16))), len(batches)))

    t0 = time.time()
    results = {}
    jobs = [(bid, path, names) for bid, path in batches]
    if workers == 1:
        for job in jobs:
            bid, est = _worker(job)
            results[bid] = est
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for bid, est in pool.map(_worker, jobs):
                results[bid] = est
    payload = {
        "method": "paper_similarity_distiller_ipw",
        "primary": primary,
        "estimates": {bid: {"ate": est[primary], "named": est} for bid, est in results.items()},
    }
    Path(args.output).write_text(json.dumps(payload))
    print(f"[method] {len(batches)} batches, {len(names)} estimators, {workers} workers, "
          f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
