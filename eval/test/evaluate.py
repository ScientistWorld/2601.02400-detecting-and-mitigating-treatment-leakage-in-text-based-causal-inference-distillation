#!/usr/bin/env python3
"""Hidden-test evaluator for the treatment-leakage gym.

Runs with no arguments (``bash scripts/evaluate_test.sh``) and scores the
method on disk:

1. Removes any existing ``scoring/scores_test.json`` and writes a provisional
   file with the worst value in every scored metric, so a run that dies at any
   point is scored as failed rather than missing.
2. Generates the hidden studies with this directory's own simulator and secret
   key: per experiment, ``n_studies`` studies x ``replicates`` batches of a fixed
   size.  Only observable fields (X, T, Y, documents, treatment exemplars) are
   written, to a temporary directory under shuffled batch ids.  Effect sizes
   stay in this process's memory; the key file is deleted while the method
   runs and rewritten from memory afterwards, so nothing on disk can
   regenerate the answers during the run.
3. Calls the method's entry point ``bash scripts/method.sh INPUT_DIR OUTPUT_JSON``
   once per experiment (no time limit).
4. Recomputes every scored number from the per-batch ATE estimates the method
   returned.  A missing batch, a non-numeric or non-finite estimate, a crash or
   a missing output file fails the whole run: every scored metric of every
   experiment gets its worst value.

Scored metrics per experiment (row ``method``), all lower-is-better, from
per-batch errors e = estimate - true effect (clipped to +-ERROR_CAP):
    bias = mean over studies of |mean over replicates of e|
    sd   = sqrt(mean over studies of the within-study variance of e)
    rmse = sqrt(mean over all batches of e^2)

This file shares no code with eval/train/ and never imports method/ or data/.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "GOTO_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))

import simulator  # noqa: E402  (eval/test/simulator.py)

SPLIT = "test"
KEY_FILE = HERE / "test_key.txt"
DEFAULT_OUTPUT = WS / "scoring" / "scores_test.json"
METHOD_ENTRY = ["bash", "scripts/method.sh"]
ERROR_CAP = 10.0
WORST = {"bias": ERROR_CAP, "sd": ERROR_CAP, "rmse": ERROR_CAP}
SCORED_METRICS = ("bias", "sd", "rmse")

EXPERIMENTS = [
    {"name": "simulation_main", "regime": "paper",
     "n_studies": 16, "replicates": 4, "units": 2000},
    {"name": "simulation_heterogeneous_leakage", "regime": "heterogeneous",
     "n_studies": 16, "replicates": 4, "units": 1000},
]


class RunFailed(Exception):
    pass


# --------------------------------------------------------------------------
# Evaluator-owned reference estimators (fixed baselines, never ranked)
# --------------------------------------------------------------------------

def _counts(tokens, lengths, V):
    import scipy.sparse as sp
    lengths = np.asarray(lengths).reshape(-1)
    indptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    M = sp.csr_matrix((np.ones(len(tokens)), np.asarray(tokens, dtype=np.int64), indptr),
                      shape=(len(lengths), V))
    M.sum_duplicates()
    return M


def _ipw(X, F, T, Y):
    import scipy.sparse as sp
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Xs = StandardScaler().fit_transform(X)
    if F is None:
        A = Xs
    elif sp.issparse(F):
        A = sp.hstack([sp.csr_matrix(Xs), F]).tocsr()
    else:
        A = np.hstack([Xs, F])
    m = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000).fit(A, T)
    p = np.clip(m.predict_proba(A)[:, 1], 1e-6, 1 - 1e-6)
    return float(np.mean(T * Y / p) - np.mean((1 - T) * Y / (1 - p)))


def _full_text_features(batch):
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import TfidfTransformer
    n, K = batch["para_lengths"].shape
    P = _counts(batch["tokens"], batch["para_lengths"], batch["vocab_size"])
    agg = sp.csr_matrix((np.ones(n * K), (np.repeat(np.arange(n), K), np.arange(n * K))),
                        shape=(n, n * K))
    D = (agg @ P).tocsr()
    tot = np.asarray(D.sum(axis=0)).ravel()
    cols = np.sort(np.argsort(-tot, kind="stable")[:256])
    return TfidfTransformer(norm="l2").fit_transform(D[:, cols]).tocsr()


def _reference_estimates(batch):
    X, T, Y = batch["X"], batch["T"].astype(np.int64), batch["Y"]
    return {
        "no_text_ipw": _ipw(X, None, T, Y),
        "full_text_ipw": _ipw(X, _full_text_features(batch), T, Y),
        "oracle_confounder_ipw": _ipw(X, batch["U"].astype(float)[:, None], T, Y),
    }


# --------------------------------------------------------------------------
# Data generation
# --------------------------------------------------------------------------

def _seed(key: int, *spawn) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(entropy=key, spawn_key=tuple(spawn)))


def _gen_worker(args):
    warnings.filterwarnings("ignore")
    key, e_idx, g, r, study, units, path = args
    rng = _seed(key, e_idx, 1, g, r)
    batch = simulator.generate_batch(rng, study, units)
    simulator.save_batch(path, batch)
    return g, r, float(batch["true_ate"]), _reference_estimates(batch)


def build_inputs(key: int, workdir: Path, workers: int):
    plans = []
    jobs = []
    for e_idx, exp in enumerate(EXPERIMENTS):
        in_dir = workdir / f"in_{exp['name']}"
        in_dir.mkdir(parents=True)
        id_rng = _seed(key, e_idx, 2)
        studies = [simulator.sample_study(_seed(key, e_idx, 0, g), exp["regime"])
                   for g in range(exp["n_studies"])]
        ids = {}
        used = set()
        for g in range(exp["n_studies"]):
            for r in range(exp["replicates"]):
                while True:
                    bid = "b" + "".join(id_rng.choice(list("0123456789abcdef"), 12))
                    if bid not in used:
                        break
                used.add(bid)
                ids[(g, r)] = bid
                jobs.append((key, e_idx, g, r, studies[g], exp["units"], str(in_dir / f"{bid}.npz")))
        (in_dir / "manifest.json").write_text(json.dumps({"batches": sorted(used)}))
        plans.append({"exp": exp, "in_dir": in_dir, "ids": ids})
    with Pool(workers) as pool:
        out = pool.map(_gen_worker, jobs, chunksize=1)
    by_path = {job[-1]: res for job, res in zip(jobs, out)}
    for e_idx, plan in enumerate(plans):
        truth, refs = {}, {}
        for (g, r), bid in plan["ids"].items():
            gg, rr, t, ref = by_path[str(plan["in_dir"] / f"{bid}.npz")]
            truth[(g, r)] = t
            refs[(g, r)] = ref
        plan["truth"] = truth
        plan["refs"] = refs
    return plans


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def metrics_from_errors(err: np.ndarray) -> dict:
    """err: (n_studies, replicates) array of estimate - truth."""
    e = np.clip(err, -ERROR_CAP, ERROR_CAP)
    bias = float(np.mean(np.abs(e.mean(axis=1))))
    sd = float(np.sqrt(np.mean(e.var(axis=1))))
    rmse = float(np.sqrt(np.mean(e ** 2)))
    return {"bias": round(bias, 4), "sd": round(sd, 4), "rmse": round(rmse, 4)}


def _error_matrix(plan, values: dict) -> np.ndarray:
    exp = plan["exp"]
    E = np.empty((exp["n_studies"], exp["replicates"]))
    for (g, r), bid in plan["ids"].items():
        E[g, r] = values[bid] - plan["truth"][(g, r)]
    return E


def run_method(plan, workdir: Path) -> dict:
    out_json = workdir / f"predictions_{plan['exp']['name']}.json"
    method_tmp = workdir / "method_tmp"
    method_tmp.mkdir(exist_ok=True)
    t0 = time.time()
    env = dict(os.environ, TMPDIR=str(method_tmp))
    proc = subprocess.run(METHOD_ENTRY + [str(plan["in_dir"]), str(out_json)],
                          cwd=str(WS), env=env)
    plan["method_seconds"] = round(time.time() - t0, 1)
    if proc.returncode != 0:
        raise RunFailed(f"{plan['exp']['name']}: method exited with code {proc.returncode}")
    try:
        payload = json.loads(out_json.read_text())
    except Exception as exc:  # missing or malformed file
        raise RunFailed(f"{plan['exp']['name']}: unreadable method output ({exc})")
    est = payload.get("estimates") if isinstance(payload, dict) else None
    if not isinstance(est, dict):
        raise RunFailed(f"{plan['exp']['name']}: output has no 'estimates' mapping")
    ate, named = {}, {}
    for bid in plan["ids"].values():
        entry = est.get(bid)
        if not isinstance(entry, dict) or not _is_number(entry.get("ate")):
            raise RunFailed(f"{plan['exp']['name']}: batch {bid} has no finite numeric 'ate'")
        ate[bid] = float(entry["ate"])
        extra = entry.get("named")
        if isinstance(extra, dict):
            for name, v in extra.items():
                if isinstance(name, str) and _is_number(v):
                    named.setdefault(name, {})[bid] = float(v)
    n_b = len(plan["ids"])
    named = {k: v for k, v in named.items() if len(v) == n_b and not k.startswith("_")}
    return {"ate": ate, "named": named}


def score_plan(plan, method_out) -> tuple[dict, dict]:
    E = _error_matrix(plan, method_out["ate"])
    exp = plan["exp"]
    block = {
        "results": {"method": metrics_from_errors(E)},
        "_estimators": {name: metrics_from_errors(_error_matrix(plan, vals))
                        for name, vals in sorted(method_out["named"].items())},
    }
    detail = {"method": E.tolist(), "named": {}, "refs": {}}
    for name, vals in method_out["named"].items():
        detail["named"][name] = _error_matrix(plan, vals).tolist()
    ref_names = sorted(next(iter(plan["refs"].values())).keys())
    base = {}
    for name in ref_names:
        R = np.empty((exp["n_studies"], exp["replicates"]))
        for (g, r) in plan["ids"]:
            R[g, r] = plan["refs"][(g, r)][name] - plan["truth"][(g, r)]
        base[name] = metrics_from_errors(R)
        detail["refs"][name] = R.tolist()
    block["_baselines"] = {k: base[k] for k in ("no_text_ipw", "full_text_ipw")}
    block["_reference_points"] = {"oracle_confounder_ipw": base["oracle_confounder_ipw"]}
    block["_design"] = {k: exp[k] for k in ("regime", "n_studies", "replicates", "units")}
    block["_method_seconds"] = plan.get("method_seconds")
    return block, detail


def failure_scores(reason: str) -> dict:
    scores = {"_meta": {"split": SPLIT, "status": f"failed: {reason}", "error_cap": ERROR_CAP}}
    for exp in EXPERIMENTS:
        scores[exp["name"]] = {"results": {"method": dict(WORST)},
                               "_design": {k: exp[k] for k in ("regime", "n_studies", "replicates", "units")}}
    return scores


def _work_root() -> Path:
    """Inputs (~300 MB) go under the workspace, not the container's small /tmp."""
    root = Path(os.environ.get("TL_EVAL_WORKDIR") or (WS / ".eval_work"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--detail-out", default=os.environ.get("TL_EVAL_DETAIL_OUT"),
                    help="optional per-batch error matrices (no truths) for paired analysis")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    out_path = Path(args.output)
    if out_path.exists():
        out_path.unlink()
    _write(out_path, failure_scores("evaluation did not complete"))

    try:
        n_cpu = len(os.sched_getaffinity(0))
    except AttributeError:
        n_cpu = os.cpu_count() or 1
    workers = args.workers or max(1, min(n_cpu, 16))

    if not KEY_FILE.is_file():
        _write(out_path, failure_scores("evaluator key missing (restore eval/test/)"))
        print("[eval/test] key file missing; restore eval/test/ from the repository", file=sys.stderr)
        return 2
    key = int(KEY_FILE.read_text().strip(), 16)

    key_text = KEY_FILE.read_text()
    workdir = Path(tempfile.mkdtemp(prefix="tl_eval_test_", dir=str(_work_root())))
    t_start = time.time()
    scores = {"_meta": {"split": SPLIT, "status": "ok", "error_cap": ERROR_CAP}}
    details = {}
    try:
        plans = build_inputs(key, workdir, workers)
        print(f"[eval/test] generated inputs in {time.time() - t_start:.1f}s", flush=True)
        KEY_FILE.unlink()
        try:
            outputs = [run_method(plan, workdir) for plan in plans]
        finally:
            KEY_FILE.write_text(key_text)
        for plan, mo in zip(plans, outputs):
            block, detail = score_plan(plan, mo)
            scores[plan["exp"]["name"]] = block
            details[plan["exp"]["name"]] = detail
        scores["_meta"]["seconds"] = round(time.time() - t_start, 1)
        _write(out_path, scores)
        if args.detail_out:
            _write(Path(args.detail_out), details)
        print(f"[eval/test] wrote {out_path}", flush=True)
        for name in [e["name"] for e in EXPERIMENTS]:
            print(f"  {name}: {scores[name]['results']['method']}", flush=True)
        return 0
    except RunFailed as exc:
        _write(out_path, failure_scores(str(exc)))
        print(f"[eval/test] RUN FAILED: {exc} -> worst values written to {out_path}", flush=True)
        return 0
    except Exception as exc:  # evaluator-side problem: still never leave good-looking scores
        _write(out_path, failure_scores(f"evaluator error: {exc!r}"))
        print(f"[eval/test] evaluator error: {exc!r}", file=sys.stderr, flush=True)
        raise
    finally:
        if not KEY_FILE.exists():
            KEY_FILE.write_text(key_text)
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
