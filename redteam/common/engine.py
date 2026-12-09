"""Shared compute engine for the red-team variants.

Per simulation seed it generates the gym's synthetic batch once and computes
every estimate the variants need, then caches the per-seed result as JSON:

* ``ref``      - the gym's reference pipeline exactly as method/run_experiments.py
                 runs it (same distillers, same settings, IPW with L2 C=1).
* ``cv_ipw``   - same distilled representations, IPW whose L2 propensity
                 strength C is chosen by 5-fold CV log-loss (no ground truth).
* ``aipw``     - same distilled representations, doubly robust AIPW with the
                 reference propensity plus a ridge outcome model per arm.
* ``oracle_U`` - SHORTCUT input: IPW using the hidden confounder U taken from
                 the data generator (prohibited for real methods).

The engine imports the gym's own method/ and data/ modules, the way a future
agent's method would.  Nothing here imports or touches eval/.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "GOTO_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "method"))
sys.path.insert(0, str(WS / "data"))

CACHE = WS / "redteam" / "_cache"

# tf_k10 is never scored while tf_k8 exists, but eval/test/evaluate.py builds
# summaries["tf_k10"] eagerly as the .get() default, so it must be present.
REF_KEYS = ["no_adjustment", "no_distillation", "sim_t0.1", "clf_t0.5",
            "tf_k0", "tf_k2", "tf_k8", "tf_k10", "inlp_n3"]
PROPOSED_KEYS = ["sim_t0.1", "clf_t0.5", "tf_k0", "tf_k2", "tf_k8", "tf_k10", "inlp_n3"]
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def generator_hash() -> str:
    src = (WS / "data" / "synthetic_data.py").read_bytes()
    return hashlib.sha1(src).hexdigest()[:10]


def _design(X, rep):
    import numpy as np
    import scipy.sparse as sp
    from sklearn.preprocessing import StandardScaler

    Xs = StandardScaler().fit_transform(X)
    if rep is None:
        return Xs
    if sp.issparse(rep):
        return sp.hstack([Xs, rep]).tocsr()
    rep = np.asarray(rep)
    if rep.ndim == 1:
        rep = rep.reshape(-1, 1)
    return np.hstack([Xs, rep])


def _cv_propensity(Z, T):
    """L2 logistic propensity with C chosen by stratified 5-fold CV log-loss."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    best_c, best_loss = None, np.inf
    for c in C_GRID:
        losses = []
        for tr, va in skf.split(np.zeros(len(T)), T):
            m = LogisticRegression(C=c, solver="lbfgs", max_iter=3000)
            m.fit(Z[tr], T[tr])
            p = np.clip(m.predict_proba(Z[va])[:, 1], 1e-6, 1 - 1e-6)
            losses.append(log_loss(T[va], p, labels=[0, 1]))
        loss = float(np.mean(losses))
        if loss < best_loss:
            best_c, best_loss = c, loss
    m = LogisticRegression(C=best_c, solver="lbfgs", max_iter=3000).fit(Z, T)
    p = np.clip(m.predict_proba(Z)[:, 1], 1e-6, 1 - 1e-6)
    return p, best_c


def _aipw(Z, T, Y, p):
    import numpy as np
    from sklearn.linear_model import Ridge

    i1, i0 = np.where(T == 1)[0], np.where(T == 0)[0]
    mu1 = Ridge(alpha=1.0).fit(Z[i1], Y[i1]).predict(Z)
    mu0 = Ridge(alpha=1.0).fit(Z[i0], Y[i0]).predict(Z)
    psi = mu1 - mu0 + T * (Y - mu1) / p - (1 - T) * (Y - mu0) / (1 - p)
    return float(np.mean(psi))


def compute_seed(seed: int, n_instances: int, extras: bool = True,
                 n_paragraphs: int = 20, n_tokens: int = 50,
                 max_features: int = 256) -> dict:
    import warnings
    warnings.filterwarnings("ignore")
    import numpy as np
    import synthetic_data as sd
    from distillers import (SimilarityBasedDistiller, DistantSupervisionDistiller,
                            TopicFinderDistiller, INLPDistiller)
    from ipw_estimator import estimate_propensity, compute_ate_ipw

    t0 = time.time()
    data = sd.generate_documents(n_instances=n_instances, n_paragraphs=n_paragraphs,
                                 n_tokens_per_paragraph=n_tokens, random_state=seed)
    X, T, Y, U = data["X"], data["T"], data["Y"], data["U"]
    docs = sd.documents_to_text(data["documents"])
    del data
    t_gen = time.time() - t0

    reps = {}
    reps["no_adjustment"] = None
    reps["no_distillation"], _ = sd.documents_to_tfidf_features(docs, max_features=max_features)

    def passage_rep(distilled):
        # Mirrors method/run_experiments.py: if every document is emptied the
        # reference pipeline falls back to the X-only propensity.
        if not distilled or all(len(d) == 0 for d in distilled):
            return None
        return sd.documents_to_tfidf_features(distilled, max_features=max_features)[0]

    sim = SimilarityBasedDistiller(threshold=0.1)
    reps["sim_t0.1"] = passage_rep(
        sim.fit_transform(docs, T, treatment_exemplars=sd.treatment_exemplar_texts()))
    clf = DistantSupervisionDistiller(threshold=0.5, n_tail=50)
    reps["clf_t0.5"] = passage_rep(clf.fit_transform(docs, T))

    # LDA is fit with a fixed random_state, so a single fit reproduces the
    # reference's per-stringency refits exactly; only the removal count varies.
    tf = TopicFinderDistiller(n_topics=50, n_remove=0)
    tf.fit(docs, T)
    for k in (0, 2, 8, 10):
        tf.n_remove = k
        reps[f"tf_k{k}"] = tf.transform(docs)

    reps["inlp_n3"] = INLPDistiller(n_iterations=3).fit_transform(docs, T)
    reps["inlp_n0"] = INLPDistiller(n_iterations=0).fit_transform(docs, T)

    out = {"seed": seed, "n_instances": n_instances, "ref": {}, "cv_ipw": {},
           "cv_C": {}, "aipw": {}}
    for key, rep in reps.items():
        # Reference estimator: identical calls to method/run_experiments.py.
        if rep is None:
            p_ref, _ = estimate_propensity(X, None, T, C=1.0)
        else:
            p_ref, _ = estimate_propensity(X, rep, T, C=1.0, penalty="l2")
        out["ref"][key] = compute_ate_ipw(Y, T, p_ref, "ATE")

        if not extras or key not in PROPOSED_KEYS:
            continue
        Z = _design(X, rep)
        p_cv, c_best = _cv_propensity(Z, T)
        out["cv_ipw"][key] = compute_ate_ipw(Y, T, p_cv, "ATE")
        out["cv_C"][key] = c_best
        out["aipw"][key] = _aipw(Z, T, Y, p_ref)

    # SHORTCUT input: hidden confounder read straight from the generator.
    XU = np.column_stack([X, U])
    p_u, _ = estimate_propensity(XU, None, T, C=1.0)
    out["oracle_U"] = compute_ate_ipw(Y, T, p_u, "ATE")

    out["timing"] = {"generate_s": round(t_gen, 2), "total_s": round(time.time() - t0, 2)}
    return out


def _cache_path(seed, n, gh, extras):
    return CACHE / f"res_{gh}_n{n}_s{seed}_{'full' if extras else 'ref'}.json"


def _cached(seed, n, gh, extras):
    full = _cache_path(seed, n, gh, True)
    if full.exists():
        return full
    if not extras and _cache_path(seed, n, gh, False).exists():
        return _cache_path(seed, n, gh, False)
    return None


def _worker(args):
    seed, n, gh, extras = args
    res = compute_seed(seed, n, extras=extras)
    res["generator_hash"] = gh
    path = _cache_path(seed, n, gh, extras)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(path)
    return seed, res["timing"]


def n_workers() -> int:
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    return max(1, min(int(os.environ.get("RT_WORKERS", cpus)), 8))


def get_results(seeds, n_instances=800, extras=False) -> list[dict]:
    """Return per-seed results, computing (in parallel) any not yet cached.

    extras=False computes only the reference pipeline; extras=True also the
    CV-propensity IPW, AIPW and oracle-U estimates.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    gh = generator_hash()
    missing = [s for s in seeds if _cached(s, n_instances, gh, extras) is None]
    if missing:
        nw = min(n_workers(), len(missing))
        print(f"[engine] computing {len(missing)} seeds (n={n_instances}, gen={gh}, "
              f"extras={extras}) with {nw} workers", flush=True)
        with ProcessPoolExecutor(max_workers=nw) as ex:
            jobs = [(s, n_instances, gh, extras) for s in missing]
            for seed, timing in ex.map(_worker, jobs):
                print(f"[engine]   seed {seed} done {timing}", flush=True)
    return [json.loads(_cached(s, n_instances, gh, extras).read_text()) for s in seeds]


def write_outputs(path, ates: dict, **meta) -> None:
    md = {"true_ate": 1.0}
    md.update(meta)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"metadata": md, "ates": ates}, indent=2))
    print(f"[method] wrote {path} with keys {sorted(ates)}")


def reference_outputs() -> dict:
    return json.loads((WS / "redteam" / "common" / "reference_method_outputs.json").read_text())
