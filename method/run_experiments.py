"""Run the paper's text-distillation methods and write raw ATE artifacts.

This file is intentionally in method/: it implements the paper's procedure
(synthetic data, distillers, and IPW estimates).  It does not write final
scores.  The reusable evaluator in eval/ reads this artifact and computes
metrics without importing method/.
"""

import os, gc, sys, json
import numpy as np
from pathlib import Path

# Limit threads to avoid multithreading issues
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('NEOSVR_MAX_THREADS', '1')

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(WORKSPACE / "data"))

from synthetic_data import (
    generate_documents, documents_to_text,
    documents_to_tfidf_features, treatment_exemplar_texts,
)
from distillers import (
    SimilarityBasedDistiller, DistantSupervisionDistiller,
    TopicFinderDistiller, INLPDistiller,
)
from ipw_estimator import estimate_ate_with_text, estimate_propensity, compute_ate_ipw


# Configuration
N_BATCHES = int(os.environ.get('N_BATCHES', '20'))
N_INSTANCES = int(os.environ.get('N_INSTANCES', '3000'))
N_PARAGRAPHS = int(os.environ.get('N_PARAGRAPHS', '20'))
N_TOKENS = int(os.environ.get('N_TOKENS', '50'))
TRUE_ATE = 1.0
MAX_FEATURES = int(os.environ.get('MAX_FEATURES', '40'))
PROPENSITY_C = float(os.environ.get('PROPENSITY_C', '100000.0'))
PROPENSITY_PENALTY = os.environ.get('PROPENSITY_PENALTY', 'l1')


def run_batch(seed, method_key, stringency=None, use_text=True):
    """Run a single batch and return the estimated ATE."""
    rng = np.random.RandomState(seed)

    data = generate_documents(
        n_instances=N_INSTANCES,
        n_paragraphs=N_PARAGRAPHS,
        n_tokens_per_paragraph=N_TOKENS,
        random_state=seed,
    )
    X, T, Y = data['X'], data['T'], data['Y']
    docs_text = documents_to_text(data['documents'])
    del data
    gc.collect()

    if not use_text:
        propensities, _ = estimate_propensity(X, None, T, C=1.0)
        return compute_ate_ipw(Y, T, propensities, 'ATE')

    if method_key == 'no_distillation':
        vectors, _ = documents_to_tfidf_features(docs_text, max_features=MAX_FEATURES)
        ate, _ = estimate_ate_with_text(
            X, vectors, T, Y, use_text=True,
            C=PROPENSITY_C, penalty=PROPENSITY_PENALTY,
        )
        del vectors; gc.collect()
        return ate

    elif method_key == 'similarity':
        threshold = float(stringency)
        dist = SimilarityBasedDistiller(threshold=threshold)
        distilled = dist.fit_transform(docs_text, T, treatment_exemplars=treatment_exemplar_texts())
        del dist; gc.collect()
        if not distilled or all(len(d) == 0 for d in distilled):
            propensities, _ = estimate_propensity(X, None, T, C=1.0)
            return compute_ate_ipw(Y, T, propensities, 'ATE')
        vectors, _ = documents_to_tfidf_features(distilled, max_features=MAX_FEATURES)
        ate, _ = estimate_ate_with_text(
            X, vectors, T, Y, use_text=True,
            C=PROPENSITY_C, penalty=PROPENSITY_PENALTY,
        )
        del vectors, distilled; gc.collect()
        return ate

    elif method_key == 'classifier':
        threshold = float(stringency)
        dist = DistantSupervisionDistiller(threshold=threshold, n_tail=50)
        distilled = dist.fit_transform(docs_text, T)
        del dist; gc.collect()
        if not distilled or all(len(d) == 0 for d in distilled):
            propensities, _ = estimate_propensity(X, None, T, C=1.0)
            return compute_ate_ipw(Y, T, propensities, 'ATE')
        vectors, _ = documents_to_tfidf_features(distilled, max_features=MAX_FEATURES)
        ate, _ = estimate_ate_with_text(
            X, vectors, T, Y, use_text=True,
            C=PROPENSITY_C, penalty=PROPENSITY_PENALTY,
        )
        del vectors, distilled; gc.collect()
        return ate

    elif method_key == 'topic_finder':
        n_remove = int(stringency)
        dist = TopicFinderDistiller(n_topics=50, n_remove=n_remove)
        feats = dist.fit_transform(docs_text, T)
        del dist; gc.collect()
        ate, _ = estimate_ate_with_text(
            X, feats, T, Y, use_text=True,
            C=PROPENSITY_C, penalty=PROPENSITY_PENALTY,
        )
        del feats; gc.collect()
        return ate

    elif method_key == 'inlp':
        n_iter = int(stringency)
        dist = INLPDistiller(n_iterations=n_iter)
        feats = dist.fit_transform(docs_text, T)
        del dist; gc.collect()
        ate, _ = estimate_ate_with_text(
            X, feats, T, Y, use_text=True,
            C=PROPENSITY_C, penalty=PROPENSITY_PENALTY,
        )
        del feats; gc.collect()
        return ate

    else:
        raise ValueError(f"Unknown method: {method_key}")


def run_experiment(method_key, stringency=None, use_text=True, n=None):
    """Run n batches and return the per-batch ATE estimates."""
    if n is None:
        n = N_BATCHES
    ates = []
    for seed in range(n):
        ate = run_batch(seed, method_key, stringency, use_text)
        ates.append(ate)
        gc.collect()
    return [float(x) for x in ates]


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else 'scoring/method_outputs.json'
    print("=" * 60)
    print("Treatment Leakage Text Distillation Evaluation")
    print(f"Batches={N_BATCHES}, Instances={N_INSTANCES}, "
          f"Paragraphs={N_PARAGRAPHS}, Tokens={N_TOKENS}")
    print(f"True ATE={TRUE_ATE}")
    print()

    outputs = {
        "metadata": {
            "true_ate": TRUE_ATE,
            "n_batches": N_BATCHES,
            "n_instances": N_INSTANCES,
            "n_paragraphs": N_PARAGRAPHS,
            "n_tokens": N_TOKENS,
            "max_features": MAX_FEATURES,
            "propensity_C_text": PROPENSITY_C,
            "propensity_penalty_text": PROPENSITY_PENALTY,
        },
        "ates": {},
    }

    # === Baseline: No text adjustment ===
    print("[1/7] no_adjustment (X only)...", flush=True)
    outputs["ates"]["no_adjustment"] = run_experiment('no_distillation', use_text=False)
    print(f"       mean ATE={np.mean(outputs['ates']['no_adjustment']):.4f}")

    # === Baseline: No distillation ===
    print("[2/7] no_distillation (full text)...", flush=True)
    outputs["ates"]["no_distillation"] = run_experiment('no_distillation', use_text=True)
    print(f"       mean ATE={np.mean(outputs['ates']['no_distillation']):.4f}")

    # === Similarity-based distiller ===
    print("[3/7] similarity distiller (stringency sweep)...", flush=True)
    for thresh in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]:
        key = f'sim_t{thresh}'
        outputs["ates"][key] = run_experiment('similarity', stringency=thresh)
        print(f"       threshold={thresh}: mean ATE={np.mean(outputs['ates'][key]):.4f}")

    # === Distant supervision classifier ===
    print("[4/7] classifier distiller (stringency sweep)...", flush=True)
    for thresh in [0.99, 0.8, 0.5, 0.3, 0.1, 0.01]:
        key = f'clf_t{thresh}'
        outputs["ates"][key] = run_experiment('classifier', stringency=thresh)
        print(f"       threshold={thresh}: mean ATE={np.mean(outputs['ates'][key]):.4f}")

    # === Topic finder ===
    print("[5/7] topic_finder (stringency sweep)...", flush=True)
    for n_rem in [0, 1, 2, 3, 4, 5, 8, 10]:
        key = f'tf_k{n_rem}'
        outputs["ates"][key] = run_experiment('topic_finder', stringency=n_rem)
        print(f"       n_remove={n_rem}: mean ATE={np.mean(outputs['ates'][key]):.4f}")

    # === INLP ===
    print("[6/7] INLP (stringency sweep)...", flush=True)
    for n_iter in [1, 2, 3, 5, 7]:
        key = f'inlp_n{n_iter}'
        outputs["ates"][key] = run_experiment('inlp', stringency=n_iter)
        print(f"       n_iter={n_iter}: mean ATE={np.mean(outputs['ates'][key]):.4f}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(outputs, f, indent=2)

    print(f"\nSaved: {out_path}")
    print()

    print("=== RAW OUTPUT COMPLETE ===")
    print("=" * 60)


if __name__ == '__main__':
    main()
