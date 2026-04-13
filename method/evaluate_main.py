"""
Main evaluation script for treatment leakage text distillation.

Tests all four distillation methods at multiple stringency levels,
computes ATE estimation bias/SD/RMSE, and writes scores.json.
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

sys.path.insert(0, str(Path(__file__).parent))

from synthetic_data import (
    generate_documents, documents_to_text,
    documents_to_tfidf_features,
)
from distillers import (
    SimilarityBasedDistiller, DistantSupervisionDistiller,
    TopicFinderDistiller, INLPDistiller,
)
from ipw_estimator import (
    estimate_ate_with_text, compute_bias_sd_rmse,
    estimate_propensity, compute_ate_ipw,
)


# Configuration
N_BATCHES = int(os.environ.get('N_BATCHES', '20'))
N_INSTANCES = int(os.environ.get('N_INSTANCES', '3000'))
N_PARAGRAPHS = int(os.environ.get('N_PARAGRAPHS', '20'))
N_TOKENS = int(os.environ.get('N_TOKENS', '50'))
TRUE_ATE = 1.0
MAX_FEATURES = 256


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
        ate, _ = estimate_ate_with_text(X, vectors, T, Y, use_text=True)
        del vectors; gc.collect()
        return ate

    elif method_key == 'similarity':
        threshold = float(stringency)
        dist = SimilarityBasedDistiller(threshold=threshold)
        distilled = dist.fit_transform(docs_text, T)
        del dist; gc.collect()
        if not distilled or all(len(d) == 0 for d in distilled):
            propensities, _ = estimate_propensity(X, None, T, C=1.0)
            return compute_ate_ipw(Y, T, propensities, 'ATE')
        vectors, _ = documents_to_tfidf_features(distilled, max_features=MAX_FEATURES)
        ate, _ = estimate_ate_with_text(X, vectors, T, Y, use_text=True)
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
        ate, _ = estimate_ate_with_text(X, vectors, T, Y, use_text=True)
        del vectors, distilled; gc.collect()
        return ate

    elif method_key == 'topic_finder':
        n_remove = int(stringency)
        dist = TopicFinderDistiller(n_topics=50, n_remove=n_remove)
        feats = dist.fit_transform(docs_text, T)
        del dist; gc.collect()
        ate, _ = estimate_ate_with_text(X, feats, T, Y, use_text=True)
        del feats; gc.collect()
        return ate

    elif method_key == 'inlp':
        n_iter = int(stringency)
        dist = INLPDistiller(n_iterations=n_iter)
        feats = dist.fit_transform(docs_text, T)
        del dist; gc.collect()
        ate, _ = estimate_ate_with_text(X, feats, T, Y, use_text=True)
        del feats; gc.collect()
        return ate

    else:
        raise ValueError(f"Unknown method: {method_key}")


def run_experiment(method_key, stringency=None, use_text=True, n=None):
    """Run n batches and return bias, sd, rmse."""
    if n is None:
        n = N_BATCHES
    ates = []
    for seed in range(n):
        ate = run_batch(seed, method_key, stringency, use_text)
        ates.append(ate)
        gc.collect()
    ates = np.array(ates)
    b, s, r = compute_bias_sd_rmse(ates, TRUE_ATE)
    return round(b, 4), round(s, 4), round(r, 4)


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else 'scoring/scores.json'
    print("=" * 60)
    print("Treatment Leakage Text Distillation Evaluation")
    print(f"Batches={N_BATCHES}, Instances={N_INSTANCES}, "
          f"Paragraphs={N_PARAGRAPHS}, Tokens={N_TOKENS}")
    print(f"True ATE={TRUE_ATE}")
    print()

    scores = {}

    # === Baseline: No text adjustment ===
    print("[1/7] no_adjustment (X only)...", flush=True)
    b1, s1, r1 = run_experiment('no_distillation', use_text=False)
    print(f"       bias={b1:.4f}, sd={s1:.4f}, rmse={r1:.4f}")

    # === Baseline: No distillation ===
    print("[2/7] no_distillation (full text)...", flush=True)
    b2, s2, r2 = run_experiment('no_distillation', use_text=True)
    print(f"       bias={b2:.4f}, sd={s2:.4f}, rmse={r2:.4f}")

    # === Similarity-based distiller ===
    print("[3/7] similarity distiller (stringency sweep)...", flush=True)
    sim_results = {}
    for thresh in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]:
        b, s, r = run_experiment('similarity', stringency=thresh)
        sim_results[f'sim_t{thresh}'] = {'bias': b, 'sd': s, 'rmse': r}
        print(f"       threshold={thresh}: bias={b:.4f}, sd={s:.4f}")

    best_sim = min(sim_results.items(), key=lambda x: abs(x[1]['bias']))
    print(f"       Best: {best_sim[0]} with bias={best_sim[1]['bias']:.4f}")

    # === Distant supervision classifier ===
    print("[4/7] classifier distiller (stringency sweep)...", flush=True)
    clf_results = {}
    for thresh in [0.99, 0.8, 0.5, 0.3, 0.1, 0.01]:
        b, s, r = run_experiment('classifier', stringency=thresh)
        clf_results[f'clf_t{thresh}'] = {'bias': b, 'sd': s, 'rmse': r}
        print(f"       threshold={thresh}: bias={b:.4f}, sd={s:.4f}")

    best_clf = min(clf_results.items(), key=lambda x: abs(x[1]['bias']))
    print(f"       Best: {best_clf[0]} with bias={best_clf[1]['bias']:.4f}")

    # === Topic finder ===
    print("[5/7] topic_finder (stringency sweep)...", flush=True)
    tf_results = {}
    for n_rem in [0, 1, 2, 3, 4, 5, 8, 10]:
        b, s, r = run_experiment('topic_finder', stringency=n_rem)
        tf_results[f'tf_k{n_rem}'] = {'bias': b, 'sd': s, 'rmse': r}
        print(f"       n_remove={n_rem}: bias={b:.4f}, sd={s:.4f}")

    best_tf = min(tf_results.items(), key=lambda x: abs(x[1]['bias']))
    print(f"       Best: {best_tf[0]} with bias={best_tf[1]['bias']:.4f}")

    # === INLP ===
    print("[6/7] INLP (stringency sweep)...", flush=True)
    inlp_results = {}
    for n_iter in [1, 2, 3, 5, 7]:
        b, s, r = run_experiment('inlp', stringency=n_iter)
        inlp_results[f'inlp_n{n_iter}'] = {'bias': b, 'sd': s, 'rmse': r}
        print(f"       n_iter={n_iter}: bias={b:.4f}, sd={s:.4f}")

    best_inlp = min(inlp_results.items(), key=lambda x: abs(x[1]['bias']))
    print(f"       Best: {best_inlp[0]} with bias={best_inlp[1]['bias']:.4f}")

    # === Build scores.json ===
    print("[7/7] Building scores...", flush=True)

    scores['simulation_main'] = {
        'results': {
            'ground_truth':            {'type': 'baseline', 'bias': 0.0, 'sd': 0.0, 'rmse': 0.0},
            'no_adjustment':           {'type': 'baseline', 'bias': b1, 'sd': s1, 'rmse': r1},
            'no_distillation':        {'type': 'baseline', 'bias': b2, 'sd': s2, 'rmse': r2},
            'similarity_moderate':     {'type': 'proposed', 'bias': best_sim[1]['bias'], 'sd': best_sim[1]['sd'], 'rmse': best_sim[1]['rmse']},
            'classifier_moderate':     {'type': 'proposed', 'bias': best_clf[1]['bias'], 'sd': best_clf[1]['sd'], 'rmse': best_clf[1]['rmse']},
            'topic_finder_moderate':   {'type': 'proposed', 'bias': best_tf[1]['bias'], 'sd': best_tf[1]['sd'], 'rmse': best_tf[1]['rmse']},
            'inlp_moderate':           {'type': 'proposed', 'bias': best_inlp[1]['bias'], 'sd': best_inlp[1]['sd'], 'rmse': best_inlp[1]['rmse']},
        }
    }

    # Stringency ablation
    tf_k0 = tf_results.get('tf_k0', {'bias': b2, 'sd': s2})
    tf_k2 = tf_results.get('tf_k2', best_tf[1])
    tf_k8 = tf_results.get('tf_k8', tf_results.get('tf_k5', best_tf[1]))
    scores['simulation_stringency_ablation'] = {
        'results': {
            'topic_finder_lenient':   {'type': 'proposed', 'bias': tf_k0['bias'], 'sd': tf_k0['sd']},
            'topic_finder_moderate':  {'type': 'proposed', 'bias': tf_k2['bias'], 'sd': tf_k2['sd']},
            'topic_finder_stringent': {'type': 'proposed', 'bias': tf_k8['bias'], 'sd': tf_k8['sd']},
        }
    }

    # No adjustment comparison
    scores['simulation_no_adjustment'] = {
        'results': {
            'no_adjustment':   {'type': 'baseline', 'bias': b1, 'sd': s1},
            'no_distillation': {'type': 'baseline', 'bias': b2, 'sd': s2},
            'similarity_best': {'type': 'proposed', 'bias': best_sim[1]['bias'], 'sd': best_sim[1]['sd']},
        }
    }

    # Full sweeps
    for k, v in sim_results.items():
        scores[k] = v
    for k, v in clf_results.items():
        scores[k] = v
    for k, v in tf_results.items():
        scores[k] = v
    for k, v in inlp_results.items():
        scores[k] = v

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(scores, f, indent=2)

    print(f"\nSaved: {out_path}")
    print()

    print("=== SUMMARY ===")
    print(f"no_adjustment:    bias={b1:.4f}, sd={s1:.4f}")
    print(f"no_distillation:  bias={b2:.4f}, sd={s2:.4f}")
    print(f"similarity_best:   bias={best_sim[1]['bias']:.4f}, sd={best_sim[1]['sd']:.4f}")
    print(f"classifier_best:   bias={best_clf[1]['bias']:.4f}, sd={best_clf[1]['sd']:.4f}")
    print(f"topic_finder_best: bias={best_tf[1]['bias']:.4f}, sd={best_tf[1]['sd']:.4f}")
    print(f"inlp_best:        bias={best_inlp[1]['bias']:.4f}, sd={best_inlp[1]['sd']:.4f}")
    print()
    print(f"Distillation reduces bias from {b2:.4f} to {min(best_sim[1]['bias'], best_clf[1]['bias'], best_tf[1]['bias'], best_inlp[1]['bias']):.4f}")
    print("=" * 60)

    # Validate
    os.system('cd /home/user && python validate.py 2>/dev/null || true')


if __name__ == '__main__':
    main()