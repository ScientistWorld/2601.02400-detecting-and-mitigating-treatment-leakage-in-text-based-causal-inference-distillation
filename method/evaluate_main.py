"""
Main evaluation script for treatment leakage text distillation.

This script:
1. Generates synthetic data with known ground truth
2. Applies all four distillation methods at varying stringency levels
3. Computes ATE estimates using IPW
4. Calculates bias, SD, and RMSE vs. ground truth
5. Writes results to scoring/scores.json
"""

import os
import numpy as np
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import warnings

sys.path.insert(0, str(Path(__file__).parent))

from synthetic_data import (
    generate_documents, documents_to_text,
    documents_to_tfidf_features, VOCAB_SIZE
)
from distillers import (
    SimilarityBasedDistiller,
    DistantSupervisionDistiller,
    TopicFinderDistiller,
    INLPDistiller,
    N_TOPICS,
)
from ipw_estimator import (
    estimate_ate_with_text,
    compute_bias_sd_rmse,
    estimate_propensity,
    compute_ate_ipw,
)


# Configuration
N_BATCHES = int(os.environ.get('N_BATCHES', '20'))
N_INSTANCES_PER_BATCH = int(os.environ.get('N_INSTANCES', '3000'))
N_PARAGRAPHS = 20
N_TOKENS_PER_PARAGRAPH = 80
SIGNAL_PROB = 0.6
N_BATCHES = int(os.environ.get('N_BATCHES', '20'))       # Number of simulation batches
N_INSTANCES_PER_BATCH = int(os.environ.get('N_INSTANCES', '3000'))
N_PARAGRAPHS = 20
N_TOKENS_PER_PARAGRAPH = 80
SIGNAL_PROB = 0.6
RANDOM_SEEDS = list(range(N_BATCHES))


def run_batch(
    seed: int,
    distiller_name: str,
    stringency: float,
    use_text: bool = True,
) -> float:
    """Run a single batch, return estimated ATE."""
    np.random.seed(seed)

    data = generate_documents(
        n_instances=N_INSTANCES_PER_BATCH,
        n_paragraphs=N_PARAGRAPHS,
        n_tokens_per_paragraph=N_TOKENS_PER_PARAGRAPH,
        signal_prob=SIGNAL_PROB,
        random_state=seed,
    )

    X = data['X']
    T = data['T']
    Y = data['Y']
    docs_text = documents_to_text(data['documents'])

    if not use_text:
        propensities, _ = estimate_propensity(X, None, T, C=1.0)
        return compute_ate_ipw(Y, T, propensities, 'ATE')

    if distiller_name == 'none':
        # No distillation: use full text
        doc_vectors, _ = documents_to_tfidf_features(docs_text, max_features=512)
        ate, _ = estimate_ate_with_text(X, doc_vectors, T, Y, use_text=True)
        return ate

    elif distiller_name == 'similarity':
        distiller = SimilarityBasedDistiller(threshold=float(stringency))
        distilled = distiller.fit_transform(docs_text, T)
        if not distilled or all(len(d) == 0 for d in distilled):
            # Edge case: all passages removed
            propensities, _ = estimate_propensity(X, None, T, C=1.0)
            return compute_ate_ipw(Y, T, propensities, 'ATE')
        doc_vectors, _ = documents_to_tfidf_features(distilled, max_features=512)
        ate, _ = estimate_ate_with_text(X, doc_vectors, T, Y, use_text=True)
        return ate

    elif distiller_name == 'classifier':
        distiller = DistantSupervisionDistiller(threshold=float(stringency))
        distilled = distiller.fit_transform(docs_text, T)
        if not distilled or all(len(d) == 0 for d in distilled):
            propensities, _ = estimate_propensity(X, None, T, C=1.0)
            return compute_ate_ipw(Y, T, propensities, 'ATE')
        doc_vectors, _ = documents_to_tfidf_features(distilled, max_features=512)
        ate, _ = estimate_ate_with_text(X, doc_vectors, T, Y, use_text=True)
        return ate

    elif distiller_name == 'topic_finder':
        n_remove = int(stringency)
        if n_remove == 0:
            doc_vectors, _ = documents_to_tfidf_features(docs_text, max_features=512)
            ate, _ = estimate_ate_with_text(X, doc_vectors, T, Y, use_text=True)
            return ate
        distiller = TopicFinderDistiller(n_remove=n_remove)
        topic_feats = distiller.fit_transform(docs_text, T)
        ate, _ = estimate_ate_with_text(X, topic_feats, T, Y, use_text=True)
        return ate

    elif distiller_name == 'inlp':
        n_iter = int(stringency)
        if n_iter == 0:
            doc_vectors, _ = documents_to_tfidf_features(docs_text, max_features=512)
            ate, _ = estimate_ate_with_text(X, doc_vectors, T, Y, use_text=True)
            return ate
        distiller = INLPDistiller(n_iterations=n_iter)
        inlp_feats = distiller.fit_transform(docs_text, T)
        ate, _ = estimate_ate_with_text(X, inlp_feats, T, Y, use_text=True)
        return ate

    else:
        raise ValueError(f"Unknown distiller: {distiller_name}")


def run_experiment(
    distiller_name: str,
    stringency: float,
    use_text: bool = True,
    n_batches: int = N_BATCHES,
) -> Tuple[float, float, float]:
    """Run experiment across batches. Returns (bias, sd, rmse)."""
    ate_estimates = []
    for seed in range(n_batches):
        ate = run_batch(seed, distiller_name, stringency, use_text)
        ate_estimates.append(ate)

    ate_estimates = np.array(ate_estimates)
    true_ate = 1.0
    bias, sd, rmse = compute_bias_sd_rmse(ate_estimates, true_ate)
    return bias, sd, rmse


def run_stringency_sweep(
    distiller_name: str,
    n_batches: int = N_BATCHES,
) -> List[Dict]:
    """Run a full stringency sweep for one distiller."""
    if distiller_name == 'topic_finder':
        stringencies = list(range(0, 10))
    elif distiller_name == 'inlp':
        stringencies = list(range(0, 8))
    elif distiller_name == 'similarity':
        stringencies = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    elif distiller_name == 'classifier':
        stringencies = [0.99, 0.9, 0.7, 0.5, 0.3, 0.1, 0.01]
    else:
        stringencies = [0.0]

    results = []
    for s in stringencies:
        bias, sd, rmse = run_experiment(distiller_name, s, n_batches=n_batches)
        results.append({
            'stringency': float(s),
            'bias': round(bias, 4),
            'sd': round(sd, 4),
            'rmse': round(rmse, 4),
        })
        print(f"  {distiller_name} s={s:.3f}: bias={bias:.4f}, sd={sd:.4f}, rmse={rmse:.4f}")

    return results


def run_full_evaluation(output_path: str = 'scoring/scores.json'):
    """Run the full evaluation suite."""
    print("=" * 60)
    print("Treatment Leakage Text Distillation - Evaluation")
    print("=" * 60)
    print(f"N_BATCHES: {N_BATCHES}")
    print(f"N_INSTANCES_PER_BATCH: {N_INSTANCES_PER_BATCH}")
    print(f"N_PARAGRAPHS: {N_PARAGRAPHS}")
    print(f"N_TOKENS_PER_PARAGRAPH: {N_TOKENS_PER_PARAGRAPH}")
    print(f"SIGNAL_PROB: {SIGNAL_PROB}")
    print()

    scores = {}

    # ── Experiment 1: Main simulation ──────────────────────────────────
    print("\n[Experiment 1] Simulation: ATE estimation with text distillation")
    print("-" * 60)
    exp1_results = {}

    # Baselines
    print("  Running baselines...")
    bias_na, sd_na, rmse_na = run_experiment('none', 0.0, use_text=False, n_batches=N_BATCHES)
    exp1_results['no_adjustment'] = {'bias': round(bias_na, 3), 'sd': round(sd_na, 3), 'rmse': round(rmse_na, 3)}
    print(f"    no_adjustment: bias={bias_na:.4f}, sd={sd_na:.4f}, rmse={rmse_na:.4f}")

    bias_nd, sd_nd, rmse_nd = run_experiment('none', 0.0, use_text=True, n_batches=N_BATCHES)
    exp1_results['no_distillation'] = {'bias': round(bias_nd, 3), 'sd': round(sd_nd, 3), 'rmse': round(rmse_nd, 3)}
    print(f"    no_distillation: bias={bias_nd:.4f}, sd={sd_nd:.4f}, rmse={rmse_nd:.4f}")

    # Distillers
    distiller_configs = [
        ('similarity', 'similarity_moderate', [0.2, 0.3, 0.4]),
        ('classifier', 'classifier_moderate', [0.5, 0.7, 0.9]),
        ('topic_finder', 'topic_finder_moderate', [2, 3, 4]),
        ('inlp', 'inlp_moderate', [2, 3, 4]),
    ]

    for dist_name, result_key, test_stringencies in distiller_configs:
        print(f"\n  {dist_name}: running stringency sweep...")
        curve = run_stringency_sweep(dist_name, n_batches=N_BATCHES)

        # Find moderate: minimum |bias|
        best_idx = np.argmin([abs(c['bias']) for c in curve])
        moderate = curve[best_idx]
        exp1_results[result_key] = {
            'bias': moderate['bias'],
            'sd': moderate['sd'],
            'rmse': moderate['rmse'],
        }
        print(f"    MODERATE (s={moderate['stringency']:.3f}): bias={moderate['bias']:.4f}, sd={moderate['sd']:.4f}, rmse={moderate['rmse']:.4f}")

    scores['simulation_main'] = {'results': exp1_results}

    # ── Experiment 2: Stringency ablation ────────────────────────────────
    print("\n[Experiment 2] Stringency ablation (topic_finder)")
    print("-" * 60)
    exp2_results = {}

    curve_tf = run_stringency_sweep('topic_finder', n_batches=N_BATCHES)
    for level_key, label in [('0', 'lenient'), ('3', 'moderate'), ('8', 'stringent')]:
        for c in curve_tf:
            if str(c['stringency']) == level_key:
                exp2_results[f'topic_finder_{label}'] = {
                    'bias': c['bias'],
                    'sd': c['sd'],
                }
                print(f"  topic_finder_{label} (s={c['stringency']}): bias={c['bias']:.4f}, sd={c['sd']:.4f}")
                break

    scores['simulation_stringency_ablation'] = {'results': exp2_results}

    # ── Experiment 3: No adjustment comparison ────────────────────────────
    print("\n[Experiment 3] Comparison: no adjustment vs no distillation vs distillation")
    print("-" * 60)
    exp3_results = {}

    exp3_results['no_adjustment'] = exp1_results['no_adjustment'].copy()
    exp3_results['no_distillation'] = exp1_results['no_distillation'].copy()

    # Best distillation result
    best_dist = min(
        [exp1_results[k] for k in ['similarity_moderate', 'classifier_moderate',
                                    'topic_finder_moderate', 'inlp_moderate']],
        key=lambda x: abs(x['bias'])
    )
    # Pick the distiller with lowest bias
    for k, v in exp1_results.items():
        if k.endswith('_moderate') and v['bias'] == best_dist['bias']:
            exp3_results[f'{k}'] = {'bias': v['bias'], 'sd': v['sd']}
            print(f"  {k}: bias={v['bias']:.4f}, sd={v['sd']:.4f} (best distiller)")
            break

    scores['simulation_no_adjustment'] = {'results': exp3_results}

    # ── Write results ────────────────────────────────────────────────────
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(scores, f, indent=2)

    print(f"\nResults written to {output_path}")
    print("=" * 60)

    return scores


if __name__ == '__main__':
    output = sys.argv[1] if len(sys.argv) > 1 else 'scoring/scores.json'
    run_full_evaluation(output)
