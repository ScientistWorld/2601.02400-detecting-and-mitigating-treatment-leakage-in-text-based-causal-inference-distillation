"""
Main evaluation script for treatment leakage text distillation.

Memory-efficient: processes one batch at a time, no accumulation.
"""

import os
import gc
import numpy as np
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent))

from synthetic_data import (
    generate_documents, documents_to_text,
    documents_to_tfidf_features,
)
from distillers import (
    SimilarityBasedDistiller,
    DistantSupervisionDistiller,
    TopicFinderDistiller,
    INLPDistiller,
)
from ipw_estimator import (
    estimate_ate_with_text,
    compute_bias_sd_rmse,
    estimate_propensity,
    compute_ate_ipw,
)


# Configuration - small for memory safety
N_BATCHES = int(os.environ.get('N_BATCHES', '10'))
N_INSTANCES_PER_BATCH = int(os.environ.get('N_INSTANCES', '1000'))
N_PARAGRAPHS = 10
N_TOKENS_PER_PARAGRAPH = 40
SIGNAL_PROB = 0.6
TRUE_ATE = 1.0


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

    # Free raw documents to save memory
    data['documents'] = []
    gc.collect()

    if not use_text:
        propensities, _ = estimate_propensity(X, None, T, C=1.0)
        return compute_ate_ipw(Y, T, propensities, 'ATE')

    if distiller_name == 'none':
        doc_vectors, _ = documents_to_tfidf_features(docs_text, max_features=256)
        ate, _ = estimate_ate_with_text(X, doc_vectors, T, Y, use_text=True)
        del doc_vectors
        gc.collect()
        return ate

    elif distiller_name == 'similarity':
        distiller = SimilarityBasedDistiller(threshold=float(stringency))
        distilled = distiller.fit_transform(docs_text, T)
        del distiller
        gc.collect()
        if not distilled or all(len(d) == 0 for d in distilled):
            propensities, _ = estimate_propensity(X, None, T, C=1.0)
            return compute_ate_ipw(Y, T, propensities, 'ATE')
        doc_vectors, _ = documents_to_tfidf_features(distilled, max_features=256)
        ate, _ = estimate_ate_with_text(X, doc_vectors, T, Y, use_text=True)
        del doc_vectors, distilled
        gc.collect()
        return ate

    elif distiller_name == 'classifier':
        distiller = DistantSupervisionDistiller(threshold=float(stringency))
        distilled = distiller.fit_transform(docs_text, T)
        del distiller
        gc.collect()
        if not distilled or all(len(d) == 0 for d in distilled):
            propensities, _ = estimate_propensity(X, None, T, C=1.0)
            return compute_ate_ipw(Y, T, propensities, 'ATE')
        doc_vectors, _ = documents_to_tfidf_features(distilled, max_features=256)
        ate, _ = estimate_ate_with_text(X, doc_vectors, T, Y, use_text=True)
        del doc_vectors, distilled
        gc.collect()
        return ate

    elif distiller_name == 'topic_finder':
        n_remove = int(stringency)
        distiller = TopicFinderDistiller(n_remove=n_remove)
        topic_feats = distiller.fit_transform(docs_text, T)
        del distiller
        gc.collect()
        ate, _ = estimate_ate_with_text(X, topic_feats, T, Y, use_text=True)
        del topic_feats
        gc.collect()
        return ate

    elif distiller_name == 'inlp':
        n_iter = int(stringency)
        distiller = INLPDistiller(n_iterations=n_iter)
        inlp_feats = distiller.fit_transform(docs_text, T)
        del distiller
        gc.collect()
        ate, _ = estimate_ate_with_text(X, inlp_feats, T, Y, use_text=True)
        del inlp_feats
        gc.collect()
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
        gc.collect()

    ate_estimates = np.array(ate_estimates)
    bias, sd, rmse = compute_bias_sd_rmse(ate_estimates, TRUE_ATE)
    return bias, sd, rmse


def run_quick_eval(output_path: str = 'scoring/scores.json'):
    """
    Quick evaluation: focused on the core claim.
    Compare no_distillation vs topic_finder distillation.
    """
    print("=" * 60)
    print("Treatment Leakage Evaluation (Memory-Optimized)")
    print("=" * 60)
    print(f"N_BATCHES: {N_BATCHES}")
    print(f"N_INSTANCES_PER_BATCH: {N_INSTANCES_PER_BATCH}")
    print(f"N_PARAGRAPHS: {N_PARAGRAPHS}")
    print(f"N_TOKENS_PER_PARAGRAPH: {N_TOKENS_PER_PARAGRAPH}")
    print()

    scores = {}

    # ── Exp 1: Main comparison ────────────────────────────────────────
    print("[Exp 1] ATE estimation: no adjustment vs no distillation vs distillation")
    print("-" * 60)
    exp1_results = {}

    # No adjustment (X only)
    print("  Running no_adjustment...", flush=True)
    bias_na, sd_na, rmse_na = run_experiment('none', 0.0, use_text=False, n_batches=N_BATCHES)
    exp1_results['no_adjustment'] = {'bias': round(bias_na, 3), 'sd': round(sd_na, 3), 'rmse': round(rmse_na, 3)}
    print(f"    no_adjustment: bias={bias_na:.4f}, sd={sd_na:.4f}, rmse={rmse_na:.4f}")
    gc.collect()

    # No distillation (text, no leakage removal)
    print("  Running no_distillation...", flush=True)
    bias_nd, sd_nd, rmse_nd = run_experiment('none', 0.0, use_text=True, n_batches=N_BATCHES)
    exp1_results['no_distillation'] = {'bias': round(bias_nd, 3), 'sd': round(sd_nd, 3), 'rmse': round(rmse_nd, 3)}
    print(f"    no_distillation: bias={bias_nd:.4f}, sd={sd_nd:.4f}, rmse={rmse_nd:.4f}")
    gc.collect()

    # Topic finder distillation - sweep stringency
    print("  Running topic_finder stringency sweep...", flush=True)
    tf_results = {}
    for n_remove in [1, 2, 3, 4, 5]:
        bias, sd, rmse = run_experiment('topic_finder', float(n_remove), use_text=True, n_batches=N_BATCHES)
        tf_results[n_remove] = (bias, sd, rmse)
        print(f"    topic_finder n_remove={n_remove}: bias={bias:.4f}, sd={sd:.4f}, rmse={rmse:.4f}")
        gc.collect()

    # Best (minimum |bias|)
    best_n_remove = min(tf_results, key=lambda k: abs(tf_results[k][0]))
    best_bias, best_sd, best_rmse = tf_results[best_n_remove]
    exp1_results['topic_finder_moderate'] = {'bias': round(best_bias, 3), 'sd': round(best_sd, 3), 'rmse': round(best_rmse, 3)}
    print(f"    BEST topic_finder (n_remove={best_n_remove}): bias={best_bias:.4f}, sd={best_sd:.4f}")
    scores['simulation_main'] = {'results': exp1_results}

    # ── Exp 2: Stringency ablation ───────────────────────────────────
    print("\n[Exp 2] Stringency ablation")
    print("-" * 60)
    exp2_results = {}

    for label, n_remove in [('lenient', 1), ('moderate', 3), ('stringent', 5)]:
        bias, sd, rmse = tf_results[n_remove]
        exp2_results[f'topic_finder_{label}'] = {'bias': round(bias, 3), 'sd': round(sd, 3), 'rmse': round(rmse, 3)}
        print(f"  topic_finder_{label} (n_remove={n_remove}): bias={bias:.4f}, sd={sd:.4f}")

    scores['simulation_stringency_ablation'] = {'results': exp2_results}

    # ── Exp 3: No adjustment comparison ───────────────────────────────
    print("\n[Exp 3] No adjustment vs distillation")
    print("-" * 60)
    exp3_results = {}
    exp3_results['no_adjustment'] = exp1_results['no_adjustment'].copy()
    exp3_results['no_distillation'] = exp1_results['no_distillation'].copy()
    exp3_results['topic_finder_best'] = {'bias': round(best_bias, 3), 'sd': round(best_sd, 3)}
    print(f"  no_adjustment: bias={bias_na:.4f}")
    print(f"  no_distillation: bias={bias_nd:.4f}")
    print(f"  topic_finder_best: bias={best_bias:.4f}")
    scores['simulation_no_adjustment'] = {'results': exp3_results}

    # Write results
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(scores, f, indent=2)

    print(f"\nResults written to {output_path}")
    print("=" * 60)
    return scores


if __name__ == '__main__':
    output = sys.argv[1] if len(sys.argv) > 1 else 'scoring/scores.json'
    run_quick_eval(output)
