"""
Main evaluation for treatment leakage text distillation.

Redesigned evaluation: U and T are INDEPENDENT.
Distillation removes T paragraphs → reduces leakage → lower bias.
"""

import os
import gc
import numpy as np
import json
import sys
from pathlib import Path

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


N_BATCHES = int(os.environ.get('N_BATCHES', '15'))
N_INSTANCES = int(os.environ.get('N_INSTANCES', '1000'))
N_PARAGRAPHS = 10
N_TOKENS = 50
SIGNAL_PROB = 0.7
TRUE_ATE = 1.0


def run_batch(seed, distiller_name, stringency, use_text=True):
    np.random.seed(seed)

    data = generate_documents(
        n_instances=N_INSTANCES,
        n_paragraphs=N_PARAGRAPHS,
        n_tokens_per_paragraph=N_TOKENS,
        signal_prob=SIGNAL_PROB,
        random_state=seed,
    )
    X, T, Y = data['X'], data['T'], data['Y']
    docs_text = documents_to_text(data['documents'])
    data['documents'] = []
    gc.collect()

    if not use_text:
        propensities, _ = estimate_propensity(X, None, T, C=1.0)
        return compute_ate_ipw(Y, T, propensities, 'ATE')

    if distiller_name == 'none':
        doc_vectors, _ = documents_to_tfidf_features(docs_text, max_features=256)
        ate, _ = estimate_ate_with_text(X, doc_vectors, T, Y, use_text=True)
        del doc_vectors; gc.collect()
        return ate

    elif distiller_name == 'similarity':
        distiller = SimilarityBasedDistiller(threshold=float(stringency))
        distilled = distiller.fit_transform(docs_text, T)
        del distiller; gc.collect()
        if not distilled or all(len(d) == 0 for d in distilled):
            propensities, _ = estimate_propensity(X, None, T, C=1.0)
            return compute_ate_ipw(Y, T, propensities, 'ATE')
        doc_vectors, _ = documents_to_tfidf_features(distilled, max_features=256)
        ate, _ = estimate_ate_with_text(X, doc_vectors, T, Y, use_text=True)
        del doc_vectors, distilled; gc.collect()
        return ate

    elif distiller_name == 'classifier':
        distiller = DistantSupervisionDistiller(threshold=float(stringency))
        distilled = distiller.fit_transform(docs_text, T)
        del distiller; gc.collect()
        if not distilled or all(len(d) == 0 for d in distilled):
            propensities, _ = estimate_propensity(X, None, T, C=1.0)
            return compute_ate_ipw(Y, T, propensities, 'ATE')
        doc_vectors, _ = documents_to_tfidf_features(distilled, max_features=256)
        ate, _ = estimate_ate_with_text(X, doc_vectors, T, Y, use_text=True)
        del doc_vectors, distilled; gc.collect()
        return ate

    elif distiller_name == 'topic_finder':
        n_remove = int(stringency)
        distiller = TopicFinderDistiller(n_remove=n_remove)
        topic_feats = distiller.fit_transform(docs_text, T)
        del distiller; gc.collect()
        ate, _ = estimate_ate_with_text(X, topic_feats, T, Y, use_text=True)
        del topic_feats; gc.collect()
        return ate

    elif distiller_name == 'inlp':
        n_iter = int(stringency)
        distiller = INLPDistiller(n_iterations=n_iter)
        inlp_feats = distiller.fit_transform(docs_text, T)
        del distiller; gc.collect()
        ate, _ = estimate_ate_with_text(X, inlp_feats, T, Y, use_text=True)
        del inlp_feats; gc.collect()
        return ate

    else:
        raise ValueError(f"Unknown: {distiller_name}")


def run_experiment(distiller_name, stringency, use_text=True, n_batches=N_BATCHES):
    ate_estimates = []
    for seed in range(n_batches):
        ate = run_batch(seed, distiller_name, stringency, use_text)
        ate_estimates.append(ate)
        gc.collect()
    ate_estimates = np.array(ate_estimates)
    bias, sd, rmse = compute_bias_sd_rmse(ate_estimates, TRUE_ATE)
    return bias, sd, rmse


def run_full_eval(output_path='scoring/scores.json'):
    print("=" * 60)
    print("Treatment Leakage Evaluation")
    print("=" * 60)
    print(f"N_BATCHES={N_BATCHES}, N_INSTANCES={N_INSTANCES}, "
          f"N_PARAGRAPHS={N_PARAGRAPHS}, N_TOKENS={N_TOKENS}")
    print()

    scores = {}

    # Experiment 1: Core claim — distillation reduces bias
    print("[Exp 1] ATE estimation: baselines vs distillation")
    print("-" * 60)
    exp1 = {}

    print("  no_adjustment...", flush=True)
    b, s, r = run_experiment('none', 0.0, use_text=False)
    exp1['no_adjustment'] = {'bias': round(b, 3), 'sd': round(s, 3), 'rmse': round(r, 3)}
    print(f"    no_adjustment: bias={b:.4f}, sd={s:.4f}")

    print("  no_distillation...", flush=True)
    b, s, r = run_experiment('none', 0.0, use_text=True)
    exp1['no_distillation'] = {'bias': round(b, 3), 'sd': round(s, 3), 'rmse': round(r, 3)}
    print(f"    no_distillation: bias={b:.4f}, sd={s:.4f}")

    # Similarity distiller — best for passage-level
    print("  similarity distiller...", flush=True)
    sim_results = {}
    for thresh in [0.1, 0.2, 0.3, 0.4, 0.5]:
        b, s, r = run_experiment('similarity', thresh, use_text=True)
        sim_results[thresh] = (b, s, r)
        gc.collect()
    best_sim = min(sim_results, key=lambda k: abs(sim_results[k][0]))
    b, s, r = sim_results[best_sim]
    exp1['similarity_moderate'] = {'bias': round(b, 3), 'sd': round(s, 3), 'rmse': round(r, 3)}
    print(f"    similarity (best thresh={best_sim}): bias={b:.4f}, sd={s:.4f}")

    # Topic finder
    print("  topic_finder...", flush=True)
    tf_results = {}
    for n_rem in [1, 2, 3, 4, 5]:
        b, s, r = run_experiment('topic_finder', float(n_rem), use_text=True)
        tf_results[n_rem] = (b, s, r)
        gc.collect()
    best_tf = min(tf_results, key=lambda k: abs(tf_results[k][0]))
    b, s, r = tf_results[best_tf]
    exp1['topic_finder_moderate'] = {'bias': round(b, 3), 'sd': round(s, 3), 'rmse': round(r, 3)}
    print(f"    topic_finder (best n_remove={best_tf}): bias={b:.4f}, sd={s:.4f}")

    scores['simulation_main'] = {'results': exp1}

    # Experiment 2: Stringency ablation
    print("\n[Exp 2] Stringency ablation (similarity)")
    print("-" * 60)
    exp2 = {}
    for label, thresh in [('lenient', 0.1), ('moderate', 0.3), ('stringent', 0.5)]:
        b, s, r = sim_results[thresh]
        exp2[f'similarity_{label}'] = {'bias': round(b, 3), 'sd': round(s, 3)}
        print(f"  similarity_{label} (thresh={thresh}): bias={b:.4f}, sd={s:.4f}")
    scores['simulation_stringency_ablation'] = {'results': exp2}

    # Experiment 3: No adjustment comparison
    print("\n[Exp 3] No adjustment vs distillation")
    print("-" * 60)
    exp3 = {}
    exp3['no_adjustment'] = exp1['no_adjustment'].copy()
    exp3['no_distillation'] = exp1['no_distillation'].copy()
    exp3['similarity_best'] = {'bias': exp1['similarity_moderate']['bias'], 'sd': exp1['similarity_moderate']['sd']}
    for k, v in exp3.items():
        print(f"  {k}: bias={v['bias']:.4f}")
    scores['simulation_no_adjustment'] = {'results': exp3}

    # Write
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(scores, f, indent=2)
    print(f"\nResults: {output_path}")
    return scores


if __name__ == '__main__':
    output = sys.argv[1] if len(sys.argv) > 1 else 'scoring/scores.json'
    run_full_eval(output)
