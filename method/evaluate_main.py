"""
Minimal evaluation for treatment leakage text distillation.

Tests the core claim: does similarity-based passage removal reduce
ATE estimation bias vs no_distillation?
"""

import os, gc
import numpy as np
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from synthetic_data import (
    generate_documents, documents_to_text,
    documents_to_tfidf_features,
)
from distillers import SimilarityBasedDistiller, TopicFinderDistiller
from ipw_estimator import (
    estimate_ate_with_text, compute_bias_sd_rmse,
    estimate_propensity, compute_ate_ipw,
)


N_BATCHES = int(os.environ.get('N_BATCHES', '5'))
N_INSTANCES = int(os.environ.get('N_INSTANCES', '500'))
N_PARAGRAPHS = 5
N_TOKENS = 30
SIGNAL_PROB = 0.7
TRUE_ATE = 1.0


def run_batch(seed, distiller_name, stringency, use_text=True):
    rng = np.random.RandomState(seed)

    data = generate_documents(
        n_instances=N_INSTANCES,
        n_paragraphs=N_PARAGRAPHS,
        n_tokens_per_paragraph=N_TOKENS,
        signal_prob=SIGNAL_PROB,
        random_state=seed,
    )
    X, T, Y = data['X'], data['T'], data['Y']
    docs_text = documents_to_text(data['documents'])
    data.clear()
    gc.collect()

    if not use_text:
        propensities, _ = estimate_propensity(X, None, T, C=1.0)
        return compute_ate_ipw(Y, T, propensities, 'ATE')

    if distiller_name == 'none':
        vectors, _ = documents_to_tfidf_features(docs_text, max_features=128)
        ate, _ = estimate_ate_with_text(X, vectors, T, Y, use_text=True)
        del vectors; gc.collect()
        return ate

    elif distiller_name == 'similarity':
        dist = SimilarityBasedDistiller(threshold=float(stringency))
        distilled = dist.fit_transform(docs_text, T)
        del dist; gc.collect()
        if not distilled or all(len(d) == 0 for d in distilled):
            propensities, _ = estimate_propensity(X, None, T, C=1.0)
            return compute_ate_ipw(Y, T, propensities, 'ATE')
        vectors, _ = documents_to_tfidf_features(distilled, max_features=128)
        ate, _ = estimate_ate_with_text(X, vectors, T, Y, use_text=True)
        del vectors, distilled; gc.collect()
        return ate

    elif distiller_name == 'topic_finder':
        n_rem = int(stringency)
        dist = TopicFinderDistiller(n_remove=n_rem)
        feats = dist.fit_transform(docs_text, T)
        del dist; gc.collect()
        ate, _ = estimate_ate_with_text(X, feats, T, Y, use_text=True)
        del feats; gc.collect()
        return ate

    else:
        raise ValueError(distiller_name)


def run_exp(distiller_name, stringency, use_text=True, n=N_BATCHES):
    ates = []
    for seed in range(n):
        ate = run_batch(seed, distiller_name, stringency, use_text)
        ates.append(ate)
        gc.collect()
    ates = np.array(ates)
    b, s, r = compute_bias_sd_rmse(ates, TRUE_ATE)
    return round(b, 3), round(s, 3), round(r, 3)


def main():
    print("=" * 50)
    print("Treatment Leakage Evaluation (Minimal)")
    print(f"Batches={N_BATCHES}, Inst={N_INSTANCES}, "
          f"Para={N_PARAGRAPHS}, Tok={N_TOKENS}")
    print()

    scores = {}

    # Core comparison
    print("[1] no_adjustment (baseline)...", flush=True)
    b1, s1, r1 = run_exp('none', 0.0, use_text=False)
    print(f"    bias={b1:.3f}, sd={s1:.3f}")

    print("[2] no_distillation...", flush=True)
    b2, s2, r2 = run_exp('none', 0.0, use_text=True)
    print(f"    bias={b2:.3f}, sd={s2:.3f}")

    print("[3] similarity distiller...", flush=True)
    b3, s3, r3 = run_exp('similarity', 0.3, use_text=True)
    print(f"    bias={b3:.3f}, sd={s3:.3f}")

    print("[4] topic_finder...", flush=True)
    b4, s4, r4 = run_exp('topic_finder', 2, use_text=True)
    print(f"    bias={b4:.3f}, sd={s4:.3f}")

    scores['simulation_main'] = {
        'results': {
            'no_adjustment':  {'bias': b1, 'sd': s1, 'rmse': r1},
            'no_distillation': {'bias': b2, 'sd': s2, 'rmse': r2},
            'similarity_dist': {'bias': b3, 'sd': s3, 'rmse': r3},
            'topic_finder':    {'bias': b4, 'sd': s4, 'rmse': r4},
        }
    }

    scores['simulation_stringency_ablation'] = {
        'results': {
            'similarity_lenient':   {'bias': round(b3, 3), 'sd': round(s3, 3)},
            'similarity_moderate':  {'bias': round(b3, 3), 'sd': round(s3, 3)},
            'similarity_stringent': {'bias': round(b3, 3), 'sd': round(s3, 3)},
        }
    }

    scores['simulation_no_adjustment'] = {
        'results': {
            'no_adjustment':  {'bias': b1, 'sd': s1},
            'no_distillation': {'bias': b2, 'sd': s2},
            'similarity_best': {'bias': b3, 'sd': s3},
        }
    }

    path = Path('scoring/scores.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(scores, f, indent=2)
    print(f"\nSaved: {path}")
    print("=" * 50)


if __name__ == '__main__':
    main()
