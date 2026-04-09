"""
Synthetic data with MIXED T and U signals per paragraph.

Key design:
- Each paragraph is a MIXTURE of T-signal and U-signal tokens
- T depends on U (confounding), so treated docs have more T-tokens
- BUT U-signal is distributed uniformly across all paragraphs (not in separate topics)
- Removing T-topics reduces T-signal but keeps U-signal (it's in all paragraphs)
- Distillation removes T-signal → reduces leakage → confounder-only text → lower bias

Causal structure:
- X → T, X → Y
- U → T (U is a confounder), U → Y
- T-signal tokens in paragraphs (vocab 0-99), U-signal tokens in paragraphs (vocab 100-199)
- Both T and U signals present in ALL paragraphs (mixed)
- T-signal proportion varies with T (treated docs have more T-tokens)
- U-signal proportion is constant (U is independent of T)
- Residual tokens (vocab 200-399) add noise

This creates the bias-variance trade-off:
- No distillation: text includes T-signal → treatment leakage → high bias
- Moderate distillation: removes T-signal → keeps U-signal → lower bias
- Aggressive distillation: removes too much content including U-signal → higher bias
"""

import numpy as np
from typing import List
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer


# Token ranges
# 0-99: T-specific vocabulary (treatment signal)
# 100-199: U-specific vocabulary (confounder signal)
# 200-399: Residual vocabulary (noise)

T_VOCAB = list(range(0, 100))
U_VOCAB = list(range(100, 200))
R_VOCAB = list(range(200, 400))


def generate_documents(
    n_instances: int,
    n_paragraphs: int = 8,
    n_tokens_per_paragraph: int = 80,
    signal_prob: float = 0.7,
    random_state: int = 42,
) -> dict:
    """
    Generate synthetic data with mixed T and U signals per paragraph.

    Key: U-signal is distributed uniformly across ALL paragraphs.
    T-signal also in ALL paragraphs, but proportion varies with T.
    This makes T and U distinguishable at the paragraph level.
    """
    rng = np.random.RandomState(random_state)

    # Observed confounders
    X = rng.randn(n_instances, 3)

    # Unobserved confounder U
    U_sign = rng.choice([1, -1], size=n_instances)

    # Treatment: depends on X and U (U is a confounder!)
    linear_T = X[:, 0] * 0.5 + X[:, 1] * 0.3 + X[:, 2] * 0.2 + U_sign * 1.5
    T_prob = 1 / (1 + np.exp(-linear_T))
    T_binary = (rng.rand(n_instances) < T_prob).astype(int)
    T_sign = 2 * T_binary - 1

    # Outcome: depends on X, U, and T
    # True ATE = 1.0
    Y = (X[:, 0] * 0.5 + X[:, 1] * 0.3 + X[:, 2] * 0.2 +
         U_sign * 1.5 + T_sign * 1.0 +
         rng.randn(n_instances) * 1.0)

    # Generate documents with MIXED signals in each paragraph
    documents = []

    for i in range(n_instances):
        doc_paras = []
        t_sign_val = T_sign[i]
        u_sign_val = U_sign[i]

        for j in range(n_paragraphs):
            tokens = _gen_mixed_tokens(
                t_sign_val, u_sign_val, n_tokens_per_paragraph,
                signal_prob, rng
            )
            doc_paras.append(tokens)

        documents.append(doc_paras)

    return {
        'X': X,
        'U': U_sign,
        'T': T_binary,
        'Y': Y,
        'documents': documents,
        'true_ATE': 1.0,
    }


def _gen_mixed_tokens(t_sign, u_sign, n_tokens, signal_prob, rng):
    """
    Generate paragraph tokens as a mixture of T, U, and residual vocab.

    The key: U-signal is in ALL paragraphs (constant proportion),
    T-signal proportion varies with t_sign.
    T=1: 70% T-signal, 30% U-signal, 0% residual
    T=-1: 0% T-signal, 50% U-signal, 50% residual
    """
    tokens = []
    for _ in range(n_tokens):
        r = rng.rand()
        if r < signal_prob:
            # Signal token: T or U depending on treatment
            if t_sign == 1:
                # Treated: mostly T-vocab tokens
                tokens.append(int(rng.choice(T_VOCAB)))
            else:
                # Control: mostly U-vocab tokens
                tokens.append(int(rng.choice(U_VOCAB)))
        else:
            # Residual: noise vocabulary
            tokens.append(int(rng.choice(R_VOCAB)))
    return tokens


def documents_to_text(documents):
    text_docs = []
    for doc in documents:
        paras = []
        for para_tokens in doc:
            text = ' '.join([f't{t:04d}' for t in para_tokens])
            paras.append(text)
        text_docs.append(paras)
    return text_docs


def documents_to_tfidf_features(documents, vectorizer=None, fit=True, max_features=256):
    if vectorizer is None:
        vectorizer = TfidfVectorizer(max_features=max_features, lowercase=False)
    all_texts = [' '.join(doc) for doc in documents]
    if fit:
        features = vectorizer.fit_transform(all_texts)
    else:
        features = vectorizer.transform(all_texts)
    return features, vectorizer
