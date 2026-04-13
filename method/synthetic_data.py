"""
Synthetic text data generation following the paper's simulation design.

Each document consists of K paragraphs. Each paragraph is assigned a single
topic drawn from {T_pos, T_neg, U_pos, U_neg, R} with known probabilities.
This satisfies the passage separability assumption: treatment content,
confounder content, and residual content are localized to separate paragraphs.

Causal structure:
- X → T, X → Y (observed confounders)
- U → T (U is a confounder), U → Y
- T_topics (T_pos, T_neg) contain T-predictive tokens → treatment leakage
- U_topics (U_pos, U_neg) contain U-predictive tokens → confounder signal
- R_topics contain neither → residual noise

Paragraph topic probabilities:
- T_pos: 0.1  (treatment positive, U=+1, T=1)
- T_neg: 0.1  (treatment negative, U=-1, T=0)
- U_pos: 0.1  (confounder positive, always T=U)
- U_neg: 0.1  (confounder negative, always T=U)
- R: 0.6     (residual, unrelated to T or U)

This creates the bias-variance trade-off:
- No distillation: all topics → T-signal leaks → post-treatment bias
- Moderate distillation: removes T-topics → keeps U-topics → lower bias
- Aggressive distillation: removes U-topics too → confounding bias
"""

import numpy as np
from typing import List
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer


# Token ranges
# 0-19:   T_pos topic vocabulary
# 20-39:  T_neg topic vocabulary
# 40-59:  U_pos topic vocabulary
# 60-79:  U_neg topic vocabulary
# 80-399: Residual vocabulary (320 tokens)

T_POS_VOCAB = list(range(0, 20))
T_NEG_VOCAB = list(range(20, 40))
U_POS_VOCAB = list(range(40, 60))
U_NEG_VOCAB = list(range(60, 80))
R_VOCAB = list(range(80, 400))

TOPIC_VOCAB = {
    'T_pos': T_POS_VOCAB,
    'T_neg': T_NEG_VOCAB,
    'U_pos': U_POS_VOCAB,
    'U_neg': U_NEG_VOCAB,
    'R': R_VOCAB,
}

# Paragraph topic probabilities (matching paper's design)
TOPIC_PROBS = {
    'T_pos': 0.1,
    'T_neg': 0.1,
    'U_pos': 0.1,
    'U_neg': 0.1,
    'R': 0.6,
}
TOPIC_NAMES = list(TOPIC_PROBS.keys())
TOPIC_WEIGHTS = list(TOPIC_PROBS.values())


def generate_documents(
    n_instances: int,
    n_paragraphs: int = 20,
    n_tokens_per_paragraph: int = 50,
    random_state: int = 42,
) -> dict:
    """
    Generate synthetic data following the paper's simulation design.

    Each document has K paragraphs. Each paragraph is assigned a single topic
    from {T_pos, T_neg, U_pos, U_neg, R} based on U and T values.

    Topic assignment logic (passage separability):
    - T = 1, U = +1: paragraphs topic = T_pos with prob 0.2, U_pos with prob 0.2, R with prob 0.6
    - T = 1, U = -1: paragraphs topic = T_pos with prob 0.2, U_neg with prob 0.2, R with prob 0.6
    - T = 0, U = +1: paragraphs topic = T_neg with prob 0.2, U_pos with prob 0.2, R with prob 0.6
    - T = 0, U = -1: paragraphs topic = T_neg with prob 0.2, U_neg with prob 0.2, R with prob 0.6

    This ensures:
    - T_topics are correlated with T (treatment leakage)
    - U_topics are correlated with U (confounder signal)
    - R_topics are independent of both
    """
    rng = np.random.RandomState(random_state)

    # Observed confounders X (3-dim isotropic Gaussian)
    X = rng.randn(n_instances, 3)

    # Unobserved confounder U (binary: +1 or -1)
    U_sign = rng.choice([1, -1], size=n_instances)

    # Treatment: depends on X and U
    linear_T = X[:, 0] * 0.5 + X[:, 1] * 0.3 + X[:, 2] * 0.2 + U_sign * 0.8
    T_prob = 1 / (1 + np.exp(-linear_T))
    T_binary = (rng.rand(n_instances) < T_prob).astype(int)

    # Outcome: depends on X, U, and T. True ATE = 1.0
    T_sign = 2 * T_binary - 1
    Y = (X[:, 0] * 0.5 + X[:, 1] * 0.3 + X[:, 2] * 0.2 +
         U_sign * 1.0 + T_sign * 1.0 +
         rng.randn(n_instances) * 1.0)

    # Generate paragraph topic assignments and documents
    documents = []
    topic_assignments = []

    for i in range(n_instances):
        t_val = T_binary[i]
        u_val = U_sign[i]
        doc_paras = []
        doc_topics = []

        for j in range(n_paragraphs):
            topic = _sample_topic(t_val, u_val, rng)
            tokens = _gen_topic_tokens(topic, n_tokens_per_paragraph, rng)
            doc_paras.append(tokens)
            doc_topics.append(topic)

        documents.append(doc_paras)
        topic_assignments.append(doc_topics)

    return {
        'X': X,
        'U': U_sign,
        'T': T_binary,
        'Y': Y,
        'documents': documents,
        'topic_assignments': topic_assignments,
        'true_ATE': 1.0,
    }


def _sample_topic(t_binary: int, u_sign: int, rng) -> str:
    """Sample a paragraph topic based on treatment and confounder values."""
    if t_binary == 1 and u_sign == 1:
        weights = [0.2, 0.0, 0.2, 0.0, 0.6]  # T_pos, T_neg, U_pos, U_neg, R
    elif t_binary == 1 and u_sign == -1:
        weights = [0.2, 0.0, 0.0, 0.2, 0.6]
    elif t_binary == 0 and u_sign == 1:
        weights = [0.0, 0.2, 0.2, 0.0, 0.6]
    else:  # t_binary == 0 and u_sign == -1
        weights = [0.0, 0.2, 0.0, 0.2, 0.6]

    return rng.choice(TOPIC_NAMES, p=weights)


def _gen_topic_tokens(topic: str, n_tokens: int, rng) -> List[int]:
    """Generate tokens for a paragraph given its topic assignment."""
    vocab = TOPIC_VOCAB[topic]
    tokens = [int(rng.choice(vocab)) for _ in range(n_tokens)]
    return tokens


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
