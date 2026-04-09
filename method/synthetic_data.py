"""
Synthetic text data generation for treatment leakage experiments.

Redesigned so U and T are INDEPENDENT confounders of each other.
This means:
- Treatment paragraphs are ALWAYS distinguishable from confounder paragraphs
- Distillation can cleanly remove T-related content without removing U content
- The bias-variance trade-off is observable

Key design:
- U ~ Bernoulli(0.5)  (independent of T)
- T ~ Bernoulli(sigmoid(X · β + U · β_U))  (U is a confounder)
- Treatment paragraphs: signal from T
- Confounder paragraphs: signal from U
- These are ALWAYS distinguishable (different vocabulary)
- Baseline is biased because U is unobserved
- Distillation removes T signal → reduces treatment leakage
"""

import numpy as np
from typing import List, Tuple, Dict
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer


VOCAB_SIZE = 500

# Vocabulary for each topic
N_TOKENS = 30  # tokens per topic-specific vocabulary

# T+ tokens: 0-29, T-: 30-59, U+: 60-89, U-: 90-119, R: 120-299
T_POS = list(range(0, 30))
T_NEG = list(range(30, 60))
U_POS = list(range(60, 90))
U_NEG = list(range(90, 120))
R_TOKENS = list(range(120, 300))
MIXED = list(range(300, 400))

TOPIC_KEYS = ['T_pos', 'T_neg', 'U_pos', 'U_neg', 'R']
# Topic probs: 20% T_pos, 20% T_neg, 20% U_pos, 20% U_neg, 20% R
TOPIC_PROBS = [0.2, 0.2, 0.2, 0.2, 0.2]


def generate_documents(
    n_instances: int,
    n_paragraphs: int = 10,
    n_tokens_per_paragraph: int = 50,
    signal_prob: float = 0.7,
    random_state: int = 42,
) -> Dict:
    """
    Generate synthetic documents with treatment leakage.

    Key property: U and T are INDEPENDENT confounders.
    - U is unobserved and is a confounder of T→Y
    - T paragraphs use T-specific vocabulary
    - U paragraphs use U-specific vocabulary
    - These are ALWAYS distinguishable

    This means distillation can cleanly remove T paragraphs
    without removing U information.
    """
    rng = np.random.RandomState(random_state)

    # Observed confounders X ~ N(0, I_3)
    X = rng.randn(n_instances, 3)

    # Unobserved confounder U: Bernoulli(0.5), INDEPENDENT of T
    U = rng.choice([1, -1], size=n_instances)

    # Treatment: depends on X and U (U is a confounder)
    # Make U a moderate-strength confounder
    linear_T = X[:, 0] * 0.5 + X[:, 1] * 0.3 + X[:, 2] * 0.2 + U * 1.0
    T_prob = 1 / (1 + np.exp(-linear_T))
    T_binary = (rng.rand(n_instances) < T_prob).astype(int)
    T_sign = 2 * T_binary - 1  # +1 or -1

    # Outcome: Y = X·β_X + U·β_U + T·τ + noise
    # True ATE = 1.0
    tau = 1.0
    beta_X = np.array([0.5, 0.3, 0.2])
    beta_U = 1.0
    noise_sd = 1.0

    Y = X @ beta_X + U * beta_U + T_sign * tau + rng.randn(n_instances) * noise_sd

    # Generate documents
    documents = []
    paragraph_topics = []

    for i in range(n_instances):
        doc_paragraphs = []
        doc_topic_assignments = []

        for j in range(n_paragraphs):
            topic_idx = rng.choice(5, p=TOPIC_PROBS)
            topic_key = TOPIC_KEYS[topic_idx]

            tokens = _generate_tokens(topic_key, T_sign[i], U[i],
                                     n_tokens_per_paragraph, signal_prob, rng)
            doc_paragraphs.append(tokens)
            doc_topic_assignments.append(topic_key)

        documents.append(doc_paragraphs)
        paragraph_topics.append(doc_topic_assignments)

    return {
        'X': X,
        'U': U,
        'T': T_binary,
        'Y': Y,
        'documents': documents,
        'paragraph_topics': paragraph_topics,
        'true_ATE': tau,
    }


def _generate_tokens(topic_key, T_sign, U_sign, n_tokens, signal_prob, rng):
    """Generate paragraph tokens given topic and signs."""
    if topic_key == 'T_pos':
        vocab = T_POS if T_sign > 0 else T_NEG
    elif topic_key == 'T_neg':
        vocab = T_NEG if T_sign > 0 else T_POS
    elif topic_key == 'U_pos':
        vocab = U_POS if U_sign > 0 else U_NEG
    elif topic_key == 'U_neg':
        vocab = U_NEG if U_sign > 0 else U_POS
    else:
        vocab = R_TOKENS

    residual = R_TOKENS + MIXED
    tokens = []
    for _ in range(n_tokens):
        if rng.rand() < signal_prob:
            tokens.append(int(rng.choice(vocab)))
        else:
            tokens.append(int(rng.choice(residual)))
    return tokens


def documents_to_text(documents):
    """Convert token-based documents to text strings."""
    text_docs = []
    for doc in documents:
        paragraphs = []
        for para_tokens in doc:
            text = ' '.join([f't{t:04d}' for t in para_tokens])
            paragraphs.append(text)
        text_docs.append(paragraphs)
    return text_docs


def documents_to_tfidf_features(documents, vectorizer=None, fit=True, max_features=256):
    """Convert documents to TF-IDF features."""
    if vectorizer is None:
        vectorizer = TfidfVectorizer(max_features=max_features, lowercase=False)
    all_texts = [' '.join(doc) for doc in documents]
    if fit:
        features = vectorizer.fit_transform(all_texts)
    else:
        features = vectorizer.transform(all_texts)
    return features, vectorizer


if __name__ == '__main__':
    data = generate_documents(10, random_state=0)
    print(f"Generated {len(data['T'])} instances, treatment rate: {data['T'].mean():.3f}")
    print(f"True ATE: {data['true_ATE']}")
