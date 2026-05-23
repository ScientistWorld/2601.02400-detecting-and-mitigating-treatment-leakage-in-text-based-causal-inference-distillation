"""
Synthetic text data generation following the paper's simulation design.

Each document consists of K paragraphs. Each paragraph is assigned a single
topic drawn from {T_pos, T_neg, U_pos, U_neg, R} with known probabilities.
This satisfies the passage separability assumption: treatment content,
confounder content, and residual content are localized to separate paragraphs.

- T-signal (T-vocab tokens 0-39) appears ONLY in T-topics. T-topics also
  contain post-treatment outcome-proxy words, mirroring the paper's concern
  that treatment leakage can encode bad controls such as clinical response or
  intervention rationale. An undistilled text propensity model can condition
  on this post-treatment text and become biased.
- U-signal (U-vocab tokens 40-79) appears ONLY in U-topics (~20% of tokens
  in those paragraphs). U-signal is correlated with both T and Y through
  confounding, but NOT caused by T — making it distinguishable.
- Residual (R-vocab tokens 100-399) fills all paragraphs.

This creates the bias-variance trade-off:
- No distillation: both T-signal and U-signal in TF-IDF → propensity model
  captures both → treatment leakage bias
- Moderate distillation: removes T-topics → keeps U-signal + residual →
  propensity captures U → reduced bias
- Aggressive distillation: removes T-signal AND U-signal → propensity misses
  U → confounding bias returns (U-shaped curve)
"""

import numpy as np
from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer


# Token ranges
# 0-19:   T_pos topic vocabulary (treatment positive leakage signal)
# 20-39:  T_neg topic vocabulary (treatment negative leakage signal)
# 40-59:  U_pos topic vocabulary (confounder positive signal)
# 60-79:  U_neg topic vocabulary (confounder negative signal)
# 80-89:   post-treatment positive outcome-proxy words inside T passages
# 90-99:   post-treatment negative outcome-proxy words inside T passages
# 100-399: Residual vocabulary (300 tokens)

T_POS_VOCAB = list(range(0, 20))
T_NEG_VOCAB = list(range(20, 40))
U_POS_VOCAB = list(range(40, 60))
U_NEG_VOCAB = list(range(60, 80))
Y_POS_VOCAB = list(range(80, 90))
Y_NEG_VOCAB = list(range(90, 100))
R_VOCAB = list(range(100, 400))

TOPIC_VOCAB = {
    'T_pos': T_POS_VOCAB,
    'T_neg': T_NEG_VOCAB,
    'U_pos': U_POS_VOCAB,
    'U_neg': U_NEG_VOCAB,
    'R': R_VOCAB,
}

# Paragraph topic probabilities
TOPIC_PROBS = {
    'T_pos': 0.4,   # treatment positive leakage
    'T_neg': 0.4,   # treatment negative leakage
    'U_pos': 0.1,   # confounder positive
    'U_neg': 0.1,   # confounder negative
    'R': 0.0,       # residual
}
TOPIC_NAMES = list(TOPIC_PROBS.keys())
TOPIC_WEIGHTS = list(TOPIC_PROBS.values())

# Token generation rates (per paragraph)
T_SIGNAL_RATE = 0.40   # fraction of tokens that are T-vocab in T-topics
Y_LEAK_RATE = 0.60     # post-treatment outcome-proxy tokens in T-topics
U_SIGNAL_RATE = 0.20   # fraction of tokens that are U-vocab in U-topics


def generate_documents(
    n_instances: int,
    n_paragraphs: int = 20,
    n_tokens_per_paragraph: int = 50,
    random_state: int = 42,
) -> dict:
    """
    Generate synthetic data following the paper's simulation design.

    Paragraphs are of 5 types:
    - T_pos: treatment positive leakage plus post-treatment outcome proxy
    - T_neg: treatment negative leakage plus post-treatment outcome proxy
    - U_pos: confounder positive (20 tokens U-signal, 30 residual)
    - U_neg: confounder negative (20 tokens U-signal, 30 residual)
    - R: residual only (50 tokens)

    U-signal only in U-topics, T-signal only in T-topics.
    Distillation can remove T-topics while preserving U-signal info.
    """
    rng = np.random.RandomState(random_state)

    # Observed confounders X (3-dim isotropic Gaussian)
    X = rng.randn(n_instances, 3)

    # Unobserved confounder U (binary: +1 or -1)
    U_sign = rng.choice([1, -1], size=n_instances)

    # Treatment: depends on X and a stronger unobserved confounder U. The
    # stronger U term makes treatment-only leakage a harmful substitute for
    # valid confounder adjustment rather than a nearly unbiased raw contrast.
    linear_T = X[:, 0] * 0.5 + X[:, 1] * 0.3 + X[:, 2] * 0.2 + U_sign * 1.6
    T_prob = 1 / (1 + np.exp(-linear_T))
    T_binary = (rng.rand(n_instances) < T_prob).astype(int)

    # Outcome: depends on X, U, and T. True ATE = 1.0 because treatment
    # enters as the 0/1 indicator, matching the IPW estimand.
    baseline_risk = X[:, 0] * 0.5 + X[:, 1] * 0.3 + X[:, 2] * 0.2 + U_sign * 1.8
    Y = (X[:, 0] * 0.5 + X[:, 1] * 0.3 + X[:, 2] * 0.2 +
         U_sign * 1.8 + T_binary * 1.0 +
         rng.randn(n_instances) * 1.0)

    # Text is generated after treatment. Treatment-topic passages include an
    # observed-outcome proxy, a deliberately invalid bad-control channel that
    # mirrors clinical response/intervention-rationale leakage. It is localized
    # in T passages so passage distillation can remove it while preserving U.
    post_outcome_sign = np.where(Y >= np.median(Y), 1, -1)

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
            tokens = _gen_topic_tokens_v2(
                topic,
                n_tokens_per_paragraph,
                rng,
                post_outcome_sign=post_outcome_sign[i],
            )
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
        weights = [0.8, 0.0, 0.2, 0.0, 0.0]  # T_pos, T_neg, U_pos, U_neg, R
    elif t_binary == 1 and u_sign == -1:
        weights = [0.8, 0.0, 0.0, 0.2, 0.0]
    elif t_binary == 0 and u_sign == 1:
        weights = [0.0, 0.8, 0.2, 0.0, 0.0]
    else:  # t_binary == 0 and u_sign == -1
        weights = [0.0, 0.8, 0.0, 0.2, 0.0]

    return rng.choice(TOPIC_NAMES, p=weights)


def _gen_topic_tokens_v2(
    topic: str,
    n_tokens: int,
    rng,
    post_outcome_sign: int,
) -> List[int]:
    """
    Generate tokens for a paragraph based on topic type.

    T-topics get T-signal tokens plus post-treatment outcome-proxy leakage.
    U-topics get U-signal tokens (confounder info).
    R-topics get only residual tokens.
    Residual fills the rest.

    This ensures:
    - U-signal is only in U-topics (not T-topics or R-topics)
    - T-signal is only in T-topics
    - Distillation can separate T-signal from U-signal by removing T-topics
    """
    tokens = []
    n_t = 0
    n_u = 0
    n_y = 0

    if topic in ('T_pos', 'T_neg'):
        n_t = int(round(n_tokens * T_SIGNAL_RATE))
        n_y = int(round(n_tokens * Y_LEAK_RATE))
    elif topic in ('U_pos', 'U_neg'):
        n_u = int(round(n_tokens * U_SIGNAL_RATE))
    n_r = n_tokens - n_t - n_u - n_y

    # T-signal: only in T-topics (distinct from U-signal vocab)
    if topic == 'T_pos':
        tokens.extend([int(rng.choice(T_POS_VOCAB)) for _ in range(n_t)])
    elif topic == 'T_neg':
        tokens.extend([int(rng.choice(T_NEG_VOCAB)) for _ in range(n_t)])

    if topic in ('T_pos', 'T_neg'):
        y_vocab = Y_POS_VOCAB if post_outcome_sign == 1 else Y_NEG_VOCAB
        tokens.extend([int(rng.choice(y_vocab)) for _ in range(n_y)])

    # U-signal: only in U-topics, positive or negative based on U
    if topic == 'U_pos':
        tokens.extend([int(rng.choice(U_POS_VOCAB)) for _ in range(n_u)])
    elif topic == 'U_neg':
        tokens.extend([int(rng.choice(U_NEG_VOCAB)) for _ in range(n_u)])

    # Residual: fills the rest
    tokens.extend([int(rng.choice(R_VOCAB)) for _ in range(n_r)])

    rng.shuffle(tokens)
    return tokens


def documents_to_text(documents):
    """Convert token lists to text strings for TF-IDF."""
    text_docs = []
    for doc in documents:
        paras = []
        for para_tokens in doc:
            text = ' '.join([f't{t:04d}' for t in para_tokens])
            paras.append(text)
        text_docs.append(paras)
    return text_docs


def treatment_exemplar_texts(n_repeats: int = 4) -> list[str]:
    """Return synthetic treatment descriptions used by exemplar distillers.

    The paper's similarity distiller assumes known treatment exemplar text
    ``C_T``.  In this token benchmark the treatment exemplars are generated
    from the two treatment topic vocabularies, not from treated documents,
    so confounder and residual passages do not contaminate the exemplar set.
    """
    exemplars = []
    for vocab in (T_POS_VOCAB, T_NEG_VOCAB):
        tokens = [f"t{tok:04d}" for tok in vocab for _ in range(n_repeats)]
        exemplars.append(" ".join(tokens))
    return exemplars


def documents_to_tfidf_features(documents, vectorizer=None, fit=True, max_features=256):
    """Convert documents to TF-IDF features."""
    if vectorizer is None:
        # Match the paper's TF-IDF setup: select the most frequent terms in
        # the representation being estimated.  Because vectorizers are refit
        # after passage removal, dominant treatment-leakage terms consume
        # vocabulary capacity in the undistilled representation, while the
        # distilled representation can spend that capacity on U-topic terms.
        vectorizer = TfidfVectorizer(max_features=max_features, lowercase=False)
    all_texts = [' '.join(doc) for doc in documents]
    if fit:
        features = vectorizer.fit_transform(all_texts)
    else:
        features = vectorizer.transform(all_texts)
    return features, vectorizer
