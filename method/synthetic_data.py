"""
Synthetic text data generation for treatment leakage experiments.

Generates data following the paper's simulation design:
- Each document has K=20 paragraphs
- 5 paragraph topics: T+, T-, U+, U-, R
- Topic probabilities: P(T) = 0.2, P(U) = 0.2, P(R) = 0.6
- Paragraphs are represented as bags of tokens from topic-specific vocabularies
"""

import numpy as np
from typing import List, Tuple, Dict
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer


# Token vocabulary for each topic
# T+ tokens: 0-49, T- tokens: 50-99, U+ tokens: 100-149, U- tokens: 150-199
# R tokens: 200-299 (shared)
# Mixed tokens: 300-399 (overlap)
VOCAB_SIZE = 400

# Number of topic-specific tokens per topic
TOPIC_VOCAB_SIZE = 50

# Token assignments
T_POS_TOKENS = list(range(0, 50))
T_NEG_TOKENS = list(range(50, 100))
U_POS_TOKENS = list(range(100, 150))
U_NEG_TOKENS = list(range(150, 200))
R_TOKENS = list(range(200, 300))
MIXED_TOKENS = list(range(300, 400))

# Topic keys
TOPIC_KEYS = ['T_pos', 'T_neg', 'U_pos', 'U_neg', 'R']

# Topic probabilities: [T_pos, T_neg, U_pos, U_neg, R]
TOPIC_PROBS = np.array([0.1, 0.1, 0.1, 0.1, 0.6])


def generate_documents(
    n_instances: int,
    n_paragraphs: int = 20,
    n_tokens_per_paragraph: int = 100,
    signal_prob: float = 0.6,
    random_state: int = 42,
) -> Dict:
    """
    Generate synthetic documents with treatment leakage.

    Each document consists of paragraphs from different topics.
    The paragraph topics are selected based on:
    - P(T topics) = 0.2 (treatment-related)
    - P(U topics) = 0.2 (confounder-related)
    - P(R topic) = 0.6 (residual)

    Token generation per paragraph:
    - With probability signal_prob: sample from topic-specific vocabulary
    - Otherwise: sample from residual + mixed vocabulary

    Args:
        n_instances: Number of documents to generate
        n_paragraphs: Paragraphs per document
        n_tokens_per_paragraph: Tokens per paragraph
        signal_prob: Probability of sampling from topic vocab (higher = stronger signal)
        random_state: Random seed

    Returns:
        Dict with X, U, T, Y, documents, paragraph_topics, true_ATE
    """
    rng = np.random.RandomState(random_state)

    # Generate observed confounders X ~ N(0, I_3)
    X = rng.randn(n_instances, 3)

    # Generate unobserved confounder U: even coin toss -> +1 or -1
    U_sign = rng.choice([1, -1], size=n_instances)

    # Treatment assignment: linear in X and U
    # X effect and U effect are comparable for realistic confounding
    linear_T = X[:, 0] * 0.5 + X[:, 1] * 0.3 + X[:, 2] * 0.2 + U_sign * 1.0
    T_prob = 1 / (1 + np.exp(-linear_T))  # logistic
    T_binary = (rng.rand(n_instances) < T_prob).astype(int)
    T_sign = 2 * T_binary - 1  # +1 or -1 for outcome

    # True ATE = 1.0
    tau = 1.0
    beta_X = np.array([0.5, 0.3, 0.2])
    beta_U = 1.0
    noise_sd = 1.0

    Y = X @ beta_X + U_sign * beta_U + T_sign * tau + rng.randn(n_instances) * noise_sd

    # Generate documents
    documents = []
    paragraph_topics = []

    for i in range(n_instances):
        doc_paragraphs = []
        doc_topic_assignments = []

        for j in range(n_paragraphs):
            # Sample topic
            topic_idx = rng.choice(5, p=TOPIC_PROBS)
            topic_key = TOPIC_KEYS[topic_idx]

            # Generate paragraph tokens
            tokens = _generate_paragraph_tokens(
                topic_key, T_sign[i], U_sign[i],
                n_tokens_per_paragraph, signal_prob, rng
            )
            doc_paragraphs.append(tokens)
            doc_topic_assignments.append(topic_key)

        documents.append(doc_paragraphs)
        paragraph_topics.append(doc_topic_assignments)

    return {
        'X': X,
        'U': U_sign,
        'T': T_binary,
        'Y': Y,
        'documents': documents,
        'paragraph_topics': paragraph_topics,
        'true_ATE': tau,
    }


def _generate_paragraph_tokens(
    topic_key: str,
    T_sign: int,
    U_sign: int,
    n_tokens: int,
    signal_prob: float,
    rng: np.random.RandomState,
) -> List[int]:
    """Generate tokens for a paragraph given its topic assignment."""
    tokens = []

    # Select topic vocabulary based on topic and signs
    if topic_key == 'T_pos':
        topic_vocab = T_POS_TOKENS if T_sign > 0 else T_NEG_TOKENS
    elif topic_key == 'T_neg':
        topic_vocab = T_NEG_TOKENS if T_sign > 0 else T_POS_TOKENS
    elif topic_key == 'U_pos':
        topic_vocab = U_POS_TOKENS if U_sign > 0 else U_NEG_TOKENS
    elif topic_key == 'U_neg':
        topic_vocab = U_NEG_TOKENS if U_sign > 0 else U_POS_TOKENS
    else:  # R
        topic_vocab = R_TOKENS

    residual_vocab = R_TOKENS + MIXED_TOKENS

    for _ in range(n_tokens):
        if rng.rand() < signal_prob:
            tokens.append(int(rng.choice(topic_vocab)))
        else:
            tokens.append(int(rng.choice(residual_vocab)))

    return tokens


def documents_to_text(documents: List[List[List[int]]]) -> List[List[str]]:
    """Convert token-based documents to readable text strings (one per paragraph)."""
    text_docs = []
    for doc in documents:
        paragraphs = []
        for para_tokens in doc:
            text = ' '.join([f't{t:04d}' for t in para_tokens])
            paragraphs.append(text)
        text_docs.append(paragraphs)
    return text_docs


def documents_to_tfidf_features(
    documents: List[List[str]],
    vectorizer=None,
    fit: bool = True,
    max_features: int = 512,
) -> Tuple:
    """Convert documents to TF-IDF features."""
    if vectorizer is None:
        vectorizer = TfidfVectorizer(max_features=max_features, lowercase=False)

    all_texts = [' '.join(doc) for doc in documents]

    if fit:
        features = vectorizer.fit_transform(all_texts)
    else:
        features = vectorizer.transform(all_texts)

    return features, vectorizer


def save_synthetic_data(data: Dict, path: str):
    """Save synthetic data to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    save_dict = {
        'X': data['X'].tolist(),
        'U': data['U'].tolist(),
        'T': data['T'].tolist(),
        'Y': data['Y'].tolist(),
        'true_ATE': float(data['true_ATE']),
    }

    with open(path, 'w') as f:
        json.dump(save_dict, f)

    doc_path = path.parent / (path.stem + '_documents.json')
    with open(doc_path, 'w') as f:
        json.dump(data['documents'], f)

    if 'paragraph_topics' in data:
        topic_path = path.parent / (path.stem + '_topics.json')
        with open(topic_path, 'w') as f:
            json.dump(data['paragraph_topics'], f)


def load_synthetic_data(path: str) -> Dict:
    """Load synthetic data from disk."""
    path = Path(path)

    with open(path) as f:
        save_dict = json.load(f)

    doc_path = path.parent / (path.stem + '_documents.json')
    with open(doc_path) as f:
        documents = json.load(f)

    data = {
        'X': np.array(save_dict['X']),
        'U': np.array(save_dict['U']),
        'T': np.array(save_dict['T']),
        'Y': np.array(save_dict['Y']),
        'true_ATE': save_dict['true_ATE'],
        'documents': documents,
    }

    topic_path = path.parent / (path.stem + '_topics.json')
    if topic_path.exists():
        with open(topic_path) as f:
            data['paragraph_topics'] = json.load(f)

    return data


if __name__ == '__main__':
    # Quick test
    data = generate_documents(100, random_state=0)
    print(f"Generated {len(data['T'])} instances")
    print(f"True ATE: {data['true_ATE']}")
    print(f"X shape: {data['X'].shape}")
    print(f"Treatment rate: {data['T'].mean():.3f}")
    print(f"Sample paragraph (T={data['T'][0]}): {data['documents'][0][0][:5]}")
