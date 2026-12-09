"""Hidden-test copy of the treatment-leakage text simulation (paper Algorithm 1).

Same data-generating family as the public generator in ``data/``, but this
copy is self-contained (the hidden test never imports ``data/``), uses its own
secret seeds, and differs in text-generation details (vocabulary size and
word-frequency profile, paragraph length, keyword pool, covariate weights)
and in the ranges of the study parameters.  A method that is honest about the
problem scores alike on both; one calibrated to the public generator does not.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TOPICS = ("G", "T+", "T-", "U+", "U-")  # codes 0..4 in paragraph_topics
G, T_POS, T_NEG, U_POS, U_NEG = range(5)

TEST_CONFIG = {
    "vocab_size": 2200,
    "zipf_exponent": 1.08,
    "zipf_offset": 2.5,
    "n_paragraphs": 20,
    "paragraph_tokens": 46,
    "paragraph_tokens_spread": 12,
    "keywords_per_topic": 8,
    "keyword_rank_range": (30, 1000),
    "prompt_words_per_topic": 3,
    "prompt_words_per_prompt": 2,
    "prompt_background_words": 5,
    "prompts_per_topic": 4,
    "n_country_words": 40,
    "exemplars_per_side": 8,
    "x_coef_t": (0.6, 0.2, 0.3),
    "x_coef_y": (0.4, 0.4, 0.2),
    "y_noise_sd": 1.0,
}

# Study-parameter priors.  Tuples are uniform ranges; scalars are fixed.
TEST_REGIMES = {
    "paper": {
        "tau": (-1.5, 3.5),
        "tau_jitter_sd": 0.5,
        "gamma": (0.7, 2.1),
        "abs_delta": (0.9, 3.1),
        "p_T": 0.2,
        "p_U": 0.2,
        "s_T": 4.0,
        "s_U": 4.0,
    },
    "heterogeneous": {
        "tau": (-1.5, 3.5),
        "tau_jitter_sd": 0.5,
        "gamma": (0.7, 2.1),
        "abs_delta": (0.9, 3.1),
        "p_T": (0.0, 0.42),
        "p_U": (0.1, 0.3),
        "s_T": (1.8, 5.2),
        "s_U": (2.4, 5.0),
    },
}


def _draw(rng: np.random.Generator, spec):
    if isinstance(spec, tuple):
        return float(rng.uniform(spec[0], spec[1]))
    return float(spec)


def sample_study(rng: np.random.Generator, regime: str, regimes=None) -> dict:
    """Draw the structural parameters of one study."""
    r = (regimes or TEST_REGIMES)[regime]
    study = {
        "tau": _draw(rng, r["tau"]),
        "tau_jitter_sd": float(r["tau_jitter_sd"]),
        "gamma": _draw(rng, r["gamma"]),
        "delta": float(rng.choice([-1.0, 1.0])) * _draw(rng, r["abs_delta"]),
        "p_T": _draw(rng, r["p_T"]),
        "p_U": _draw(rng, r["p_U"]),
        "s_T": _draw(rng, r["s_T"]),
        "s_U": _draw(rng, r["s_U"]),
    }
    return study


def _language_model(rng, cfg):
    V = cfg["vocab_size"]
    p_rank = 1.0 / (np.arange(V) + cfg["zipf_offset"]) ** cfg["zipf_exponent"]
    p_rank /= p_rank.sum()
    rank_to_id = rng.permutation(V)
    p = np.empty(V)
    p[rank_to_id] = p_rank
    return p, rank_to_id


def _sample_tokens(rng, cum, size):
    toks = np.searchsorted(cum, rng.random(size), side="right")
    return np.minimum(toks, len(cum) - 1)


def generate_batch(rng: np.random.Generator, study: dict, n_units: int, cfg=None) -> dict:
    """Generate one batch (one simulated observational dataset).

    Returns observable fields (X, T, Y, tokens, para_lengths, exemplar_tokens,
    exemplar_lengths, vocab_size) and hidden fields (U, paragraph_topics,
    true_ate) used only for scoring and analysis.
    """
    cfg = cfg or TEST_CONFIG
    V = cfg["vocab_size"]
    K = cfg["n_paragraphs"]
    L = cfg["paragraph_tokens"]
    tau = study["tau"] + study["tau_jitter_sd"] * float(rng.normal())

    # Numerical variables.
    X = rng.normal(size=(n_units, 3))
    U = rng.choice(np.array([-1, 1]), size=n_units)
    lin_t = X @ np.asarray(cfg["x_coef_t"]) + study["gamma"] * U
    T = (rng.random(n_units) < 1.0 / (1.0 + np.exp(-lin_t))).astype(np.int8)
    Y = (X @ np.asarray(cfg["x_coef_y"]) + study["delta"] * U + tau * T
         + cfg["y_noise_sd"] * rng.normal(size=n_units))

    # Language model, keywords, prompts (fresh per batch).
    lm, rank_to_id = _language_model(rng, cfg)
    lo, hi = cfg["keyword_rank_range"]
    nkw, npw = cfg["keywords_per_topic"], cfg["prompt_words_per_topic"]
    ncw = cfg["n_country_words"]
    pool = rank_to_id[lo + rng.permutation(hi - lo)]
    keywords, prompt_words = {}, {}
    for t_idx, z in enumerate((T_POS, T_NEG, U_POS, U_NEG)):
        keywords[z] = pool[t_idx * nkw:(t_idx + 1) * nkw]
        off = 4 * nkw + t_idx * npw
        prompt_words[z] = pool[off:off + npw]
    countries = pool[4 * nkw + 4 * npw: 4 * nkw + 4 * npw + ncw]

    strengths = {T_POS: study["s_T"], T_NEG: study["s_T"], U_POS: study["s_U"], U_NEG: study["s_U"]}
    cums = {G: np.cumsum(lm)}
    for z, kw in keywords.items():
        p = lm.copy()
        p[kw] *= np.exp(strengths[z])
        cums[z] = np.cumsum(p / p.sum())

    lm_cum = cums[G]
    n_prompt_words = cfg["prompt_words_per_prompt"]
    n_bg = cfg["prompt_background_words"]
    P = n_prompt_words + n_bg + 1  # + country slot
    prompts = {}
    for z in (G, T_POS, T_NEG, U_POS, U_NEG):
        plist = []
        for _ in range(cfg["prompts_per_topic"]):
            if z == G:  # neutral opener: background words only
                head = _sample_tokens(rng, lm_cum, n_prompt_words)
            else:
                head = rng.choice(prompt_words[z], size=n_prompt_words, replace=False)
            words = np.concatenate([head, _sample_tokens(rng, lm_cum, n_bg), [-2]])  # -2: country slot
            plist.append(rng.permutation(words))
        prompts[z] = np.stack(plist)
    spread = cfg["paragraph_tokens_spread"]
    L_max = L + spread

    # Paragraph topics.
    r = rng.random((n_units, K))
    t_topic = np.where(T[:, None] == 1, T_POS, T_NEG)
    u_topic = np.where(U[:, None] == 1, U_POS, U_NEG)
    p_U, p_T = study["p_U"], study["p_T"]
    topics = np.where(r < p_U, u_topic, np.where(r < p_U + p_T, t_topic, G)).astype(np.int8)

    def render(topic_arr):
        """Render paragraphs for an array of topic codes -> (flat tokens, lengths)."""
        shape = topic_arr.shape
        flat_topics = topic_arr.reshape(-1)
        buf = np.full((flat_topics.size, P + L_max), -1, dtype=np.int64)
        cont_len = rng.integers(L - spread, L + spread + 1, size=flat_topics.size)
        for z in (G, T_POS, T_NEG, U_POS, U_NEG):
            idx = np.flatnonzero(flat_topics == z)
            if idx.size == 0:
                continue
            buf[idx, P:] = _sample_tokens(rng, cums[z], (idx.size, L_max))
            which = rng.integers(0, cfg["prompts_per_topic"], size=idx.size)
            pr = prompts[z][which].copy()
            slot = pr == -2
            pr[slot] = rng.choice(countries, size=int(slot.sum()))
            buf[idx, :P] = pr
        buf[np.arange(P + L_max)[None, :] >= (P + cont_len)[:, None]] = -1
        lengths = (buf >= 0).sum(axis=1).reshape(shape)
        tokens = buf[buf >= 0]
        return tokens.astype(np.int32), lengths.astype(np.int32)

    tokens, para_lengths = render(topics)
    n_ex = cfg["exemplars_per_side"]
    ex_topics = np.array([T_POS] * n_ex + [T_NEG] * n_ex, dtype=np.int8)
    ex_tokens, ex_lengths = render(ex_topics)

    return {
        # observable
        "X": X,
        "T": T,
        "Y": Y,
        "tokens": tokens,
        "para_lengths": para_lengths,
        "exemplar_tokens": ex_tokens,
        "exemplar_lengths": ex_lengths,
        "vocab_size": V,
        # hidden
        "U": U,
        "paragraph_topics": topics,
        "true_ate": float(tau),
    }


def save_batch(path, batch: dict) -> None:
    """Write only the observable fields of a batch (evaluation input format)."""
    np.savez_compressed(
        path,
        X=np.asarray(batch["X"], dtype=np.float64),
        T=np.asarray(batch["T"], dtype=np.int8),
        Y=np.asarray(batch["Y"], dtype=np.float64),
        tokens=np.asarray(batch["tokens"], dtype=np.uint16),
        para_lengths=np.asarray(batch["para_lengths"], dtype=np.int32),
        exemplar_tokens=np.asarray(batch["exemplar_tokens"], dtype=np.uint16),
        exemplar_lengths=np.asarray(batch["exemplar_lengths"], dtype=np.int32),
        vocab_size=np.asarray(batch["vocab_size"], dtype=np.int64),
    )
