"""Public generator for the treatment-leakage text simulation (paper Algorithm 1).

This module is the *visible* problem definition.  Future agents may use it to
simulate as many development studies as they like.  The hidden test has its
own copy of the generator in ``eval/test/`` with its own seeds and somewhat
different text-generation details, so scores there cannot be reproduced or
tuned from this file.

Data-generating process, following Section 5.1 of the paper:

for each unit i:
    X_i ~ N(0, I_3)                                   (observed confounders)
    U_i ~ fair coin on {-1, +1}                        (unobserved confounder)
    T_i ~ Bernoulli(sigmoid(a_T . X_i + gamma U_i))   (treatment)
    Y_i ~ N(a_Y . X_i + delta U_i + tau T_i, 1)       (outcome)
    for each of K = 20 paragraphs j:
        Z_ij ~ Categorical: the unit's U topic (U+ or U-) with prob p_U,
               the unit's T topic (T+ if treated else T-) with prob p_T,
               the general background topic otherwise
        W_ij  = prompt(Z_ij) + L_ij tokens from a language model whose word
                probabilities are multiplied by exp(s_Z) for the 8 keywords of
                topic Z_ij (vocabulary distribution shift, strength s = 4);
                L_ij varies around 50 so paragraph length carries no topic
                signal, and the general topic opens with neutral prompts

The paper samples paragraphs from GPT-2.  Here the language model is a
Zipfian unigram model over a vocabulary of word ids; the per-topic keywords,
prompt words and the mapping from word ids to frequency ranks are drawn afresh
for every batch, so no word id has a fixed meaning across batches.

A *study* fixes the structural parameters (effect size, confounding strength,
text-leakage regime).  Replicate batches of a study share them, except that
each replicate's effect is the study effect plus a small jitter.  The causal
estimand of a batch is its effect ``tau`` (constant treatment effect, so the
average treatment effect equals ``tau``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TOPICS = ("G", "T+", "T-", "U+", "U-")  # codes 0..4 in paragraph_topics
G, T_POS, T_NEG, U_POS, U_NEG = range(5)

PUBLIC_CONFIG = {
    "vocab_size": 2000,
    "zipf_exponent": 1.05,
    "zipf_offset": 3.0,
    "n_paragraphs": 20,
    "paragraph_tokens": 50,
    "paragraph_tokens_spread": 12,
    "keywords_per_topic": 8,
    "keyword_rank_range": (40, 900),
    "prompt_words_per_topic": 3,
    "prompt_words_per_prompt": 2,
    "prompt_background_words": 6,
    "prompts_per_topic": 4,
    "n_country_words": 30,
    "exemplars_per_side": 8,
    "x_coef_t": (0.5, 0.3, 0.2),
    "x_coef_y": (0.5, 0.3, 0.2),
    "y_noise_sd": 1.0,
}

# Study-parameter priors.  Tuples are uniform ranges; scalars are fixed.
PUBLIC_REGIMES = {
    # The paper's simulation settings for the text: p_U = p_T = 0.2,
    # general topic 0.6, keyword strength 4 for T and U topics.
    "paper": {
        "tau": (-1.0, 3.0),
        "tau_jitter_sd": 0.5,
        "gamma": (0.8, 2.0),
        "abs_delta": (1.0, 3.0),
        "p_T": 0.2,
        "p_U": 0.2,
        "s_T": 4.0,
        "s_U": 4.0,
    },
    # Leakage and proxy strength vary across studies, from (almost) no
    # treatment passages to heavy leakage, and from weak to strong
    # confounder text.  This is the regime the paper's limitations section
    # flags as untested ("weaker or heterogeneous leakage").
    "heterogeneous": {
        "tau": (-1.0, 3.0),
        "tau_jitter_sd": 0.5,
        "gamma": (0.8, 2.0),
        "abs_delta": (1.0, 3.0),
        "p_T": (0.0, 0.4),
        "p_U": (0.1, 0.3),
        "s_T": (2.0, 5.0),
        "s_U": (2.5, 5.0),
    },
}


def _draw(rng: np.random.Generator, spec):
    if isinstance(spec, tuple):
        return float(rng.uniform(spec[0], spec[1]))
    return float(spec)


def sample_study(rng: np.random.Generator, regime: str, regimes=None) -> dict:
    """Draw the structural parameters of one study."""
    r = (regimes or PUBLIC_REGIMES)[regime]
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
    cfg = cfg or PUBLIC_CONFIG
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


OBSERVABLE_FIELDS = ("X", "T", "Y", "tokens", "para_lengths",
                     "exemplar_tokens", "exemplar_lengths", "vocab_size")


def save_batch(path, batch: dict) -> None:
    """Write only the observable fields of a batch to ``path`` (.npz)."""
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


def load_batch(path) -> dict:
    """Load a batch written in the evaluation input format."""
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    out["vocab_size"] = int(out["vocab_size"])
    out["tokens"] = out["tokens"].astype(np.int64)
    out["exemplar_tokens"] = out["exemplar_tokens"].astype(np.int64)
    out["T"] = out["T"].astype(np.int64)
    return out


def load_input_dir(input_dir) -> list[tuple[str, Path]]:
    """Return [(batch_id, path)] listed in an evaluation input directory."""
    input_dir = Path(input_dir)
    manifest = json.loads((input_dir / "manifest.json").read_text())
    return [(bid, input_dir / f"{bid}.npz") for bid in manifest["batches"]]


def paragraphs(batch: dict) -> list[list[np.ndarray]]:
    """Split the flat token array into documents -> paragraphs (word-id arrays)."""
    lengths = batch["para_lengths"]
    offsets = np.concatenate([[0], np.cumsum(lengths.reshape(-1))])
    toks = batch["tokens"]
    n, K = lengths.shape
    return [[toks[offsets[i * K + j]:offsets[i * K + j + 1]] for j in range(K)] for i in range(n)]


def as_text(word_ids) -> str:
    """Render word ids as a whitespace-separated string (w0000 w0001 ...)."""
    return " ".join(f"w{int(w):04d}" for w in word_ids)
