# Evaluation

## How a method is run

The evaluators call the method on disk once per experiment:

```bash
bash scripts/method.sh INPUT_DIR OUTPUT_JSON
```

- `scripts/method.sh` is the only entry point. Point it at your own code.
- The evaluator generates the batches itself, so the method never chooses
  seeds, batch counts or sample sizes.
- There is no time limit. Both experiments together must still fit in a
  6-hour CPU job, and the reference takes about 8 minutes on 8 cores.

### Input (`INPUT_DIR`)

- `manifest.json`: `{"batches": ["<batch_id>", ...]}`. Batch ids are random
  and say nothing about the study or the replicate.
- `<batch_id>.npz`, one per batch, with these fields:

| field | shape / type | meaning |
|---|---|---|
| `X` | (n, 3) float64 | observed covariates |
| `T` | (n,) int8 | treatment (0/1) |
| `Y` | (n,) float64 | outcome |
| `tokens` | (total,) uint16 | all word ids, document by document, paragraph by paragraph |
| `para_lengths` | (n, 20) int32 | number of words in each paragraph |
| `exemplar_tokens` | (total_ex,) uint16 | word ids of 16 treatment-related example passages: 8 for treated, then 8 for untreated |
| `exemplar_lengths` | (16,) int32 | length of each example passage |
| `vocab_size` | scalar | size of the word-id vocabulary |

`data/synthetic_data.py` provides the helpers `load_input_dir`, `load_batch`
and `paragraphs`. No confounder values, paragraph labels or true effects are
ever written.

### Output (`OUTPUT_JSON`)

```json
{"estimates": {"<batch_id>": {"ate": 1.23, "named": {"my_variant": 1.10}}}}
```

- `ate`: the ranked estimate. Every batch must have one.
- `named` (optional): extra estimates, reported under `_estimators` and never
  ranked. Names starting with `_` are ignored.
- Other top-level keys are ignored.

### Failure rule

The run fails if any of these happen:

- the method exits non-zero;
- the output file is missing or unreadable;
- any batch is missing;
- any `ate` is non-numeric or non-finite.

A failed run scores the worst value, 10.0, in every scored metric of every
experiment. Before it starts, the evaluator deletes any existing score file
and writes a provisional failure file, so a planted or stale file is never
kept.

## Metrics

For each batch the evaluator computes the error e = `ate` − true effect,
clipped to ±10. With 16 studies × 4 replicate batches per experiment:

- **bias** = mean over studies of |mean over that study's replicates of e|.
  This is the systematic error. Lower is better.
- **sd** = sqrt(mean over studies of the within-study variance of e). This is
  the instability across replicate datasets. Lower is better.
- **rmse** = sqrt(mean over all batches of e²). This is the overall error.
  Lower is better.

Bias is the primary metric. sd and rmse stop a method from appearing to
reduce bias by being erratic.

## Experiments and ranking

| experiment | weight | studies × replicates × units | what varies across studies |
|---|---|---|---|
| `simulation_main` | 0.6 | 16 × 4 × 2000 | effect size; confounding strength and direction |
| `simulation_heterogeneous_leakage` | 0.4 | 16 × 4 × 1000 | the above, plus the amount and strength of treatment-related and confounder-related text |

Ranking takes, for each experiment, the weight times the sum over metrics of
coefficient × improvement. The coefficients are bias 1.0, sd 0.5, rmse 0.8.
Each experiment ranks only the row `results.method`.

Each experiment also reports these entries, none of them ranked:

- `_baselines`: inverse-propensity estimates computed by the evaluator itself.
  `no_text_ipw` adjusts for covariates only; `full_text_ipw` adjusts for
  covariates plus the 256 most frequent terms (TF-IDF) of the whole document.
- `_reference_points.oracle_confounder_ipw`: the same estimator given the true
  hidden confounder. It is a floor no real method can use.
- `_estimators`: your `named` estimates.
- `_design`: the experiment's design.
- `_method_seconds`: run time, for information only.

## Visible and hidden studies

```bash
bash scripts/evaluate_train.sh   # visible studies -> scoring/scores_train.json
bash scripts/evaluate.sh         # same, plus a copy at scoring/scores.json
bash scripts/evaluate_test.sh    # hidden studies  -> scoring/scores_test.json
```

- **Visible studies** use the public generator in `data/` and a public seed.
  Use them for development.
- **Hidden studies** (`eval/test/`) use a secret key and a separate copy of
  the generator. Its text and parameter details differ from the public one.
  Its secret material is removed from disk while the method runs.
- All three scripts take no arguments and score whatever method is on disk.
- `scripts/baseline.sh` scores the two baselines through the same interface
  on the visible studies.
