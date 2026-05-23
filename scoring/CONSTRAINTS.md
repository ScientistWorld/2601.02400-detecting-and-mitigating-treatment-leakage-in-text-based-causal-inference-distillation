# Scientist Constraints

## Data

The scientist must use the synthetic data generator in `data/synthetic_data.py`
without changing its causal structure or token allocation. The packaged scaled
benchmark currently uses:

- True ATE = 1.0.
- 3 observed Gaussian covariates.
- Binary unobserved confounder `U` taking values -1 and +1.
- Treatment assignment:
  `logit P(T=1) = 0.5*X1 + 0.3*X2 + 0.2*X3 + 1.6*U`.
- Outcome:
  `Y = 0.5*X1 + 0.3*X2 + 0.2*X3 + 1.8*U + 1.0*T + noise`.
- 20 paragraphs per document and 50 tokens per paragraph by default.
- Topic mixture: 80% treatment-leakage paragraphs and 20% confounder
  paragraphs, with no residual-only paragraphs in the scaled stress benchmark.
- Treatment paragraphs contain treatment tokens plus post-treatment
  outcome-proxy tokens; confounder paragraphs contain confounder tokens plus
  residual tokens.

These generator changes are a documented scale/data substitute for the paper's
GPT-2 simulation, used so the benchmark remains non-trivial at the much smaller
CPU-scale batch sizes available here. The scientist may not tune these
parameters per method or cherry-pick seeds.

## Evaluation Protocol

- Use `scripts/reproduce.sh` or `scripts/method.sh` to produce
  `scoring/method_outputs.json`, then use `scripts/evaluate.sh` to write
  `scoring/scores.json`.
- Evaluation must read method artifacts; evaluation code must not import from
  `method/`.
- Primary metrics are absolute bias, standard deviation, and RMSE against the
  known ATE.
- The paper-style simulation estimator is inverse propensity weighting with an
  L2-regularized logistic treatment model and L2-normalized TF-IDF document
  features.
- The packaged validation job uses 3 batches x 800 instances for a quick CPU
  check. Larger final runs should increase `N_BATCHES` and `N_INSTANCES`
  without changing the data generator or estimator.

The scientist may not:

- Use a different ATE estimator for the primary score.
- Change the true ATE, treatment equation, outcome equation, or topic/token
  allocation.
- Evaluate only favorable stringencies while hiding failures in the required
  sweeps.
