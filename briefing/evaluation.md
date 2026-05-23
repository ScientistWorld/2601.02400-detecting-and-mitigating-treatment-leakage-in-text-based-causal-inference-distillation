# Evaluation

## Output Contract

Evaluation is method-agnostic. A method run must write
`scoring/method_outputs.json` containing:

- `metadata.true_ate`: the known simulation ground-truth effect.
- `ates`: a mapping from result key to a list of causal-effect estimates, one
  per simulation batch.

`scripts/evaluate.sh` reads that artifact and writes `scoring/scores.json`.
It does not import from `method/` or rerun the method.

## Metrics

The scored metrics compare each list of estimates against the known true
effect:

- **bias**: absolute difference between the mean estimate and the true effect.
  Lower is better.
- **sd**: standard deviation of estimates across batches. Lower is better.
- **rmse**: square root of squared bias plus variance. Lower is better.

Bias is the primary benefit metric. SD and RMSE prevent methods from appearing
better by trading bias for unstable estimates.

## Experiments

The standard score file contains three comparable experiment groups:

- `simulation_main`: headline comparison of no-text, full-text, and
  leakage-handled text results.
- `simulation_stringency_ablation`: checks that overly aggressive handling of
  treatment-related text can become harmful.
- `simulation_no_adjustment`: verifies that text is needed to reduce
  unobserved-confounding bias and that leakage handling improves on full-text
  adjustment in the reproduced setting.

Train/test evaluators split the same method-produced batch estimates by even
and odd batch index. The split is lightweight and checks that improvements are
not tied to only one visible subset of simulation seeds.

## Reusable Evaluation Command

After a method writes `scoring/method_outputs.json`, run:

```bash
bash scripts/evaluate.sh scoring/method_outputs.json scoring/scores.json
```

For visible and held-out slices, run:

```bash
bash scripts/evaluate_train.sh scoring/method_outputs.json scoring/scores_train.json
bash scripts/evaluate_test.sh scoring/method_outputs.json scoring/scores_test.json
```
