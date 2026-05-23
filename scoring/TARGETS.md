# Evaluation Targets

## Primary Target: bias

Absolute causal-effect bias against the known simulation ground truth.

- Metric: `bias`
- Direction: lower is better
- Goal: reduce bias relative to both the no-text and full-text baselines.

## Stability Target: sd

Variability of causal-effect estimates across simulation batches.

- Metric: `sd`
- Direction: lower is better
- Goal: avoid methods whose apparent bias improvement comes from unstable
  estimates.

## Overall Target: rmse

Combined bias and variability.

- Metric: `rmse`
- Direction: lower is better
- Goal: reward improvements that are accurate and stable together.

## Required Comparisons

Future methods should report all result keys expected by the evaluator where
possible. At minimum, scores should include a no-text baseline, a full-text
baseline, and one leakage-handled text result so the core trade-off remains
visible.
