# Evaluation Targets

## Primary: bias
ATE estimation bias — the difference between estimated and true ATE.
- **Metric**: bias (lower is better)
- **Direction**: negative bias means over-correction, positive means under-correction
- **Goal**: achieve bias close to 0 with text distillation

## Constraint: sd
Standard deviation of ATE estimates across simulation batches.
- **Metric**: sd (lower is better)
- **Goal**: distillation should not excessively increase variance

## Constraint: rmse
Root mean squared error combining bias and variance.
- **Metric**: rmse (lower is better)
- **Goal**: overall quality of ATE estimates

## Ablation: no_adjustment
Baseline without text adjustment shows confounding bias from unobserved U.
- **Metric**: bias should be significantly higher than with distillation

## Ablation: no_distillation
Baseline using text without distillation shows treatment leakage bias.
- **Metric**: bias should be higher than with moderate distillation
