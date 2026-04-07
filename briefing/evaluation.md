# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation protocol — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocol for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

Three metrics are used to evaluate the quality of ATE estimates after text distillation:

1. **Bias**: The difference between the estimated ATE (τ̂) and the true ATE (τ). Lower absolute bias is better.
   - Computed as: bias = E[τ̂] - τ
   - Averaged over 1000 simulation batches

2. **Standard Deviation (SD)**: The standard deviation of ATE estimates across simulation batches. Lower SD is better, but must be balanced against bias.
   - Computed as: SD = std(τ̂) across batches
   - Each batch contains 10,000 instances

3. **Root Mean Squared Error (RMSE)**: Combines bias and variance into a single metric. Lower RMSE is better.
   - Computed as: RMSE = sqrt(bias² + SD²)

## Baselines and Targets

**Reference methods** (these are the baselines to beat or compare against):
- **No adjustment**: ATE estimated from observed confounders X only (ignoring unobserved confounder U)
- **No distillation**: Using full text W (without any treatment leakage removal)
- **Ground truth**: ATE estimated when U is fully observed

**Expected behavior**: No adjustment produces biased estimates (U is unobserved). No distillation also produces biased estimates due to treatment leakage. A good distillation method should reduce bias closer to ground truth. However, overly aggressive distillation removes confounder information and increases variance/bias in the other direction.

## Evaluation Protocol

**Simulation-based evaluation** (primary):
1. Generate 1000 batches of synthetic data. Each batch has 10,000 instances.
2. Each instance has: observed confounders X, unobserved confounder U, treatment T, outcome Y, and document W.
3. The true ATE is known by construction.
4. Apply the text distillation method at varying stringency levels.
5. Estimate ATE using Inverse Propensity Weighting (IPW) with L2-regularized logistic regression.
6. Compute bias, SD, and RMSE of τ̂ across batches for each stringency level.
7. Plot bias vs. stringency to identify the optimal distillation level.

**Stringency sweep**: For each distillation method, evaluate at multiple stringency levels (e.g., removing 0% to 100% of treatment-predictive content) to map the full bias-variance trade-off curve.

**ATE Estimation via IPW**:
- Propensity model: logistic regression predicting T from X and (distilled) text features
- ATE estimator: standard IPW formula weighting treated and control observations by inverse propensity scores
- Text features: L2-normalized TF-IDF vectors (top 256 terms)
- Numerical covariates: standardized before use
