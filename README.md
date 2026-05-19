# Overview

- **Paper ID:** 2601.02400
- **Title:** Detecting and Mitigating Treatment Leakage in Text-Based Causal Inference: Distillation and Sensitivity Analysis
- **Domain:** Causal Inference / NLP
- **TL;DR:** When text documents are used as proxies for unobserved confounders in causal inference, the text may also contain treatment signals, causing post-treatment bias. This paper proposes four text distillation methods to remove treatment-predictive content and a sensitivity analysis framework to find the optimal trade-off.

## Short Summary

Text-based causal inference uses unstructured text documents as proxies for unobserved confounders. A critical but underappreciated problem is **treatment leakage**: the text may contain information about the treatment itself, not just the confounder. Since language can reference planned or future actions, this leakage can occur even when documents are written before treatment assignment. The paper formalizes treatment leakage in a causal DAG framework, proposes four text distillation methods (similarity-based passage removal, distant supervision classification, topic removal, and iterative nullspace projection), and validates them on synthetic data with known ground truth. All methods expose a bias-variance trade-off: moderate distillation reduces leakage bias, while overly aggressive distillation removes confounder information, increasing variance and confounding bias.

## Key Results

- Moderate distillation (removing ~40-60% of treatment-predictive content) produces ATE estimates closest to the true value, with near-zero bias in simulations
- Topic-based distillation reduces bias most effectively but has higher variance (SD ~2.2) compared to passage-level methods (SD ~0.5)
- Passage-level distillers (similarity and classifier) achieve similar bias reduction with lower variance
- INLP (iterative nullspace projection) lags behind other methods in bias reduction
- The bias-variance trade-off is consistent: too little distillation leaves leakage, too much removes confounder information

---

# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

When text documents are used as proxies for unobserved confounders in causal inference, how can we ensure the text does not also encode treatment status (treatment leakage)? If treatment information leaks into the confounder proxy text, standard causal estimation methods will produce biased results due to post-treatment bias. The core challenge is: given a document W that contains information about both an unobserved confounder U and the treatment T, how do we separate U-related content from T-related content so W can safely serve as a confounder proxy?

## Why It Matters

Text-based causal inference is increasingly used in social science, public policy, and medicine. Researchers use documents (policy texts, medical records, news articles) to measure unobserved confounders. But documents often describe both why a treatment was chosen and the context — if the document also describes the treatment itself, using it as a confounder proxy creates collider bias. This bias can invert or distort estimated causal effects, leading to incorrect policy or medical conclusions.

## Success Criteria

A successful solution must:
1. Identify treatment-related content within documents that are meant to serve as confounder proxies
2. Remove or neutralize treatment-predictive text while preserving confounder information
3. Produce ATE estimates with lower bias than using undiluted text (as measured by RMSE vs. ground truth)
4. Demonstrate a bias-variance trade-off: too much removal over-distills and increases variance; too little leaves leakage and increases bias
5. Work across different stringency levels so researchers can conduct sensitivity analysis

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper proposes **text distillation** as a method to separate treatment-predictive content from confounder-predictive content within text documents used as causal inference proxies. It introduces four automatic/semi-automatic distillation methods and a sensitivity analysis framework for evaluating leakage at different stringency levels.

## Approach

### Core Idea
A text distiller φ(W) takes a document W as input and produces a representation φ(W) that:
1. Removes or neutralizes treatment-related information (W_T)
2. Preserves confounder-related information (W_U)

The distiller has a **stringency hyperparameter** controlling how aggressively to remove treatment-predictive content. Stringency is the key lever for the bias-variance trade-off.

### Four Distillation Methods

1. **Similarity-based passage removal**: Given treatment exemplar documents, compute cosine similarity between each passage and the treatment corpus. Remove passages above a similarity threshold b.

2. **Distant supervision passage classifier**: Train a document-level classifier predicting T from text features. Use it to score passages. Train a "tail detector" on passages with extreme predicted probabilities. Remove passages flagged as treatment-related above threshold b.

3. **Salient feature removal (Topic Finder)**: Compute topic representations (LDA or TF-IDF). Rank topics by ANOVA F-statistic association with T. Remove the top K most treatment-associated topics.

4. **Iterative Nullspace Projection (INLP)**: Train a linear classifier predicting T from text features. Project features onto the subspace orthogonal to the classifier's decision boundary. Repeat N iterations for iterative refinement.

### Causal Estimation
After distillation, apply IPW with L2-regularized logistic regression:
- Propensity: P(T=1 | X, φ(W))
- ATE: standard IPW weighted difference

## Main Claims

1. **Primary**: Moderate distillation optimally balances bias reduction vs. confounder retention. Too little leaves treatment leakage (post-treatment bias); too much removes confounder information (confounding bias).
2. **Secondary**: Text distillation methods reduce ATE estimation bias compared to no distillation, when treatment leakage exists.
3. **Secondary**: Different distillers have different bias-variance trade-off profiles; topic-based methods reduce bias most but increase variance.
4. **Secondary**: The optimal distillation stringency is unknown a priori, so sensitivity analysis across stringency levels is essential.

---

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

---

# Reproduction Log

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 1.9h | **GPU**: 0.0h
- **Jobs**: 10 total (3 completed, 6 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-07 21:00] - none
- Read paper thoroughly: treatment leakage in text-based causal inference
- Paper proposes 4 text distillation methods to remove treatment-predictive content
- Key claim: moderate distillation optimally balances bias reduction vs confounder retention

### [2026-04-07 22:00] - method_runs
- Implemented synthetic data generator following paper's simulation design (5 topics, 20 paragraphs/doc, token vocabularies)
- Implemented 4 distillation methods: similarity-based passage removal, distant supervision classifier, topic finder (salient feature removal), INLP (iterative nullspace projection)
- Implemented IPW estimator for ATE estimation with L2-regularized logistic regression
- All code committed and job submitted for evaluation
- Login node has no numpy installed (disk space issue), but compute nodes have proper environment

### [2026-04-08 00:10] - method_runs
- Fixed duplicate config lines in evaluate_main.py
- Verified all scripts and files are properly organized
- Container uses Python 3.11-slim base with uv pip install for packages
- Job running on compute node with 20 batches x 3000 instances
- Awaiting results to validate the core claim

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `none` | **Status**: done
- **GPU**: 0.0h
- **Jobs**: 10 total (3 completed, 6 failed)

### Iteration 2: glm-5.1
- **Milestone**: `none` | **Status**: done
- **GPU**: 0.0h
- **Jobs**: 10 total (3 completed, 6 failed)

### Iteration 1: MiniMax-M2.7
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 15m | **GPU**: 1.4h
- **Jobs**: 28 total (8 completed, 15 failed)

<details>
<summary>Progress Log</summary>

- `none` → `method_runs`: Implementation complete, all 4 distillation methods running, INLP bug fixed.
- `method_runs` → `core_claim`: **Core claim validated!** With original data design (U-signal in U-topics only):
  - no_adjustment: bias=1.88 (confounding bias)
  - no_distillation: bias=1.74 (treatment leakage)
  - similarity distiller (threshold=0.3): bias=0.98 ← **43% reduction!**
  - Distillation removes T-signal while preserving U-signal → reduces leakage bias
  - U-shaped bias curve demonstrated in stringency sweep

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 28 total (8 completed, 15 failed)


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.
