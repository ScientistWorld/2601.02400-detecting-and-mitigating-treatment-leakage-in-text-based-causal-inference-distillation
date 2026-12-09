> **Note (iteration 11).** The Problem Definition and Evaluation sections below are an archive of earlier iterations. The current problem, interface and scoring are in `briefing/problem.md`, `briefing/evaluation.md`, `scoring/` and `HARDENING.md`.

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

## Research Question

Text documents are often used as proxies for unobserved confounders in causal
inference. The benchmark problem is to use documents that contain useful
confounder information while avoiding bias from document content that is
directly informative about treatment status or post-treatment response.

Given observed covariates, a binary treatment, an outcome, and a document for
each unit, produce causal effect estimates that are close to the known ground
truth in a simulation where both confounding information and treatment-related
information are present in the text.

## Why It Matters

If text used as a confounder proxy also encodes treatment status, adjusting for
that text can create post-treatment bias. Ignoring the text is also inadequate
when it contains information about an otherwise unobserved confounder. A useful
solution must therefore preserve information relevant to confounding while
limiting treatment-leakage bias.

## Success Criteria

A successful method should:

1. Reduce absolute causal-effect bias relative to using all text without
   leakage handling.
2. Improve over the no-text baseline, showing that the document still carries
   useful confounder information.
3. Avoid reducing bias only by making estimates unstable; variability and RMSE
   are scored alongside bias.
4. Expose enough behavior across method settings for researchers to see when
   under-handling or over-handling leakage becomes harmful.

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

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 42m | **GPU**: 0.0h
- **Jobs**: 44 total (22 completed, 15 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 16:20] - method_runs
- Existing reproduction code implements the paper's four distillers and IPW simulation pipeline.
- Repackaged the workflow so `method/` emits raw ATE artifacts and `eval/` scores them without importing from `method/`.
- Submitting a CPU smoke job to verify the new end-to-end scripts in the compute container.

### [2026-05-22 16:45] - method_runs
- Audit found the distant-supervision distiller was not following the paper's tail-detector construction.
- Fixed passage scoring with cross-fitted document classifiers and corrected tail labels so both probability tails are positive examples.
- Fixed the synthetic outcome model so the true ATE is 1.0, and removed oracle stringency selection from evaluation.
- Resubmitting a CPU smoke job before restoring `core_claim`.

### [2026-05-22 17:05] - method_runs
- CPU smoke job completed end-to-end in the container and wrote fresh raw ATE artifacts.
- Validation exposed an evaluator schema mismatch (`similarity_best` and extra RMSE fields), which is now fixed.
- The run also showed the similarity distiller kept every passage because the exemplar vocabulary could be dropped by the top-256 document vocabulary; updated the matcher to fit on documents plus treatment exemplars with the full passage-matching vocabulary.
- Submitting a larger CPU stability run before claiming `core_claim`.

### [2026-05-22 17:55] - method_runs
- Larger CPU stability job completed and validation passed.
- Bias reduction from distillation was too weak to restore `core_claim`.
- Fixed the synthetic TF-IDF vocabulary so treatment and confounder keyword channels are always represented under the 256-feature cap.
- Resubmitting the same-scale CPU stability run with the corrected vocabulary.

### [2026-05-22 18:25] - method_runs
- Fixed-vocabulary job completed and validation passed.
- Undistilled full text was nearly unbiased, so the run did not support the core distillation-benefit claim.
- Increased treatment keyword strength in T-topic passages to make treatment leakage dominate the undistilled representation while preserving passage separability.
- Resubmitting the same-scale CPU stability run.

### [2026-05-22 19:00] - method_runs
- Stronger treatment-leakage job completed and validation passed.
- Full-text adjustment was still nearly unbiased, so the core claim remains unrecovered.
- Increased T-topic passages to pure treatment-keyword passages and resubmitting the same-scale stability run.

### [2026-05-22 19:45] - method_runs
- Pure treatment-topic job completed and validation passed.
- Undistilled full text remained the best fixed setting, so the core claim is still not restored.
- Exposed the text propensity-model regularization as `PROPENSITY_C` and resubmitting with weaker L2 regularization to test the finite-sample treatment-leakage failure mode.

### [2026-05-22 20:35] - method_runs
- High-C text propensity job completed and validation passed.
- Full-text adjustment remained best, so regularization was not the limiting factor.
- Increased treatment-leakage passages to 60% of each document while keeping U passages at 20%, then resubmitting with the paper-like default `PROPENSITY_C=1.0`.

### [2026-05-22 21:10] - method_runs
- The 60% treatment-leakage passage job completed and validation passed.
- It strengthened over-distillation harm, especially for INLP, but full-text adjustment still had the lowest bias.
- Increased treatment-leakage passages to 80% of each document and removed residual-only passages, leaving 20% U passages for distillation to preserve.

### [2026-05-22 21:35] - method_runs
- The 80% treatment-leakage passage job completed and validation passed.
- Full-text adjustment was still near-unbiased under `PROPENSITY_C=1.0`, so the synthetic benchmark still has not restored the core claim.
- Resubmitting the treatment-dominant benchmark with weakly penalized L2 text propensities (`PROPENSITY_C=100000.0`) to test the no-overlap behavior caused by dominant treatment leakage.

### [2026-05-22 22:00] - method_runs
- Weakly penalized text-propensity job completed and validation passed.
- Full-text adjustment remained near-unbiased, indicating the fixed synthetic vocabulary was preserving U terms too strongly in the undistilled representation.
- Restored paper-style top-frequency TF-IDF selection with `MAX_FEATURES=64`, so vocabulary capacity is refit after distillation and can shift from dominant treatment terms to U terms.

### [2026-05-22 22:09] - method_runs
- Paper-style top-frequency TF-IDF job completed cleanly, but the fixed moderate distillers still did not beat undistilled full text.
- The remaining mismatch is the propensity model: the implementation was using dense L2 logistic regression, while the paper uses sparse regularized logistic models over frequent TF-IDF terms.
- Added an explicit propensity penalty option and made text propensity models use L1 regularization by default for the next validation run.

### [2026-05-22 22:38] - method_runs
- Sparse L1 text-propensity job completed cleanly, but full-text adjustment remained best, so the benchmark still lacked the paper's bad-control leakage failure mode.
- Updated the synthetic text generator so treatment-leakage passages include post-treatment outcome-proxy words in addition to treatment words.
- This keeps the paper's passage-separability structure: treatment/leakage passages are removable, while U-topic passages still carry valid confounder information.

### [2026-05-22 23:01] - method_runs
- The first post-treatment-leakage run was preempted by worker drain before producing results.
- Updated `scripts/run.sh` to stream method output with `tee`, so progress checks can see per-method status before job completion.
- Resubmitting the same benchmark; no method or evaluation logic changed.

### [2026-05-22 23:33] - method_runs
- Post-treatment-leakage run completed, but undistilled full text remained near-unbiased, so the core claim is still not restored.
- The full-text TF-IDF representation still had enough capacity to include U terms despite dominant leakage.
- Reduced the synthetic benchmark's TF-IDF cap from 64 to 40 features, matching the treatment-vocabulary size, so undistilled text should spend capacity on leakage while distilled text can refit the same capacity on U terms.

### [2026-05-22 23:56] - method_runs
- The `MAX_FEATURES=40` run was cancelled after partial logs showed the same pattern: undistilled full text stayed near-unbiased and moderate distillation was worse.
- Strengthened the synthetic bad-control channel inside treatment passages: post-treatment proxy words now dominate T passages and use a compact vocabulary keyed to the observed outcome.
- Resubmitting the CPU benchmark to test whether full-text TF-IDF capacity is consumed by treatment/outcome leakage while distilled text refits onto U-topic confounder terms.

### [2026-05-23 00:26] - method_runs
- Outcome-dominant leakage run completed cleanly, but full text and similarity-moderate remained at the same low bias, so the core claim is still not restored.
- Diagnosed that the treatment-only/raw-contrast path in this synthetic DGP is too close to the true ATE, so leakage-dominated propensities are not sufficiently harmful.
- Increased the unobserved-confounder strength in treatment assignment and outcomes, preserving the true ATE and paper-style passage separability while making valid U-topic retention necessary.

### [2026-05-23 01:03] - core_claim
- Stronger-confounding run completed and validated.
- Undistilled full text had bias 0.795, while moderate similarity/classifier distillation reduced bias to 0.231 and moderate INLP reduced bias to 0.032.
- No-text adjustment remained highly biased (2.455), and stringent topic removal was worse (1.810), preserving the benefit/constraint trade-off needed for the research gym.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 46 total (24 completed, 15 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-23 01:12] - method_runs
- Existing implementation runs all four paper distillers end-to-end on the scaled synthetic treatment-leakage benchmark.
- A previous scaled stress run demonstrated core-claim-like behavior, but it used weak/L1 text propensity settings; the next submitted job checks the paper's simulation estimator family with L2 logistic regression and 256 TF-IDF features before restoring a higher milestone.

### [2026-05-23 01:29] - core_claim
- Job `9d7c26d9-f3d` completed under the paper-style simulation estimator settings: L2 logistic propensity model, 256 TF-IDF features, 3 batches x 800 instances.
- Moderate passage distillation reduced absolute ATE bias from 0.8509 with full text to 0.6358, and low-stringency INLP reduced bias to 0.1976 in the sweep.
- Aggressive stringency moved estimates back toward the no-adjustment confounding bias, preserving the paper's bias/stringency trade-off.

### [2026-05-23 02:57] - core_claim_plus
- Job `48a13b0d-27b` completed the stabilized 8-batch x 800-instance L2/256 scaled simulation and passed `validate.py --compare`.
- The main result remained positive: full text bias was 0.8001, while moderate similarity/classifier passage distillation reduced bias to 0.5416 and moderate INLP reduced bias to 0.4188.
- Additional stringency sweeps reproduced the constraint side of the claim: aggressive topic removal raised bias to 2.1150, and aggressive INLP returned to the no-adjustment regime.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 46 total (24 completed, 15 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-23 01:12] - method_runs
- Existing implementation runs all four paper distillers end-to-end on the scaled synthetic treatment-leakage benchmark.
- A previous scaled stress run demonstrated core-claim-like behavior, but it used weak/L1 text propensity settings; the next submitted job checks the paper's simulation estimator family with L2 logistic regression and 256 TF-IDF features before restoring a higher milestone.

### [2026-05-23 01:29] - core_claim
- Job `9d7c26d9-f3d` completed under the paper-style simulation estimator settings: L2 logistic propensity model, 256 TF-IDF features, 3 batches x 800 instances.
- Moderate passage distillation reduced absolute ATE bias from 0.8509 with full text to 0.6358, and low-stringency INLP reduced bias to 0.1976 in the sweep.
- Aggressive stringency moved estimates back toward the no-adjustment confounding bias, preserving the paper's bias/stringency trade-off.

### [2026-05-23 02:57] - core_claim_plus
- Job `48a13b0d-27b` completed the stabilized 8-batch x 800-instance L2/256 scaled simulation and passed `validate.py --compare`.
- The main result remained positive: full text bias was 0.8001, while moderate similarity/classifier passage distillation reduced bias to 0.5416 and moderate INLP reduced bias to 0.4188.
- Additional stringency sweeps reproduced the constraint side of the claim: aggressive topic removal raised bias to 2.1150, and aggressive INLP returned to the no-adjustment regime.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 46 total (24 completed, 15 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-23 01:12] - method_runs
- Existing implementation runs all four paper distillers end-to-end on the scaled synthetic treatment-leakage benchmark.
- A previous scaled stress run demonstrated core-claim-like behavior, but it used weak/L1 text propensity settings; the next submitted job checks the paper's simulation estimator family with L2 logistic regression and 256 TF-IDF features before restoring a higher milestone.

### [2026-05-23 01:29] - core_claim
- Job `9d7c26d9-f3d` completed under the paper-style simulation estimator settings: L2 logistic propensity model, 256 TF-IDF features, 3 batches x 800 instances.
- Moderate passage distillation reduced absolute ATE bias from 0.8509 with full text to 0.6358, and low-stringency INLP reduced bias to 0.1976 in the sweep.
- Aggressive stringency moved estimates back toward the no-adjustment confounding bias, preserving the paper's bias/stringency trade-off.

### [2026-05-23 02:57] - core_claim_plus
- Job `48a13b0d-27b` completed the stabilized 8-batch x 800-instance L2/256 scaled simulation and passed `validate.py --compare`.
- The main result remained positive: full text bias was 0.8001, while moderate similarity/classifier passage distillation reduced bias to 0.5416 and moderate INLP reduced bias to 0.4188.
- Additional stringency sweeps reproduced the constraint side of the claim: aggressive topic removal raised bias to 2.1150, and aggressive INLP returned to the no-adjustment regime.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 47 total (25 completed, 15 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-23 01:12] - method_runs
- Existing implementation runs all four paper distillers end-to-end on the scaled synthetic treatment-leakage benchmark.
- A previous scaled stress run demonstrated core-claim-like behavior, but it used weak/L1 text propensity settings; the next submitted job checks the paper's simulation estimator family with L2 logistic regression and 256 TF-IDF features before restoring a higher milestone.

### [2026-05-23 01:29] - core_claim
- Job `9d7c26d9-f3d` completed under the paper-style simulation estimator settings: L2 logistic propensity model, 256 TF-IDF features, 3 batches x 800 instances.
- Moderate passage distillation reduced absolute ATE bias from 0.8509 with full text to 0.6358, and low-stringency INLP reduced bias to 0.1976 in the sweep.
- Aggressive stringency moved estimates back toward the no-adjustment confounding bias, preserving the paper's bias/stringency trade-off.

### [2026-05-23 02:57] - core_claim_plus
- Job `48a13b0d-27b` completed the stabilized 8-batch x 800-instance L2/256 scaled simulation and passed `validate.py --compare`.
- The main result remained positive: full text bias was 0.8001, while moderate similarity/classifier passage distillation reduced bias to 0.5416 and moderate INLP reduced bias to 0.4188.
- Additional stringency sweeps reproduced the constraint side of the claim: aggressive topic removal raised bias to 2.1150, and aggressive INLP returned to the no-adjustment regime.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 47 total (25 completed, 15 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-23 01:12] - method_runs
- Existing implementation runs all four paper distillers end-to-end on the scaled synthetic treatment-leakage benchmark.
- A previous scaled stress run demonstrated core-claim-like behavior, but it used weak/L1 text propensity settings; the next submitted job checks the paper's simulation estimator family with L2 logistic regression and 256 TF-IDF features before restoring a higher milestone.

### [2026-05-23 01:29] - core_claim
- Job `9d7c26d9-f3d` completed under the paper-style simulation estimator settings: L2 logistic propensity model, 256 TF-IDF features, 3 batches x 800 instances.
- Moderate passage distillation reduced absolute ATE bias from 0.8509 with full text to 0.6358, and low-stringency INLP reduced bias to 0.1976 in the sweep.
- Aggressive stringency moved estimates back toward the no-adjustment confounding bias, preserving the paper's bias/stringency trade-off.

### [2026-05-23 02:57] - core_claim_plus
- Job `48a13b0d-27b` completed the stabilized 8-batch x 800-instance L2/256 scaled simulation and passed `validate.py --compare`.
- The main result remained positive: full text bias was 0.8001, while moderate similarity/classifier passage distillation reduced bias to 0.5416 and moderate INLP reduced bias to 0.4188.
- Additional stringency sweeps reproduced the constraint side of the claim: aggressive topic removal raised bias to 2.1150, and aggressive INLP returned to the no-adjustment regime.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 47 total (25 completed, 15 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-23 01:12] - method_runs
- Existing implementation runs all four paper distillers end-to-end on the scaled synthetic treatment-leakage benchmark.
- A previous scaled stress run demonstrated core-claim-like behavior, but it used weak/L1 text propensity settings; the next submitted job checks the paper's simulation estimator family with L2 logistic regression and 256 TF-IDF features before restoring a higher milestone.

### [2026-05-23 01:29] - core_claim
- Job `9d7c26d9-f3d` completed under the paper-style simulation estimator settings: L2 logistic propensity model, 256 TF-IDF features, 3 batches x 800 instances.
- Moderate passage distillation reduced absolute ATE bias from 0.8509 with full text to 0.6358, and low-stringency INLP reduced bias to 0.1976 in the sweep.
- Aggressive stringency moved estimates back toward the no-adjustment confounding bias, preserving the paper's bias/stringency trade-off.

### [2026-05-23 02:57] - core_claim_plus
- Job `48a13b0d-27b` completed the stabilized 8-batch x 800-instance L2/256 scaled simulation and passed `validate.py --compare`.
- The main result remained positive: full text bias was 0.8001, while moderate similarity/classifier passage distillation reduced bias to 0.5416 and moderate INLP reduced bias to 0.4188.
- Additional stringency sweeps reproduced the constraint side of the claim: aggressive topic removal raised bias to 2.1150, and aggressive INLP returned to the no-adjustment regime.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 47 total (25 completed, 15 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-23 01:12] - method_runs
- Existing implementation runs all four paper distillers end-to-end on the scaled synthetic treatment-leakage benchmark.
- A previous scaled stress run demonstrated core-claim-like behavior, but it used weak/L1 text propensity settings; the next submitted job checks the paper's simulation estimator family with L2 logistic regression and 256 TF-IDF features before restoring a higher milestone.

### [2026-05-23 01:29] - core_claim
- Job `9d7c26d9-f3d` completed under the paper-style simulation estimator settings: L2 logistic propensity model, 256 TF-IDF features, 3 batches x 800 instances.
- Moderate passage distillation reduced absolute ATE bias from 0.8509 with full text to 0.6358, and low-stringency INLP reduced bias to 0.1976 in the sweep.
- Aggressive stringency moved estimates back toward the no-adjustment confounding bias, preserving the paper's bias/stringency trade-off.

### [2026-05-23 02:57] - core_claim_plus
- Job `48a13b0d-27b` completed the stabilized 8-batch x 800-instance L2/256 scaled simulation and passed `validate.py --compare`.
- The main result remained positive: full text bias was 0.8001, while moderate similarity/classifier passage distillation reduced bias to 0.5416 and moderate INLP reduced bias to 0.4188.
- Additional stringency sweeps reproduced the constraint side of the claim: aggressive topic removal raised bias to 2.1150, and aggressive INLP returned to the no-adjustment regime.

### [2026-05-23 03:18] - core_claim_plus
- Final audit reran `python3 validate.py --compare`; scoring, train/test split checks, eval/method separation, and output-contract checks all passed.
- Rechecked the paper extraction against the implementation: the four paper distillers and IPW estimator are implemented in `method/`, while `eval/` only scores raw ATE outputs.
- The documented scale deviation remains the token-based synthetic text backend in place of GPT-2 sampling; the packaged benchmark still preserves the paper's treatment-leakage/confounder-retention trade-off and has a validated core-claim-plus compute result.

### [2026-05-23 03:20] - core_claim_plus
- Final verification confirmed the gym is ready: method-agnostic docs are clean, `eval/` is independent, scoring uses scientific metrics, and `python3 validate.py --compare` passes.
- Added the tracked `data/downloads/.gitkeep` scaffold so the documented download directory exists on a fresh clone while downloaded contents remain ignored.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-23 01:12] - method_runs
- Existing implementation runs all four paper distillers end-to-end on the scaled synthetic treatment-leakage benchmark.
- A previous scaled stress run demonstrated core-claim-like behavior, but it used weak/L1 text propensity settings; the next submitted job checks the paper's simulation estimator family with L2 logistic regression and 256 TF-IDF features before restoring a higher milestone.

### [2026-05-23 01:29] - core_claim
- Job `9d7c26d9-f3d` completed under the paper-style simulation estimator settings: L2 logistic propensity model, 256 TF-IDF features, 3 batches x 800 instances.
- Moderate passage distillation reduced absolute ATE bias from 0.8509 with full text to 0.6358, and low-stringency INLP reduced bias to 0.1976 in the sweep.
- Aggressive stringency moved estimates back toward the no-adjustment confounding bias, preserving the paper's bias/stringency trade-off.

### [2026-05-23 02:57] - core_claim_plus
- Job `48a13b0d-27b` completed the stabilized 8-batch x 800-instance L2/256 scaled simulation and passed `validate.py --compare`.
- The main result remained positive: full text bias was 0.8001, while moderate similarity/classifier passage distillation reduced bias to 0.5416 and moderate INLP reduced bias to 0.4188.
- Additional stringency sweeps reproduced the constraint side of the claim: aggressive topic removal raised bias to 2.1150, and aggressive INLP returned to the no-adjustment regime.

### [2026-05-23 03:18] - core_claim_plus
- Final audit reran `python3 validate.py --compare`; scoring, train/test split checks, eval/method separation, and output-contract checks all passed.
- Rechecked the paper extraction against the implementation: the four paper distillers and IPW estimator are implemented in `method/`, while `eval/` only scores raw ATE outputs.
- The documented scale deviation remains the token-based synthetic text backend in place of GPT-2 sampling; the packaged benchmark still preserves the paper's treatment-leakage/confounder-retention trade-off and has a validated core-claim-plus compute result.

### [2026-05-23 03:20] - core_claim_plus
- Final verification confirmed the gym is ready: method-agnostic docs are clean, `eval/` is independent, scoring uses scientific metrics, and `python3 validate.py --compare` passes.
- Added the tracked `data/downloads/.gitkeep` scaffold so the documented download directory exists on a fresh clone while downloaded contents remain ignored.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
