# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

### [2026-12-09] - core_claim_plus (iteration 11, hardening)
- Rebuilt the gym around a hidden test that runs the method (`scripts/method.sh`) on secret simulated studies (16 studies x 4 replicates per experiment, per-study effect sizes) and recomputes bias/sd/rmse; failures score worst values.
- Restored the paper's Algorithm 1 text design (topic mix U 0.2 / T 0.2 / general 0.6, keyword shift exp(4) on 8 keywords, 4 prompts per topic, K = 20) and re-implemented all four distillers with their stringency sweeps plus the paper's L2-logistic/TF-IDF-256 IPW estimator.
- Job `dd1f7bce-dc9`: on hidden studies the reference (similarity distiller, b = 0.15) scores bias 0.608 / rmse 0.678 against full-text adjustment 1.393 / 1.611 and no-text 2.135 / 2.313 (paired R +0.997 +- 0.204 over no distillation); the similarity and classifier sweeps show the paper's lax/moderate/stringent U-shape; INLP lags; the topic finder lowers bias at moderate k with much higher SD.
- Milestone unchanged: core_claim_plus (main claim + stringency trade-off + distiller profiles on the scaled synthetic simulation; the empirical IMF application is not reproduced).
