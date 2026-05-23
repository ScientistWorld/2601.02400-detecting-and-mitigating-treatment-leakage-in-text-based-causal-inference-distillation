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
