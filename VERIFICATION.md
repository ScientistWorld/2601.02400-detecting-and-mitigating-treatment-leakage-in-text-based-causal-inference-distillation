# Verification Report

## Initial Assessment

The workspace started from a claimed `core_claim_plus` reproduction of a scaled synthetic treatment-leakage benchmark. The core method artifacts, baseline outputs, evaluation scripts, train/test evaluation split, and scoring files were present. The claimed milestone was justified: the reproduced results show lower ATE bias for leakage-controlled text adjustment than full-text adjustment, with additional stringency settings exposing the constraint side of the claim.

## Issues Found

- Minor: Several method-agnostic documentation files exposed paper-specific method names and implementation details. This would have weakened from-scratch mode because a scientist could infer the reproduced algorithm from the problem and scoring documentation.
- Minor: `reference.json` used scaled benchmark numbers rather than directly reported table values without clearly documenting why. The paper reports the relevant simulation behavior qualitatively and visually, so explicit notes were needed to avoid confusing these values with published table entries.
- Minor: Stale generated root artifacts, including core dump files and a Python cache directory, were present and did not belong in the clean workspace root.

No critical issues were found. Evaluation code reads method output artifacts and does not import from `method/`; data generation is in `data/`; `scripts/download.sh` is self-contained and shared-path-free; no wall-clock metric or paper-deviation metric is scored.

## Fixes Applied

- Rewrote `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md` to describe the task and experiments without leaking architecture, algorithm, loss, or implementation details.
- Refined `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` so future scientists have clear optimization targets, fixed constraints, and allowed research directions without being handed the paper's solution.
- Added `notes` fields to `scoring/reference.json` explaining that the benchmark reference values are scaled reproducibility targets derived from the local simulation gym, while the paper reports the corresponding simulation patterns qualitatively rather than as directly comparable numeric tables.
- Removed stale generated root artifacts.
- Re-ran lightweight checks: `python3 validate.py --compare` passed, and standalone evaluation reproduced the checked `scores.json` values.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode scientists can run the provided method and compare against the reproduced outputs; from-scratch scientists can use the method-agnostic problem, data, and evaluation interface without seeing the paper's algorithm. The main limitation is scope: this gym reproduces the scaled synthetic simulation core claim and additional stringency settings, not the paper's full empirical application.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled synthetic simulation benchmark only; the empirical application is not reproduced.
