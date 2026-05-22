# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-22 16:20] - method_runs
- Existing reproduction code implements the paper's four distillers and IPW simulation pipeline.
- Repackaged the workflow so `method/` emits raw ATE artifacts and `eval/` scores them without importing from `method/`.
- Submitting a CPU smoke job to verify the new end-to-end scripts in the compute container.

### [2026-05-22 16:45] - method_runs
- Audit found the distant-supervision distiller was not following the paper's tail-detector construction.
- Fixed passage scoring with cross-fitted document classifiers and corrected tail labels so both probability tails are positive examples.
- Fixed the synthetic outcome model so the true ATE is 1.0, and removed oracle stringency selection from evaluation.
- Resubmitting a CPU smoke job before restoring `core_claim`.
