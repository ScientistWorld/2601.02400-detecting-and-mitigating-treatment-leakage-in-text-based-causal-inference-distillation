# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-22 16:20] - method_runs
- Existing reproduction code implements the paper's four distillers and IPW simulation pipeline.
- Repackaged the workflow so `method/` emits raw ATE artifacts and `eval/` scores them without importing from `method/`.
- Submitting a CPU smoke job to verify the new end-to-end scripts in the compute container.
