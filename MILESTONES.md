# Reproduction Milestones

**Current: method_runs**

## Progress Log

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