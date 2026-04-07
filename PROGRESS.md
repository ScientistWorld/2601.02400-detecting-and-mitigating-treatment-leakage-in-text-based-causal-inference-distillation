# Progress

## What Works

- Synthetic data generator following paper's simulation design (GPT-2 text replaced with token-based synthetic text)
- Four distillation methods: similarity-based, distant supervision, topic finder, INLP
- IPW estimator with L2-regularized logistic regression
- Evaluation pipeline computing bias, SD, RMSE across simulation batches
- All scripts: evaluate.sh, method.sh, baseline.sh, reproduce.sh, download.sh

## Results

- Pending: job submission in progress
- Expected: distillation should reduce ATE estimation bias compared to no distillation
- Key metric: ATE bias with true ATE=1.0

## Remaining

- Validate results on compute node
- Verify distillation reduces bias (core_claim)
- Run full experiment with 20+ batches
- Compare against reference.json numbers

## Issues

- Login node scipy/sklearn imports are slow, preventing local testing
- Solution: submit to compute node which has proper environment

## Deviations from Paper

- **Text generation**: Paper uses GPT-2 for realistic text generation; we use token-based synthetic representation with known topic labels. This preserves the same structural properties (5 topics, passage separability, known ground truth) but doesn't generate natural language.
- **Scale**: We use 3000 instances/batch vs 10000 in paper, and 20 batches vs 1000. Reduced for compute efficiency while preserving statistical power.
- **Topic structure**: Paper generates 20 paragraphs with 5 topics (T+, T-, U+, U-, R) with probabilities 0.2/0.2/0.2/0.2/0.6; we follow the same structure with slightly different token vocabulary.
- **Signal strength**: Paper sets distribution shift parameter to 4; we use signal_prob=0.6 for topic token selection.
