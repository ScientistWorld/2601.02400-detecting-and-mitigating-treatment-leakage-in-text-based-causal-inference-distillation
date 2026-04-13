# Progress

## What Works

- Synthetic data generator following paper's simulation design
- Four distillation methods: similarity-based, distant supervision, topic finder, INLP
- IPW estimator with L2-regularized logistic regression
- Evaluation pipeline computing bias, SD, RMSE across simulation batches
- All scripts: evaluate.sh, method.sh, baseline.sh, reproduce.sh, download.sh

## Results

### Job #2 (exit=1, crashed at similarity distiller)
- no_adjustment (X only): bias=1.7206, sd=0.0839, rmse=1.7226
- no_distillation (full text): bias=0.5363, sd=0.0390, rmse=0.5377
- Similarity distiller crashed (fixed now)
- These results confirm the core claim: full text has LESS bias (0.54) than no text (1.72)
  because the text captures U information despite treatment leakage

### Previous runs (broken TopicFinder)
- TopicFinder produced bias=2.85 (worse than no text) — broken SVD dimensions
- Fixed to use 50 SVD dims instead of 10

## Remaining

- Fix SimilarityBasedDistiller crash (numpy matrix vs array — DONE)
- Get full distillation results across all methods
- Verify distillation reduces bias beyond no_distillation
- Run 20 batches for stable estimates
- Compare against reference.json numbers

## Issues

- Login node numpy crashes (segfaults) — compute node works fine
- OOM with 20x3000, using 10x1000 instead

## Deviations from Paper

- **Text generation**: Paper uses GPT-2; we use token-based synthetic representation
- **Scale**: 1000 instances/batch vs 10000, 10 batches vs 1000
- **Topic structure**: Same 5 topics, same probabilities
- **Signal strength**: Different mechanism but similar effect
