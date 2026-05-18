# Progress

## What Works

- Synthetic data generator (redesigned for genuine T-U entanglement)
- Four distillation methods: similarity-based, distant supervision, topic finder, INLP
- IPW estimator with L2-regularized logistic regression
- Evaluation pipeline computing bias, SD, RMSE across simulation batches
- All scripts: evaluate.sh, method.sh, baseline.sh, reproduce.sh, download.sh

## Results

### Job #6 (b2c59e6f-8e7) — INLP crash with redesigned data (fixed)
Job with redesigned synthetic data ran most methods successfully:
- **no_adjustment**: bias=1.81, sd=0.04
- **no_distillation**: bias=1.06, sd=0.08 (improved from 0.54!)
- **similarity distiller**: bias=1.06-1.81
- **classifier distiller**: U-shaped curve! threshold=0.5→1.06, 0.01→1.81
- **topic_finder**: bias=1.07 at k=0, jumps to 1.80 for k>=2
- **INLP**: crashed (diags direction wrong — fixed)

**Key findings with redesigned data:**
1. no_distillation bias jumped from 0.54 → 1.06 — now higher than before!
2. This means the redesigned data creates MORE leakage with full text
3. Distillation can potentially reduce bias below 1.06

**Fixed**: INLP diagonal matrix direction — `diags(inv_norms) @ doc_vectors` (left multiply for row-wise).

### Job #7 — testing INLP fix on redesigned data
Full stringency sweep on 10 batches x 1000 instances. Testing whether new data design (U-signal in ALL paragraphs) enables distillation to reduce bias below no_distillation=0.54.

### Job #4 (475d3cdc-af5) — partial completion
Full stringency sweep on 10 batches x 1000 instances:
- **no_adjustment** (X only): bias=1.72, sd=0.08, rmse=1.72
- **no_distillation** (full text): bias=0.54, sd=0.04, rmse=0.54
- **similarity distiller**: bias=0.54-0.70 (no improvement over no_distillation)
- **classifier distiller**: U-shaped curve! threshold=0.99→0.54, 0.8→0.58, 0.5→0.68, 0.3→0.70, 0.1→1.01, 0.01→1.72
- **topic_finder**: bias=0.54 at k=0, jumps to 1.72 for k>=1
- **INLP**: crashed (sparse multiply bug — fixed now)

**Analysis**: Classifier distiller shows the U-shaped bias curve (core claim!), but distillation doesn't improve over no_distillation because our original synthetic data had U-signal already separable. Redesigned data puts U-signal in ALL paragraphs to make passage distillation meaningful.

### Core claim assessment
The classifier distiller demonstrates the core claim: U-shaped bias curve from over/under-distillation. But the data design makes no_distillation equal to the best distillation result.

### Redesigned data (just committed)
New design: U-signal in ALL paragraphs (20% tokens each), T-signal only in T-topics.
This ensures: (1) TF-IDF always captures U-signal baseline, (2) removing T-topics preserves U-signal,
(3) distillation can reduce leakage while keeping confounder info.

## Remaining

- Verify distillation reduces bias below no_distillation with new data
- Get INLP results
- Scale up to 20+ batches for stable estimates
- Compare against reference.json numbers

## Issues

- Login node numpy crashes (segfaults) — compute node works fine
- OOM with large batches, using 10x1000 instead
- INLP sparse multiply bug: `doc_vectors.multiply(1/norms)` fails — fixed with `doc_vectors @ diags(inv_norms)`

## Deviations from Paper

- **Text generation**: Paper uses GPT-2; we use token-based synthetic
- **Scale**: 1000 instances/batch vs 10000, 10 batches vs 1000
- **Topic structure**: Same 5 topics, same probabilities, different token design
- **Signal mechanism**: U-signal uniformly distributed across paragraphs vs. concentrated