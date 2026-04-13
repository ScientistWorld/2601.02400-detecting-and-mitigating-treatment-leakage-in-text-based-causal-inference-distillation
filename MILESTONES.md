# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-13] - method_runs
- Pipeline executes end-to-end. First job: no_adjustment bias=1.72, no_distillation bias=0.54 (10x1000)
- Fixed SimilarityBasedDistiller crash (numpy matrix vs array)
- Fixed TopicFinderDistiller: 50 SVD dims (was 10)
- Fixed INLPDistiller: proper matrix dimensions
- Resubmitting to get full distillation results across all methods
- Completed at milestone `none`.
