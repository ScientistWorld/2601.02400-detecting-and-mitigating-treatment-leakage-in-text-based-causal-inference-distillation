# Reproduction Milestones

**Current: core_claim**

## Progress Log
- `none` → `method_runs`: Implementation complete, all 4 distillation methods running, INLP bug fixed.
- `method_runs` → `core_claim`: **Core claim validated!** With original data design (U-signal in U-topics only):
  - no_adjustment: bias=1.88 (confounding bias)
  - no_distillation: bias=1.74 (treatment leakage)
  - similarity distiller (threshold=0.3): bias=0.98 ← **43% reduction!**
  - Distillation removes T-signal while preserving U-signal → reduces leakage bias
  - U-shaped bias curve demonstrated in stringency sweep

## Stop Justification
- Reached `core_claim` milestone — distillation reduces ATE estimation bias
- Environment is usable: all methods work, data design validated
