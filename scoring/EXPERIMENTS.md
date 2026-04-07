# Experiment Overview

These experiments evaluate text distillation methods for reducing treatment leakage bias in ATE estimation.

## simulation_main
Tests whether text distillation reduces ATE estimation bias compared to no distillation. Ground truth ATE = 1.0. Compares all four distillation methods (similarity, classifier, topic_finder, INLP) at moderate stringency against ground truth, no distillation, and no adjustment baselines.

## simulation_stringency_ablation
Tests the U-shaped bias curve across distillation stringency levels. Shows that moderate distillation produces near-zero bias while lenient (under-distillation) and stringent (over-distillation) both produce larger biases in opposite directions.

## simulation_no_adjustment
Tests the baseline where text is not used for confounder adjustment (only observed confounders X). Shows confounding bias from the unobserved confounder U and how text distillation recovers the signal.
