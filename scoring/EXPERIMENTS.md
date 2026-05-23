# Experiment Overview

These experiments evaluate text distillation methods for reducing treatment leakage bias in ATE estimation.

## simulation_main
Tests whether text distillation reduces ATE estimation bias compared to no distillation. Ground truth ATE = 1.0. Compares all four distillation methods (similarity, classifier, topic_finder, INLP) at moderate stringency against ground truth, no distillation, and no adjustment baselines.

## simulation_stringency_ablation
Tests the effect of distillation stringency. The key requirement is that overly aggressive removal becomes harmful because it removes useful confounder signal, even when moderate settings reduce leakage bias.

## simulation_no_adjustment
Tests the baseline where text is not used for confounder adjustment (only observed confounders X). Shows confounding bias from the unobserved confounder U and how text distillation recovers the signal.

## _sweeps
Records the full set of evaluated stringency settings for each distillation family. This is included for diagnosis and follow-up optimization: useful settings should reduce bias relative to full-text adjustment, while overly aggressive settings should move back toward the high-bias no-text baseline.
