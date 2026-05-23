# Experiment Overview

These experiments evaluate whether a method can use text as a confounder proxy
without being misled by treatment-related content in the same documents.

## simulation_main

Headline comparison across the primary baselines and candidate outputs. This
experiment asks whether leakage-aware use of text reduces causal-effect bias
while keeping estimates stable.

## simulation_stringency_ablation

Checks the trade-off created by changing how aggressively treatment-related
information is suppressed. A useful benchmark should show that too little
handling leaves leakage, while too much handling can discard useful confounder
information.

## simulation_no_adjustment

Compares no-text adjustment, full-text adjustment, and a leakage-handled text
result. This establishes that the text carries useful confounder signal and
that handling leakage improves the reproduced setting.

## _sweeps

Diagnostic metadata for the full setting sweep. These entries are not scored by
the reference file, but they help future agents inspect where a method is
under-handling or over-handling leakage.
