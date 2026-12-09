# Overview

- **Paper ID:** 2601.02400
- **Title:** Detecting and Mitigating Treatment Leakage in Text-Based Causal Inference: Distillation and Sensitivity Analysis
- **Domain:** Causal Inference / NLP
- **TL;DR:** When text documents are used as proxies for unobserved confounders in causal inference, the text may also contain treatment signals, causing post-treatment bias. This paper proposes four text distillation methods to remove treatment-predictive content and a sensitivity analysis framework to find the optimal trade-off.

## Short Summary

Text-based causal inference uses unstructured text documents as proxies for unobserved confounders. A critical but underappreciated problem is **treatment leakage**: the text may contain information about the treatment itself, not just the confounder. Since language can reference planned or future actions, this leakage can occur even when documents are written before treatment assignment. The paper formalizes treatment leakage in a causal DAG framework, proposes four text distillation methods (similarity-based passage removal, distant supervision classification, topic removal, and iterative nullspace projection), and validates them on synthetic data with known ground truth. All methods expose a bias-variance trade-off: moderate distillation reduces leakage bias, while overly aggressive distillation removes confounder information, increasing variance and confounding bias.

## Key Results

- Moderate distillation produces ATE estimates closer to the true value than lax or stringent distillation (the paper's Figure 3); the moderate topic finder reaches near-zero bias in the paper's simulation
- Topic-based distillation reduces bias most effectively but has higher variance (SD ~2.2) compared to passage-level methods (SD ~0.5)
- Passage-level distillers (similarity and classifier) achieve similar bias reduction with lower variance
- INLP (iterative nullspace projection) lags behind other methods in bias reduction
- The bias-variance trade-off is consistent: too little distillation leaves leakage, too much removes confounder information

## This gym

Synthetic reproduction of the paper's simulation (Algorithm 1, Section 5.1) with a Zipfian unigram language model in place of GPT-2. A hidden test runs the method on secret simulated studies and scores ATE bias, sd and rmse; see `briefing/evaluation.md` and `HARDENING.md`.
