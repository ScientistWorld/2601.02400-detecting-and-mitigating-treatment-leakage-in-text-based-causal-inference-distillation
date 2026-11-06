# Detecting and Mitigating Treatment Leakage in Text-Based Causal Inference: Distillation and Sensitivity Analysis

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2601.02400"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2601.02400-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2601.02400](https://arxiv.org/abs/2601.02400) |
|:---|:---|
| **Domain** | Causal Inference / NLP |
| **TL;DR** | When text documents are used as proxies for unobserved confounders in causal inference, the text may also contain treatment signals, causing post-treatment bias. This paper proposes four text distillation methods to remove treatment-predictive content and a sensitivity analysis framework to find the optimal trade-off. |

## Summary

Text-based causal inference uses unstructured text documents as proxies for unobserved confounders. A critical but underappreciated problem is **treatment leakage**: the text may contain information about the treatment itself, not just the confounder. Since language can reference planned or future actions, this leakage can occur even when documents are written before treatment assignment. The paper formalizes treatment leakage in a causal DAG framework, proposes four text distillation methods (similarity-based passage removal, distant supervision classification, topic removal, and iterative nullspace projection), and validates them on synthetic data with known ground truth. All methods expose a bias-variance trade-off: moderate distillation reduces leakage bias, while overly aggressive distillation removes confounder information, increasing variance and confounding bias.

## Problem

Text documents are often used as proxies for unobserved confounders in causal
inference. The benchmark problem is to use documents that contain useful
confounder information while avoiding bias from document content that is
directly informative about treatment status or post-treatment response.

Given observed covariates, a binary treatment, an outcome, and a document for
each unit, produce causal effect estimates that are close to the known ground
truth in a simulation where both confounding information and treatment-related
information are present in the text.

## The paper's method

The paper proposes **text distillation** as a method to separate treatment-predictive content from confounder-predictive content within text documents used as causal inference proxies. It introduces four automatic/semi-automatic distillation methods and a sensitivity analysis framework for evaluating leakage at different stringency levels.

## Key results of the paper

- Moderate distillation (removing ~40-60% of treatment-predictive content) produces ATE estimates closest to the true value, with near-zero bias in simulations
- Topic-based distillation reduces bias most effectively but has higher variance (SD ~2.2) compared to passage-level methods (SD ~0.5)
- Passage-level distillers (similarity and classifier) achieve similar bias reduction with lower variance
- INLP (iterative nullspace projection) lags behind other methods in bias reduction
- The bias-variance trade-off is consistent: too little distillation leaves leakage, too much removes confounder information

## Run it

```bash
pip install sciworld
sw research 2601.02400 --mode innovate --agent claude-code
sw evaluate 2601.02400
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

