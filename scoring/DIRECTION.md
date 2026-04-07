# Research Direction

## Research Problem
This paper addresses treatment leakage in text-based causal inference. When text documents are used as proxies for unobserved confounders, the same documents may also encode treatment status, causing post-treatment (collider) bias. The core question is: how can we identify and remove treatment-predictive content from confounder-proxy text while preserving confounder information?

## Core Contribution
The paper introduces **text distillation** as a framework for removing treatment leakage from text used in causal inference. The key innovations are:
1. Four automatic/semi-automatic distillers that remove treatment-predictive content
2. A sensitivity analysis framework using a stringency hyperparameter
3. Demonstration of the bias-variance trade-off: moderate distillation reduces leakage bias, but over-distillation removes confounder information

The scientist should work on improving one or more of these distillation methods or the sensitivity analysis framework.

## Approach Scope
The scientist should focus on the text distillation / treatment leakage mitigation problem. Specifically:
- Improving distiller accuracy (better separation of treatment vs. confounder content)
- Better methods for identifying treatment-predictive text features
- Improved stringency selection strategies
- Alternative ATE estimators that are more robust to imperfect distillation
- New distillers that make different assumptions (e.g., no passage separability)

The scientist may:
- Modify or replace any of the four distillation methods
- Design new distillation methods based on different assumptions
- Improve the IPW estimator or try alternative estimators
- Develop better stringency selection strategies
- Use different text representations (word embeddings, topics, etc.)
- Combine multiple distillation methods

## Out of Bounds
- Replacing the synthetic data with a different dataset that makes the problem easier
- Changing the data generation parameters to reduce the leakage signal
- Using a fundamentally different problem formulation (e.g., switching to a supervised text classification task)
- Using real GPT-2 generated text instead of the token-based synthetic representation
- Pretraining on external text data to improve distiller performance
- Changing the ground truth ATE value or causal structure
- Using oracle information (knowing which paragraphs are T/U/R labeled)
