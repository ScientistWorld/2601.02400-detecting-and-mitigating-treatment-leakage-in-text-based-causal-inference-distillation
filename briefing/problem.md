# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

When text documents are used as proxies for unobserved confounders in causal inference, how can we ensure the text does not also encode treatment status (treatment leakage)? If treatment information leaks into the confounder proxy text, standard causal estimation methods will produce biased results due to post-treatment bias. The core challenge is: given a document W that contains information about both an unobserved confounder U and the treatment T, how do we separate U-related content from T-related content so W can safely serve as a confounder proxy?

## Why It Matters

Text-based causal inference is increasingly used in social science, public policy, and medicine. Researchers use documents (policy texts, medical records, news articles) to measure unobserved confounders. But documents often describe both why a treatment was chosen and the context — if the document also describes the treatment itself, using it as a confounder proxy creates collider bias. This bias can invert or distort estimated causal effects, leading to incorrect policy or medical conclusions.

## Success Criteria

A successful solution must:
1. Identify treatment-related content within documents that are meant to serve as confounder proxies
2. Remove or neutralize treatment-predictive text while preserving confounder information
3. Produce ATE estimates with lower bias than using undiluted text (as measured by RMSE vs. ground truth)
4. Demonstrate a bias-variance trade-off: too much removal over-distills and increases variance; too little leaves leakage and increases bias
5. Work across different stringency levels so researchers can conduct sensitivity analysis
