# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper proposes **text distillation** as a method to separate treatment-predictive content from confounder-predictive content within text documents used as causal inference proxies. It introduces four automatic/semi-automatic distillation methods and a sensitivity analysis framework for evaluating leakage at different stringency levels.

## Approach

### Core Idea
A text distiller φ(W) takes a document W as input and produces a representation φ(W) that:
1. Removes or neutralizes treatment-related information (W_T)
2. Preserves confounder-related information (W_U)

The distiller has a **stringency hyperparameter** controlling how aggressively to remove treatment-predictive content. Stringency is the key lever for the bias-variance trade-off.

### Four Distillation Methods

1. **Similarity-based passage removal**: Given treatment exemplar documents, compute cosine similarity between each passage and the treatment corpus. Remove passages above a similarity threshold b.

2. **Distant supervision passage classifier**: Train a document-level classifier predicting T from text features. Use it to score passages. Train a "tail detector" on passages with extreme predicted probabilities. Remove passages flagged as treatment-related above threshold b.

3. **Salient feature removal (Topic Finder)**: Compute topic representations (LDA or TF-IDF). Rank topics by ANOVA F-statistic association with T. Remove the top K most treatment-associated topics.

4. **Iterative Nullspace Projection (INLP)**: Train a linear classifier predicting T from text features. Project features onto the subspace orthogonal to the classifier's decision boundary. Repeat N iterations for iterative refinement.

### Causal Estimation
After distillation, apply IPW with L2-regularized logistic regression:
- Propensity: P(T=1 | X, φ(W))
- ATE: standard IPW weighted difference

## Main Claims

1. **Primary**: Moderate distillation optimally balances bias reduction vs. confounder retention. Too little leaves treatment leakage (post-treatment bias); too much removes confounder information (confounding bias).
2. **Secondary**: Text distillation methods reduce ATE estimation bias compared to no distillation, when treatment leakage exists.
3. **Secondary**: Different distillers have different bias-variance trade-off profiles; topic-based methods reduce bias most but increase variance.
4. **Secondary**: The optimal distillation stringency is unknown a priori, so sensitivity analysis across stringency levels is essential.
