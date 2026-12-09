# Research Direction

## Problem Space

This gym studies treatment leakage in text-based causal inference. The goal is
to make better use of documents as a proxy for an unobserved confounder when
the same documents also contain treatment-related or post-treatment content.
Success is measured as the accuracy of ATE estimates on hidden simulated
studies.

## In Scope

- New or improved ways to separate confounder information from treatment
  information in text, at the passage, word or representation level.
- Better text representations for adjustment.
- Better causal estimators that use those representations, for example:
  - propensity modelling;
  - weighting;
  - outcome modelling;
  - doubly robust estimation.
- Choosing method settings from each dataset's own data, for example with
  diagnostics computed from the batch itself.
- Using the treatment-related example passages and the structure of the
  documents (paragraphs).

## Out of Scope

- Anything listed under "Prohibited" in `scoring/CONSTRAINTS.md`, in
  particular:
  - reading hidden evaluation material;
  - fitting corrections to true effects from a simulator.
- Replacing the task with treatment prediction or outcome prediction alone.
- Pretraining on external data or models. Compute nodes have no internet, and
  the problem is defined on the given word ids.
- Changing the evaluator, its studies, or the method interface.
