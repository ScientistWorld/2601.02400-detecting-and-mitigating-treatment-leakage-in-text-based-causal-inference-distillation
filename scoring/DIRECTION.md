# Research Direction

## Problem Space

This gym studies treatment leakage in text-based causal inference. The allowed
research direction is to improve how text can be used as a proxy for unobserved
confounding when the same documents may also contain treatment-related or
post-treatment information.

## In Scope

Future scientists may:

- Build new leakage-handling methods or improve existing ones.
- Use different text representations or causal estimators.
- Develop better setting-selection or sensitivity-analysis strategies.
- Combine multiple signals, as long as the method does not use oracle labels
  unavailable to a real researcher.

## Out of Scope

Future scientists may not:

- Change the fixed benchmark data generator or cherry-pick seeds.
- Use hidden topic labels, unobserved confounder values, or paragraph-type
  annotations as method inputs.
- Replace the task with ordinary treatment prediction or outcome prediction.
- Pretrain or tune on external data in a way that changes the benchmark
  resource assumptions.
- Modify `eval/` to make a method look better; improvements must be reflected
  through the standard method output artifact.
