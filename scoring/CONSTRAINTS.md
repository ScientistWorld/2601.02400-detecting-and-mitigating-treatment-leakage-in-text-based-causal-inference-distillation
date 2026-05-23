# Scientist Constraints

## Fixed Data

The benchmark data generator in `data/synthetic_data.py` is part of the problem
definition and must remain fixed for comparable scores.

Current benchmark constants:

- True effect: `1.0`.
- Observed covariates: three Gaussian covariates.
- Hidden confounder: binary values `-1` and `+1`.
- Default documents: 20 paragraphs with 50 tokens per paragraph.
- Default topic allocation: treatment-leakage and confounder passages are both
  present by construction.
- Reproducibility: methods must not cherry-pick seeds or tune the generator per
  result key.

The token-based synthetic data is a documented scale substitute for the paper's
larger generated-text simulation. It keeps the same benchmark phenomenon:
documents contain both useful confounder information and harmful
treatment-related information.

## Fixed Evaluation

- Methods must write `scoring/method_outputs.json` with the documented `ates`
  mapping.
- `eval/` and `scripts/evaluate*.sh` are the only scoring path.
- Evaluation code must not import from `method/` or regenerate method outputs.
- Scores are bias, SD, and RMSE against the known true effect.

## Prohibited Shortcuts

Scientists may not:

- Use unobserved confounder values, hidden topic labels, paragraph-type labels,
  or true counterfactual outcomes as method inputs.
- Change the data generator, true effect, treatment equation, outcome equation,
  or token allocation to make the problem easier.
- Hide unfavorable sweep settings that are required by the output contract.
- Reference `/home/user/shared` or other machine-local caches from committed
  code.
