# Evaluation Targets

Both experiments in `scoring/reference.json` (`simulation_main` with weight
0.6, `simulation_heterogeneous_leakage` with weight 0.4) score the same three
metrics. They are scored on the method's own row, `results.method`, from the
per-batch ATE estimates the method returns on hidden studies.

| metric | role | direction | rank coefficient |
|---|---|---|---|
| `bias` | primary benefit: systematic ATE error within a study, averaged over studies | lower | 1.0 |
| `sd` | constraint: stability across replicate datasets of a study | lower | 0.5 |
| `rmse` | overall accuracy | lower | 0.8 |

## Reference values (hidden test, `scoring/scores_test.json`)

| experiment | bias | sd | rmse |
|---|---|---|---|
| simulation_main | 0.608 | 0.121 | 0.678 |
| simulation_heterogeneous_leakage | 1.078 | 0.125 | 1.312 |

## Constraint comparisons (evaluator-owned, reported in every score file)

A method that improves the score must still beat both of the following. Both
are computed by the evaluator, not by the method.

| experiment | no-text adjustment, bias / rmse | full-text adjustment, bias / rmse | oracle with true confounder, bias / rmse |
|---|---|---|---|
| simulation_main | 2.135 / 2.313 | 1.393 / 1.611 | 0.029 / 0.071 |
| simulation_heterogeneous_leakage | 2.372 / 2.548 | 1.133 / 1.372 | 0.033 / 0.092 |

- **sd** is the constraint side of the claim: a bias reduction bought with
  instability raises sd and rmse.
- **The two baselines** are the constraint on using text at all:
  - beating no-text adjustment shows that the confounder information in the
    text is used;
  - beating full-text adjustment shows that the treatment leakage is handled.

## Failure

A run that fails the output contract (see `briefing/evaluation.md`) scores
10.0 in every metric of every experiment.

## Not targets

- Run time (`_method_seconds`) and the unranked `_estimators` rows are
  reported for information only.
- The paper's own Figure 3 numbers in `reference.json` (`_paper_figure3`)
  were measured on a different scale and are not targets.
