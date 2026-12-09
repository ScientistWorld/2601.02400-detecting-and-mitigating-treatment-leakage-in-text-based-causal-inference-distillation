# Experiment Overview

Both experiments ask one question: can a method use documents as a proxy for
an unobserved confounder without being misled by the treatment-related content
in the same documents?

- The evaluator generates the studies, runs the method on them, and scores
  the ATE estimates against the true effects. In the hidden test, the studies
  and their true effects stay secret.
- Each experiment has 16 studies, each with its own effect size and
  confounding. Every study is observed through 4 independent replicate
  datasets.
- Scored: bias (systematic error within a study), sd (instability across
  replicates) and rmse (overall error). All are lower-is-better.

## simulation_main (weight 0.6)

**Purpose.** Measures how well a method recovers the effect in the original
study's simulation design.

**Setting.**
- Every document has 20 paragraphs.
- About a fifth of the paragraphs are about the hidden confounder, about a
  fifth reflect the unit's treatment status, and the rest is background.
- Treatment-related and confounder-related wording is strong.
- 2000 units per dataset.

**What the evaluator's fixed baselines establish.**
- Adjusting for covariates only leaves large confounding bias (hidden bias
  about 2.1).
- Adjusting for all of the text removes part of that bias but adds
  post-treatment bias (about 1.4).
- The reference sits well below both (0.61).
- The oracle that sees the true confounder reaches about 0.03, so there is
  substantial headroom.

## simulation_heterogeneous_leakage (weight 0.4)

**Purpose.** Tests whether a method still works when the leakage regime is not
known in advance.

**Setting.** Per study, these vary:
- how often paragraphs reflect the treatment, from none to about 40%;
- how strongly treatment-related wording shows;
- how often, and how strongly, the confounder shows in the text.

Datasets are smaller: 1000 units.

**What it establishes.**
- A method that is tuned to one leakage strength under-handles leakage in
  some studies and over-handles it in others.
- On the hidden studies the reference is only slightly better than adjusting
  for all text (bias 1.08 against 1.13). On the visible studies the gap is
  clear (0.79 against 1.23). This is the experiment with the most room for
  better methods.

## Reported but not ranked

- `_baselines`: the evaluator's own no-text and full-text estimates.
- `_reference_points`: the oracle that sees the confounder.
- `_estimators`: any extra estimates a method reports per batch, for example
  a sweep over its own settings. These show where a method under-handles or
  over-handles leakage, but they are never scored.
