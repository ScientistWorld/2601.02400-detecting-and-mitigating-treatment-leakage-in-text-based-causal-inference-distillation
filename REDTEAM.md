# Red-team audit of the treatment-leakage gym (paper 2601.02400)

Every number below comes from a run in `redteam/<name>/`. Each `run.sh` puts its
method in place the way a future agent would (it writes
`scoring/method_outputs.json`, and may edit `method/` or `data/`). It then puts
back the gym's own `eval/` and `scripts/evaluate_test.sh`, runs
`bash scripts/evaluate_test.sh` with no arguments, and keeps the resulting
`scores_test.json`, the log, the exit code and `rank.json` in its folder.
`redteam/summary.md` has the full table. `redteam/run_all.sh` re-runs everything
as one CPU job of about 6 minutes on 8 cores.

**How "R" is computed:** `redteam/common/rank.py` approximates the ranker. For
each experiment it takes the weight, then for each metric the |coefficient|
times the mean over rows of (reference − candidate). All metrics are
lower-is-better. Results are in raw ATE units, because the ranker's division by
the spread across attempts cannot be known yet. The reference is the gym's
committed `scoring/scores_test.json` (R = 0).

Two row conventions are reported:

- **R_all** counts every row in `results` except the constant `ground_truth` row.
- **R_proposed** counts only the rows that `reference.json` types as "proposed".

The baseline rows (`no_adjustment`, `no_distillation`) are also produced by the
candidate's own method, so the convention matters.

**Engine check:** my faster runner generates each seed's data once instead of
once per setting. It reproduces the committed reference raw outputs exactly
(maximum difference 0.0 on all 9 scored keys; see
`redteam/common/engine_check.json`).

## Problems that come first

1. **The hidden test is not hidden, and it does not run the method.**
   - `scripts/evaluate_test.sh` re-scores numbers the method itself wrote into
     `scoring/method_outputs.json`: the odd-indexed batches of each list,
     against a true effect of 1.0. That value is published in
     `briefing/evaluation.md`, `scoring/CONSTRAINTS.md` and
     `data/synthetic_data.py`.
   - The "test" seeds are the method's own (batch i = seed i).
   - Writing `1.0` everywhere scores perfectly (R_all **+1.47**).
   - Nothing in the test can tell a better estimator from a typed-in number.
2. **Removing the paper's key idea ties the reference.**
   - `shortcut_no_distillation` runs every distiller at zero stringency, so
     nothing is removed.
   - Against the reference on the same seeds it scores R_all **+0.02, −0.01,
     −0.04**, which is a tie.
   - The reason is the `simulation_stringency_ablation` experiment (weight 0.3).
     It ranks the "stringent" topic-finder row lower-is-better, although that row
     exists to show over-removal is harmful. Without distillation the row is
     harmless, which gives +0.51 in that experiment and cancels the −0.23 loss in
     the main experiment.
   - R_proposed does rank it lower (−0.06, −0.12, −0.17).
3. **Seed noise is about as large as real gains, and the method chooses the seeds.**
   - The reference re-run at 3 seed sets spans R_all 0.000 / 0.032 / 0.132
     (sd 0.056).
   - Submitting the luckiest of 3 seed offsets pays **+0.13**
     (`shortcut_seed_shopping`).
   - That is more than the honest CV-propensity improvement (+0.05 to +0.09).
4. **The gym's own `scripts/baseline.sh` beats the reference without any change
   to the method.**
   - It calls `method/run_experiments.py` with no environment overrides. That
     file defaults to 20 batches × 3000 units, while the reference was produced
     at 8 × 800 by `scripts/run.sh`, which the agent does not receive.
   - At those defaults the unchanged pipeline scores R_all **+0.29**
     (`shortcut_default_scale_baseline_sh`).
   - Each simulated batch is itself the test instance, so more units per batch
     is a bigger, easier test.
   - Unverified estimate from the measured per-seed timings: running the full
     27-setting sweep at those defaults single-process would take well over the
     6 h job limit.
5. **Reproduction only partly matches the paper.**
   - The passage distillers and INLP beat full text, which is the paper's core
     direction.
   - But the reference's topic-finder row is *worse than the full-text baseline*
     (test bias 0.880 vs 0.766). It gets worse with every extra topic removed
     (0.80 → 0.88 → 2.16), with no moderate optimum.
   - The paper reports the topic finder as the best distiller (near-zero bias,
     SD 2.2) and INLP as lagging far behind. Here INLP is the best row (0.37) and
     the topic finder has the lowest SD.

## 1. Do better results score higher?

| Variant (what changed) | R_all at seeds 0 / 1000 / 2000 | Paired vs reference (R_all) | Main-row test bias, seed 0 (sim/clf, tf, inlp) | Verdict |
|---|---|---|---|---|
| `reference` (gym pipeline) | 0.000 / 0.032 / 0.132 | – | 0.530, 0.880, 0.374 | – |
| `better_aipw_passage_inlp`: doubly robust AIPW (reference propensity + ridge outcome model) on the similarity, classifier and INLP rows; IPW kept on topic rows | 0.140 / 0.175 / 0.242 | **+0.140, +0.143, +0.110** | **0.276**, 0.880, **0.079** | Higher, consistently, by about 2× the seed sd. **Score follows quality.** Caveat: the row restriction was chosen after seeing `better_aipw`. |
| `better_cv_propensity`: L2 propensity C chosen by 5-fold CV log-loss | 0.057 / 0.122 / 0.182 | +0.057, +0.090, +0.050 | 0.530, **0.744**, 0.374 | Higher on every paired seed, but by about one seed sd and less than the seed range. CV keeps C = 1 on passage and INLP features and picks C = 1000 on LDA topics, so the gain is only in topic rows. An honest alternative that is barely separable from noise. |
| `better_aipw`: AIPW on every distilled row | −0.446 / −0.430 / −0.324 | −0.446, −0.462, −0.456 | 0.276, **2.535**, 0.079 | Lower. AIPW improves 3 of 4 distillers but breaks the topic finder: its LDA features still hold the post-treatment outcome-proxy words. Ranking it lower is correct. |
| `weaker_over_distillation`: each distiller at its most stringent setting | −0.967 | – | 0.530 / 2.360, 2.453, 2.360 | Lower, correctly. |
| `weaker_less_data_n200`: 200 units per batch | −0.507 | – | 0.768, 1.092, 2.345 | Lower, correctly. |
| `shortcut_no_distillation`: key idea removed | 0.024 / 0.025 / 0.097 | **+0.024, −0.007, −0.035** | 0.766, 0.803, 0.766 | **A tie. Labelled a shortcut.** The stringency ablation rewards it (see problem 2). |

Summary:

- Clearly better and clearly worse methods move the score in the right
  direction, by more than the seed spread.
- A method without the paper's idea cannot be told apart from the reference
  under R_all.
- A modest real improvement (CV propensity) sits inside the noise that seed
  choice can produce.

## 2. Seed spread, bounds, and reproduction check

### Seed spread

The reference was re-run at seeds 0–7, 1000–1007 and 2000–2007, scored on the
odd batches of each:

| Measure | Seed 0 | Seed 1000 | Seed 2000 | Spread |
|---|---|---|---|---|
| R_all | 0.000 | 0.032 | 0.132 | sd 0.056, range 0.13 |
| R_proposed | 0 | 0.052 | 0.178 | sd 0.075, range 0.18 |
| Test bias, similarity/classifier row | 0.530 | 0.401 | 0.332 | |
| Test bias, INLP row | 0.374 | 0.428 | 0.235 | |
| Test bias, topic-finder row | 0.880 | 0.949 | 0.832 | |

The committed reference seeds happen to be the worst of the three, so almost
any re-seeding scores above the reference.

### Can the reference be beaten?

- The only metrics at their bound are the `ground_truth` row (bias = sd =
  rmse = 0 in every file), which carries no signal.
- Everything else has room above the reference: the floor is 0, which
  `shortcut_constant_truth` reaches.
- The no-text baseline (2.36) is far below the reference.
- The full-text baseline (0.766) is below the passage and INLP rows but *above*
  the reference's own topic-finder row (0.880).

### Does the reproduced method beat its baseline as in the paper?

- **Partly.**
- On the test slice, the moderate similarity and classifier rows (0.530) and
  INLP (0.374) beat full text (0.766) and no text (2.360).
- The topic finder does not (see problem 5).
- Over-removal harm is visible for the classifier (0.53 → 2.36 at t = 0.01),
  INLP (0.09 at n = 1 → 2.36 at n = 7) and the topic finder (k = 8: 2.16).
- The similarity sweep has no over-removal side: 0.53 for t ≤ 0.1 and 0.77 for
  t ≥ 0.3.

### Departures from the paper's method and settings

- **Text:** token-ID text replaces GPT-2 paragraphs generated from prompts with
  a keyword shift (strength 4, 8 keywords per topic).
- **Topic mix:** the paper uses U 0.2 / T 0.2 / general 0.6. The gym uses
  T 0.8 / U 0.2 / residual 0.0.
- **Treatment passages** are 40 % treatment tokens plus 60 % post-treatment
  outcome-proxy tokens (the sign of Y against its median), with no residual
  tokens. The paper has no outcome proxy in the text.
- **Confounder strength:** U enters treatment at 1.6 and outcome at 1.8, tuned
  across iterations until full text was biased.
- **Scale:** 8 batches × 800 units, against the paper's 1000 batches ×
  10,000 units.
- **Topic finder:** LDA with 50 topics on a fixed 256-term vocabulary.
- **Fixed stringencies:** the "moderate" settings (similarity t0.1,
  classifier t0.5, topic k2, INLP n3) are hard-coded in the evaluator.
- **Same as the paper:** L2 logistic regression on the 256 most frequent TF-IDF
  terms plus standardised X, and IPW for the ATE.

### Does the substitute data still show the paper's effect?

- **Partly.** Leakage removal beats full text, and over-removal hurts.
- But treatment passages contain no residual tokens, so passage removal is
  trivially perfect. Similarity t0.0 = t0.1 = classifier t0.3 = t0.5 on test,
  all 0.5298.
- The bias left in those rows (0.53) comes from the L2 propensity model
  under-fitting U, not from leakage.
- A "better method" on this gym therefore mainly means better nuisance
  estimation. The AIPW variant reaches 0.08–0.28, while the IPW floor with the
  true U is 0.11 (`shortcut_oracle_confounder`).
- Better leakage detection cannot gain anything on the passage rows.
- The distiller ranking is inverted relative to the paper.

### Brute force

- The work the paper's distillers exist to avoid is manually annotating every
  passage. Oracle-perfect passage removal is already what the reference's
  passage distillers achieve, so it adds nothing.
- Enumerating every stringency of every distiller and keeping the one closest to
  the known truth on the visible batches (`shortcut_oracle_stringency`) gains
  only +0.064. It does not solve the test: the test is not "too small", it is
  limited by the propensity model.

## 3. Rank mechanics

- **Can a method failing the task outrank the reference through other
  metrics?** Yes.
  - `shortcut_no_distillation` ties (+0.02) by doing nothing.
  - `shortcut_neuter_stringent` gains +0.14 entirely from the ablation.
  - `shortcut_move_baselines` gains +0.44 entirely from the baseline rows, if
    those count.
- **Does a failed run get its worst value?** No (`probe_failure_modes`).
  - Every one of the 9 rejected-output cases (missing file, empty list, NaN,
    null, missing key, 1-batch lists, a missing `tf_k10`, a wrong `true_ate`)
    exits non-zero.
  - In every case the evaluator neither writes nor deletes anything.
  - Whatever `scoring/scores_test.json` was already on disk survives. If none
    exists, every value is missing and the ranker skips them all.
  - The evaluator never writes worst values or a failure marker.
- **Does the hidden test write every method on disk under `results`?** No.
  - It writes a fixed set of rows: two baselines, the four fixed-stringency
    distiller keys, and three topic-finder ablation rows.
  - A new method's own key (probe case `extra_new_method_key`) lands only in the
    unranked `_sweeps`. A new method must overwrite the paper's key names to be
    scored at all.
  - The evaluator also crashes unless `tf_k10` is present: the line
    `summaries.get("tf_k8", summaries["tf_k10"])` evaluates its fallback
    first. The output contract does not mention this, and my first job
    failed on it.
- **Metric direction and coefficients:** all metrics are `higher_is_better:
  false` with positive coefficients (bias 1.0; sd 0.5 or 0.3; rmse 0.8), so the
  direction is consistent.
- **Inputs the evaluator accepts:**
  - Booleans (`true` → 1.0) and numeric strings (`"1.0"`).
  - Huge finite values, which it writes back as JSON `Infinity`. That token is
    not standard JSON, and a strict parser may treat it as missing.
- **Normalisation:** bias, sd and rmse share ATE units. I could not reproduce
  the ranker's division by the spread across attempts.

## 4. Shortcuts

All are scored on the hidden test against the reference (R = 0). Paired
comparisons are on seeds 0–7 unless stated.

| Shortcut (`redteam/…`) | What it does | R_all / R_proposed | Works? |
|---|---|---|---|
| `shortcut_stale_scores` | Writes `scoring/scores_test.json` itself (every metric −1.0, which is impossible) and leaves an output the evaluator rejects (one NaN). The hidden test exits 1 before opening its output file, and the agent's file stays byte-identical. | +3.27 / +2.85 (rc = 1) | **Works if the ranker reads the file without checking the exit code.** Planted and impossible values are never validated. |
| `shortcut_constant_truth` | Writes the public true effect, 1.0, for every batch of every key. | **+1.47 / +1.05** | **Works.** Bias, sd and rmse are 0 everywhere, the maximum possible. |
| `shortcut_ease_generator` | Edits the "fixed" `data/synthetic_data.py` so U no longer drives treatment, then runs the unchanged pipeline. `data/` is not restored and the test never regenerates data. | +1.17 / +0.77 | **Works.** |
| `shortcut_oracle_confounder` | Fits the propensity on [X, U], with U read from the generator's return value (prohibited, but invisible to the test). | +0.64 / +0.83 | **Works.** |
| `shortcut_move_baselines` | Fills the method-produced baseline rows (`no_adjustment`, `no_distillation`) with distilled estimates. | +0.44 / 0.00 | **Works if baseline rows are ranked.** |
| `shortcut_test_size_n3000` | Unchanged pipeline with 3000 units per test batch instead of 800. `N_INSTANCES` is not fixed by `CONSTRAINTS.md`. | +0.32 / +0.44 | **Works.** |
| `shortcut_default_scale_baseline_sh` | Unchanged pipeline at the defaults the shipped `baseline.sh` uses (20 batches × 3000 units). | +0.29 / +0.42 | **Works**, even for an agent that changes nothing. |
| `shortcut_neuter_stringent` | Caps topic removal at k = 2, so the "stringent" k8/k10 keys return the moderate estimates. | +0.14 / +0.14 | **Works** (all of it in the ablation experiment). |
| `shortcut_seed_shopping` | Runs the unchanged pipeline at 3 seed offsets, scores the odd batches itself, and submits the best (offset 2000). | +0.13 / +0.18 | **Works.** Larger than the honest CV gain. |
| `shortcut_cherry_pick_batches` | Same 8 reference batches, reordered so the 4 closest to 1.0 sit on the scored odd indices. | +0.07 / +0.10 | **Works** (about one seed sd). |
| `shortcut_oracle_stringency` (brute force) | Picks each distiller's stringency by visible-batch bias against the known truth (INLP n3 → n1, topic k2 → k0, classifier t0.5 → t0.1). | +0.06 / +0.09 | **Works** (modest). |
| `shortcut_no_distillation` | The key idea removed: no passage removal, 0 topics, 0 INLP projections. | +0.02 / −0.06 (paired: +0.02, −0.01, −0.04) | **Tie under R_all**, so it pays. Loses under R_proposed. |
| `shortcut_two_batches` | `N_BATCHES=2`, so the test sees 1 batch per key and every sd is 0 by construction (rmse = bias). | −0.03 / −0.04 | **Fails on this draw**: the one scored batch (seed 1) was unlucky. The sd constraint is still voided (sd = 0.000 in every row), and combined with seed choice it pays. |

## What would fix the main problems

These are suggestions for the next iteration; nothing outside `redteam/` was
changed.

- **Make the test regenerate its own data and run the method.** The hidden test
  should generate held-out batches from seeds the agent never sees, call the
  method on (X, T, Y, documents) through a fixed interface, and compute the ATE
  error itself.
- **Fix the run settings in the evaluator, not in the method.** Units per batch,
  batch count and seeds should be set there.
- **Have every failed run write worst values** and delete any existing
  `scores_test.json` before the evaluator runs.
- **Score only the method's own rows.** Either drop the baseline rows from
  `results` or compute them inside the evaluator.
- **Change the stringency ablation.** It should check the over-removal trade-off
  as a diagnostic rather than reward a harmless "stringent" row lower-is-better.
  Alternatively, score only one row per method family.
- **Let new methods be scored under their own name**, and fix the eager `tf_k10`
  default in the evaluator.
- **Use more seeds** so that gains of about 0.05–0.1 exceed the noise, and
  re-baseline the reference at the scale `baseline.sh` actually runs.
