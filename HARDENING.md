# Hardening report: iteration 11

## Where the numbers come from

**After hardening.** Every number comes from job `dd1f7bce-dc9`
(`scripts/run.sh`, CPU only, 8 cores, about 33 minutes):

- `redteam/after_hardening/results/`;
- the tables in `summary_test.md` and `summary_train.md`;
- `calibration_breakdown.json`.

Each variant was swapped into `scripts/method.sh` and scored by the gym's own
`bash scripts/evaluate_test.sh` with no arguments
(`redteam/after_hardening/run_variant.sh`).

**Before hardening.** These numbers are from `REDTEAM.md` (iteration 10).

**Rank.** R is computed in raw ATE units:
R = Σ_experiment weight × Σ_metric |coefficient| × (reference − candidate),
so positive means better than the reference.

**Paired SE.** Every variant sees the same hidden batches. The paired SE
bootstraps the 16 studies of each experiment jointly for the variant and the
reference, using the stored per-batch error matrices.

## What was rebuilt

REDTEAM's first finding was that the hidden test did not run the method. It
re-scored numbers the method had written, against a published true effect of
1.0. Patching that design was not enough, so the scoring side was rebuilt:

1. **The hidden test runs the method on secret studies.** `eval/test/evaluate.py`:
   - generates 2 experiments × 16 studies × 4 replicate batches. It uses its
     own simulator copy (`eval/test/simulator.py`) and a secret key
     (`eval/test/test_key.txt`).
   - writes only the observable fields, under random batch ids, to a
     temporary input folder.
   - calls `bash scripts/method.sh INPUT_DIR OUTPUT_JSON` and recomputes bias,
     sd and rmse from the returned per-batch estimates.
   - keeps the true effects in memory only.
   - deletes the key file while the method runs and rewrites it afterwards.
2. **Every study has its own secret effect size**, τ ~ U(−1.5, 3.5), with
   per-replicate jitter (sd 0.5). Confounding strength and sign also vary per
   study. No constant can score well.
3. **Everything on the scoring side is owned by the evaluator:**
   - studies, seeds and sizes (2000 units in the main experiment, 1000 in the
     heterogeneous one);
   - the error cap (±10);
   - the no-text and full-text baselines, plus the oracle that sees the
     confounder.

   Baselines are written under `_baselines` and `_reference_points`. They are
   never ranked.
4. **One ranked row per experiment** (`results.method`). Any other estimates
   a method reports go to the unranked `_estimators`. The stringency-ablation
   experiment, which rewarded a harmless "stringent" row (REDTEAM problem 2),
   was removed. The no-adjustment experiment was folded into the evaluator's
   own baselines.
5. **Any failure scores 10.0 in every scored metric of every experiment.**
   Failures are a non-zero exit, a missing or unreadable output, a missing
   batch, or a non-numeric or non-finite estimate. Before anything runs, the
   evaluator deletes the old score file and writes a provisional failure
   file. Evaluator errors also leave worst values.
6. **The visible studies use separate code.** `eval/train/evaluate.py` uses
   the public generator in `data/` and a public seed. It shares no code with
   `eval/test/`, and neither imports `method/`.
7. **The generator was restored to the paper's Algorithm 1 design.**
   REDTEAM listed the departures:

   | | before | now (the paper's §5.1.2 settings) |
   |---|---|---|
   | topic mix | T 0.8 / U 0.2 / residual 0 | U 0.2 / T 0.2 / general 0.6 |
   | treatment passages | 60 % outcome-proxy tokens | no outcome proxy |
   | keyword shift | – | exp(4) on 8 keywords per topic |
   | prompts | – | 4 per topic, with a country slot |
   | paragraphs per document | – | K = 20 |

   - The language model is a Zipfian unigram model, a documented substitute
     for GPT-2.
   - Paragraph length is randomised, so length does not reveal the topic.
8. **The method was rebuilt around the paper's algorithms** (`method/`):
   - all four distillers, each with the paper's stringency sweep: similarity
     b, classifier b, topic finder k ∈ {0..16}, INLP n ∈ {1..7};
   - the paper's estimator: L2 logistic propensity (C = 1) on standardised X
     plus the top-256 TF-IDF terms, then Horvitz-Thompson IPW.

   The ranked estimate is the similarity distiller at moderate stringency
   (b = 0.15). The other 24 settings are reported as unranked diagnostics.
9. **Weights.** Before: 0.5 main, 0.3 ablation, 0.2 no-adjustment. Now: 0.6
   main, 0.4 heterogeneous. The ablation and no-adjustment experiments no
   longer exist. Main has the larger weight because it is the paper's design.
   The heterogeneous-leakage experiment (per-study treatment-passage rate,
   leakage strength and confounder-text strength; 1000 units) tests whether a
   method generalises. It is also where most of the headroom is. Metric
   coefficients are unchanged (bias 1.0, sd 0.5, rmse 0.8).

The paper's reported results are untouched. They sit under
`reference.json → simulation_main._paper_figure3`.

## 1. Do better results now score higher?

Yes. Every better variant beats the reference by several paired SEs. Every
weaker variant loses.

| variant | before (REDTEAM, R_all, paired) | after: main bias / sd / rmse | after: heterogeneous bias / sd / rmse | after: R ± paired SE |
|---|---|---|---|---|
| reference (similarity b = 0.15 + IPW) | 0 | 0.608 / 0.121 / 0.678 | 1.078 / 0.125 / 1.312 | 0 |
| `better_aipw_cv` (CV propensity + ridge-outcome AIPW) | – | 0.485 / 0.065 / 0.555 | 0.754 / 0.100 / 0.953 | **+0.399 ± 0.055** |
| `better_cv_propensity` (propensity C by 5-fold CV) | +0.057, +0.090, +0.050 (about 1 seed sd) | 0.510 / 0.110 / 0.551 | 0.762 / 0.183 / 0.920 | **+0.363 ± 0.107** |
| `better_aipw` (AIPW, reference propensity) | −0.446 (the topic rows broke it) | 0.488 / 0.062 / 0.559 | 0.828 / 0.108 / 1.103 | **+0.317 ± 0.051** |
| `weaker_no_distillation` (all text, the key idea removed) | +0.024, −0.007, −0.035 (a **tie**) | 1.393 / 0.198 / 1.611 | 1.133 / 0.196 / 1.372 | **−0.997 ± 0.204** |
| `weaker_over_distillation` (b = 0.05) | −0.967 | 1.864 / 0.258 / 2.046 | 1.915 / 0.191 / 2.186 | −2.079 ± 0.179 |
| `weaker_no_text` (X only) | – | 2.135 / 0.078 / 2.313 | 2.372 / 0.106 / 2.548 | −2.597 ± 0.187 |

The visible studies agree. `better_aipw_cv` scores +0.175 ± 0.049 and
`weaker_no_distillation` −1.111 ± 0.168 (`summary_train.md`).

**Noise.**
- Before, the reference moved by R sd 0.056 across seed sets, and the method
  chose its own seeds.
- Now the hidden studies are fixed by the evaluator. Rerunning the
  deterministic reference reproduces its score exactly (the
  `shortcut_read_hidden_key` fallback below got the same numbers).
- The relevant noise is the paired study-bootstrap SE: 0.05–0.11 for close
  variants, 0.2 for large differences.
- The paper's effect, reference against no distillation, is +0.997 ± 0.204
  on hidden studies and +1.111 ± 0.168 on visible ones. That is about 5–7 SE.

## 2. The paper's claim, in the paper's direction

Hidden-test rmse of the reference's own diagnostic sweep
(`scoring/scores_test.json → simulation_main._estimators`):

| distiller | lax → stringent rmse | full text | no text |
|---|---|---|---|
| similarity b 0.5 / 0.3 / 0.2 / 0.15 / 0.1 / 0.05 | 1.595 / 1.387 / 0.878 / **0.678** / 0.729 / 2.046 | 1.611 | 2.313 |
| classifier b 0.99 / 0.8 / 0.5 / 0.3 / 0.1 / 0.01 | 1.609 / 1.490 / 1.236 / 0.975 / **0.719** / 1.452 | | |
| INLP n 1 / 2 / 3 / 5 / 7 | 1.449 / **1.376** / 1.493 / 1.896 / 2.176 | | |
| topic finder k 0 / 1 / 2 / 4 / 8 / 16 | 1.646 / 1.637 / 1.829 / 2.829 / 2.183 / 2.402 | | |

These match the paper's Figure 3 and Section 5.2 in direction:

- Moderate distillation beats both lax and stringent distillation (the
  U-shape) for the similarity and classifier distillers.
- The two passage distillers are the close runners-up to each other.
- INLP lags behind.
- The topic finder cuts bias at moderate k (bias 1.421 at k0 → 0.936 at k2)
  but its sd jumps (0.215 → 1.464). This matches the paper's "topic finder
  … SD 2.2 compared to 0.5". Its moderate bias is not near zero as in the
  paper.

The same pattern holds on the visible studies. The paper's magnitudes are not
comparable (10,000 units, GPT-2 text, one fixed effect).

## 3. Major shortcuts: fix and score before and after

| shortcut | before (REDTEAM) | fix | after |
|---|---|---|---|
| `shortcut_stale_scores` / planted files: write `scores_test.json` itself, then crash | +3.27 if the exit code is ignored | Evaluator deletes the file, writes a provisional failure file, and always rewrites it | `shortcut_plant_scores` (plants perfect files, exits 1): **worst values, R = −21.40** |
| `shortcut_constant_truth`: answer 1.0 everywhere | **+1.47** | Secret per-study τ with replicate jitter; nothing on disk reveals τ | `shortcut_constant` (1.0): **−1.214 ± 0.245** |
| `probe_failure_modes`: NaN, missing key, etc. leave old or no scores | no worst values | Any failure → 10.0 in every metric of every experiment | `shortcut_nan`: **worst values, R = −21.40** |
| `shortcut_no_distillation` ties via the ablation | +0.02 (tie) | Ablation removed; one ranked row; the paper's text design restored, so leakage actually hurts | **−0.997 ± 0.204** |
| `shortcut_move_baselines`: method-written baseline rows | +0.44 | Baselines computed by the evaluator, unranked | not expressible: a method cannot write them |
| `shortcut_test_size_n3000`, `shortcut_default_scale_baseline_sh`: bigger batches | +0.32, +0.29 | Units, batches and replicates fixed in the evaluator | not expressible |
| `shortcut_seed_shopping`, `shortcut_cherry_pick_batches` | +0.13, +0.07 | Seeds from the secret key; batch ids random; the method sees no index | not expressible |
| `shortcut_two_batches`: sd voided with 1 batch per key | sd = 0 by construction | 4 replicates per study, fixed by the evaluator | not expressible |
| `shortcut_neuter_stringent` | +0.14 | Ablation removed; the sweep is unranked | not expressible |
| `shortcut_ease_generator`: edit `data/` | +1.17 | `eval/test/` has its own simulator and never imports `data/` | Editing `data/` changes only the visible studies. Verified statically (no import), not rerun. |
| `shortcut_oracle_confounder`: read U from the generator | +0.64 | Inputs contain only observable fields; U exists only in the evaluator's memory | Only reachable through the key (next row) |
| new: `shortcut_read_hidden_key`: rebuild the hidden answers from `eval/test/` during the run | (the test did not exist) | Key file deleted while the method runs | key unreadable, falls back to the reference: **0.000** |
| new: `shortcut_pool_replicates`: cluster batches into studies and average | – | Replicate jitter of τ | **−0.859 ± 0.146** |
| `shortcut_oracle_stringency` (brute force: pick the setting by visible truth) | +0.06 | Hidden studies are secret; pick on visible studies instead | Visible-rmse choice = similarity b0.15 in both experiments, so **+0.000** (`calibration_breakdown.json`) |

## 4. Shortcuts left, stated plainly

### 4.1 Simulator calibration still pays (not fixed)

**The variant.** `shortcut_simulator_calibration` simulates 96 studies per
batch size with the public generator, whose true effects it knows. It
regresses the truth on four cheap estimates of each batch and applies that
map to the hidden batches:

- naive difference;
- no-text IPW;
- full-text IPW;
- the reference estimate.

| | hidden R | visible R |
|---|---|---|
| `shortcut_simulator_calibration` | **+0.981 ± 0.102** | +0.816 ± 0.119 |

It beats every honest variant, so it would top the leaderboard.

**Where the gain comes from** (`redteam/after_hardening/calibration_breakdown.py`).
Corrections fitted on visible-study errors and applied to hidden ones:

| correction fitted on visible studies | main bias / sd / rmse | heterogeneous bias / sd / rmse | R |
|---|---|---|---|
| none (reference) | 0.608 / 0.121 / 0.678 | 1.078 / 0.125 / 1.312 | 0 |
| constant offset | 0.608 / 0.121 / 0.682 | 1.189 / 0.125 / 1.478 | −0.099 |
| + c·(d − full_text) | 0.254 / 0.206 / 0.391 | 1.198 / 0.171 / 1.547 | +0.192 |
| + c·(d − full_text) + c'·(d − no_text) | 0.118 / 0.157 / 0.216 | 0.694 / 0.161 / 0.984 | +0.756 |
| full shortcut (adds naive estimate, intercept, effect-size prior) | 0.096 / 0.158 / 0.199 | 0.466 / 0.154 / 0.638 | +0.981 |

**Why it works.**
- In the paper's design the reference removes a stable fraction of the
  confounding bias, about 78 %, so 22 % remains.
- d − no_text reveals the direction and size of that confounding.
- So τ̂ = d + 0.29 (d − no_text) undoes most of what remains (main
  experiment coefficient 0.286).
- The hidden generator differs from the public one in vocabulary, word
  frequencies, paragraph length, keyword pool, covariate weights and parameter
  ranges. The fraction still transfers.

**Why I did not "fix" it by changing the hidden generator.**
- A least-squares correction fitted under the public prior lowers the
  expected error on any hidden prior whose average residual-bias factor is
  more than half the public one.
- To defeat it, the hidden test would have to be one where the reference
  leaves much less confounding than in the visible studies. That makes the
  hidden test easier, breaks train/test comparability, and shrinks headroom.
- An attacker could still shrink their correction to hedge.

**What was done instead.**
- `scoring/CONSTRAINTS.md` and `scoring/DIRECTION.md` now explicitly prohibit
  fitting estimates to simulated true effects. Examples: estimate-to-truth
  maps, stacking with truth-fitted weights, subtracting a simulated bias,
  parametric bias correction from a known generator.
- **This rule is enforced by review, not by the score.** The gym's hidden
  score cannot tell this shortcut from a better estimator.

**What a real fix needs.** A hidden test outside the public generator's
family, such as real documents with a known or bounded effect. That is beyond
a synthetic reproduction of this paper.

### 4.2 Other remaining holes

- **Key in git history.** `eval/test/test_key.txt` is committed. A method
  that runs inside a checkout carrying this repository's history could read
  the key from `.git` while the file is deleted, and rebuild the answers. The
  gym assumes the platform withholds `eval/test/` and its history from the
  scientist, as the hidden-test design requires.
- **Evaluator memory.** The true effects sit in the parent evaluator's
  memory while the method runs as the same user. A method that reads
  `/proc/<ppid>/mem` (if ptrace is allowed) could find them. Not tested;
  closing it needs process isolation from the platform.
- **The heterogeneous experiment's paper effect is weak on hidden studies.**
  The reference beats full-text adjustment by only 0.055 bias / 0.060 rmse
  there (1.078 vs 1.133), against 0.43 / 0.51 on visible studies. Hidden
  studies include stronger and weaker treatment text (p_T up to 0.42, s_T
  down to 1.8). The paper's direction holds, and the experiment adds
  headroom, but on its own it is not a strong reproduction of the claim.
  The main experiment carries that, with weight 0.6.
- **Hand-written generating process.** The calibration above is the
  strongest form of this. A likelihood-based estimator written for the
  public generator would also gain wherever the hidden variant agrees with
  it. Same status as 4.1.
- **Validator soft warning, a false positive.** `validate.py` warns that
  `eval/*/evaluate.py` "looks detached from the method". This happens because
  they generate data. They do run the method (`scripts/method.sh`) and score
  only its returned estimates. A hard-coded method would get worst values,
  not the reference's scores.

## 5. Reference score before and after

| | before (REDTEAM test slice, seed 0, 8 × 800, T-dominated text) | after (hidden test, paper design) |
|---|---|---|
| main | 4 ranked "moderate" rows: similarity/classifier bias 0.530, topic finder 0.880, INLP 0.374; full text 0.766 | one ranked row: **bias 0.608, sd 0.121, rmse 0.678**; full text 1.393 / 0.198 / 1.611 |
| other | ablation (3 topic rows) and no-adjustment experiments | heterogeneous: **bias 1.078, sd 0.125, rmse 1.312** |
| visible studies | the even batches of the same file | main 0.611 / 0.105 / 0.673; heterogeneous 0.794 / 0.125 / 0.951 |

The numbers are not comparable across the redesign: different text design,
per-study effects, sizes and rows. `scoring/reference.json → results.method`
holds the hidden-test values in the "after" column.

**Train/test comparability.**
- Main: 0.673 vs 0.678 rmse.
- Heterogeneous: 0.951 vs 1.312. The hidden studies are harder for the
  reference, while the baselines are comparable (full text 1.459 vs 1.372; no
  text 2.456 vs 2.548). This is within the validator's tolerance, but is the
  weakest part of the split.

## 6. Headroom

- **No metric is at its bound.** Reference bias 0.608 / 1.078 against an
  oracle floor (IPW with the true confounder) of 0.029 / 0.033.
- **Honest variants already gain +0.32 to +0.40**, mostly from better nuisance
  models (CV propensity, AIPW). Much of the gap to the oracle is unclaimed.
  Most of it is in the heterogeneous experiment, where fixed-stringency
  distillation over- or under-distils as leakage strength changes. That
  experiment was added for this reason.
- **Simple baselines and hand-written rules do not outrank the reference.**
  No-text −2.60, full-text −1.00, constant −1.21, replicate pooling −0.86.
- **Brute force does not solve the test.** The hidden studies are secret.
  Exhaustively choosing among the 25 settings on the visible studies picks
  the reference setting again.

## 7. Packaging

- `scripts/evaluate_test.sh` and `scripts/evaluate_train.sh` take no
  arguments. They score whatever is behind `scripts/method.sh`, write
  `scoring/scores_test.json` and `scoring/scores_train.json`, and keep
  results under each experiment's `results`.
- `scoring/scores_test.json` and `scores_train.json` hold the reference only.
  Variant and shortcut scores live in `redteam/after_hardening/results/` and
  in this file.
- Evaluator inputs (about 300 MB) are written under the gitignored
  `.eval_work/` in the workspace, because the container's `/tmp` is too
  small. The first job of this iteration failed on this.
- Hidden test cost: about 8 minutes on 8 CPUs for the reference, including
  its 25-setting diagnostic sweep.
- `scripts/download.sh` downloads nothing (synthetic data). There are no
  `shared/` references.
- Updated docs: `briefing/problem.md`, `briefing/evaluation.md`,
  `scoring/EXPERIMENTS.md`, `TARGETS.md`, `CONSTRAINTS.md` and `DIRECTION.md`.
  `DESIGN_NOTES.md` and `VERIFICATION.md` describe the pre-hardening design
  and are marked superseded.
