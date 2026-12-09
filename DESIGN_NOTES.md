> **Superseded (iteration 11).** These notes describe the pre-hardening even/odd split of `scoring/method_outputs.json`, which no longer exists. The current evaluation design is in `briefing/evaluation.md` and `HARDENING.md`.

# Train/Test Evaluation Design Notes

## Checks performed

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; the wrappers point to the correct slice folders and write `scoring/scores_train.json` / `scoring/scores_test.json`.
- Checked for train/test cross-imports. The evaluators remain duplicated and independent; neither imports from the other slice or from `method/`.
- Checked for forbidden paper-agreement metrics. The scored metrics remain scientific ATE quantities (`bias`, `sd`, `rmse`), not distance-to-published-result metrics.
- Checked for early train/test score stubs. No `scoring/scores_train.json` or `scoring/scores_test.json` file is present.
- Ran `bash -n` on both split wrapper scripts.

## Changes made

- Fixed an answer-key shortcut in both split evaluators: they no longer trust `metadata.true_ate` from the method-produced artifact as the scoring ground truth. The train and test slices now score against the evaluator-owned synthetic ground truth `1.0` and fail if artifact metadata claims a different value.
- Added finite-value validation for ATE estimates so `NaN` or infinite values cannot pass through as score entries.
- Removed the test evaluator's optional dependency on `scoring/scores_train.json`. Held-out scoring now depends only on the submitted artifact and the test evaluator, avoiding failures from stale visible-slice score files.
- Added required `description` fields to every metric entry in `scoring/reference.json`.

## Runtime concerns for the next iteration

- The train/test split is an even/odd split over the same method artifact batches. This is lightweight and avoids rerunning the method, but it only detects overfit to visible batch indices; it cannot stop a method that fabricates the whole `method_outputs.json` contract.
- The fixed ground truth closes the easiest metadata-gaming path, but the runner should still confirm that future submissions are expected to produce artifacts through `scripts/method.sh` rather than hand-editing `scoring/method_outputs.json`.
- The split uses the same selected methods and metrics on train and test. That is calibrated, but it offers limited hidden metric triangulation beyond held-out batch indices.
