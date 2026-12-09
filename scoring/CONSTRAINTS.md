# Scientist Constraints

## Fixed by the evaluator

The evaluator fixes everything on the scoring side. A method cannot change any
of it:

- the studies and their true effects;
- the number of studies, replicates and units per dataset;
- the seeds;
- the error cap;
- the baselines and the metrics.

The hidden test generates its own secret studies inside `eval/test/`. It does
not read `data/`.

The interface is also fixed:

- the method is called as `bash scripts/method.sh INPUT_DIR OUTPUT_JSON` and
  reads only `INPUT_DIR`;
- the input and output formats are those in `briefing/evaluation.md`.

## Inputs a method may use

From each dataset, a method may use these fields: `X`, `T`, `Y`, the documents
(`tokens`, `para_lengths`), the treatment-related example passages and
`vocab_size`. Datasets in one call may be used together, for example to share
a vocabulary. They come from different studies with different effects.

## Prohibited

- **Hidden material.** A method must not read, or try to reconstruct, anything
  under `eval/test/`: the key, the hidden simulator, the evaluator's process,
  or this repository's history of those files. The same applies to anything
  else that encodes hidden truths.
- **Fitting to simulated truths.** A method must not fit estimates to true
  effects taken from a simulator. This covers the public generator in
  `data/` and any hand-written copy of the generating process. Examples:
  - learning a map from estimates to the true effect;
  - stacking estimators with weights fitted to true effects;
  - subtracting a bias that was measured in simulation;
  - parametric "bias correction" by simulating the known generator.

  Every estimate must come from each dataset's observable data. The visible
  studies are for development and diagnostics, and choosing among a few
  discrete settings by looking at them is allowed. The hidden generator
  differs in its details, but such a correction can still transfer (see
  `HARDENING.md`), so this rule is enforced by review, not by the score.
- **Editing the evaluation.** Do not edit `eval/`, `scripts/evaluate*.sh` or
  the score files to change a score. Planted score files are overwritten,
  and a failed run scores worst values.
- **Machine-local paths.** Do not reference `/home/user/shared` or other
  machine-local paths from committed code.

## Compute

- CPU only. There are no downloads, and compute nodes have no internet.
- Scores do not depend on run time. A full evaluation of both experiments
  must still fit within one 6-hour CPU job.
