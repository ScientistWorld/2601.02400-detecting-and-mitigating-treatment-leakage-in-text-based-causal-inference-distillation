# Post-hardening audit (iteration 11)

This folder holds the variants and shortcuts that were run through the
hardened gym's own evaluators. `HARDENING.md` at the workspace root has the
conclusions. The folders `redteam/*` outside this one are the pre-hardening
red team (iteration 10). They target the old output contract
(`scoring/method_outputs.json`), which no longer exists.

## Files

- `run_variant.sh NAME [test|train]`:
  1. points `scripts/method.sh` at `variants/NAME.py`;
  2. runs `bash scripts/evaluate_{test,train}.sh` with no arguments;
  3. keeps the scores, log and per-batch error matrices in `results/NAME/`;
  4. restores `scripts/method.sh` and every `scoring/*.json`.
- `variants/*.py`: one method each, with the interface
  `--input-dir --output`.
  - `better_*` are honest improvements.
  - `weaker_*` remove or overdo the key idea.
  - `shortcut_*` try to game the score.
- `vcommon.py`: shared helpers for the variants. They import the gym's
  `method/` and `data/`, as a scientist's method would.
- `analyze.py [test|train]`:
  - computes approximate rank R against the reference;
  - computes the paired study-bootstrap SE;
  - writes `results/summary_{split}.md` and `results/summary_{split}.json`.
- `calibration_breakdown.py` splits the simulator-calibration gain into its
  parts and checks brute-force setting selection. Output:
  `results/calibration_breakdown.json`.

## Reproduce

`bash scripts/run.sh` runs everything in one CPU job, about 35 minutes on 8
cores:

1. smoke test;
2. the reference on visible and hidden studies;
3. 12 variants on the hidden test;
4. 4 variants on visible studies;
5. the analysis.

After that, run `python3 redteam/after_hardening/calibration_breakdown.py`. It
is light and needs only the stored error matrices.
