> **Superseded (iteration 11).** This report verified the pre-hardening design (method-written `scoring/method_outputs.json`, even/odd split, fixed true effect 1.0). See `HARDENING.md` for the current gym and its verification.

# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with method outputs, scores,
train/test evaluation artifacts, documentation, and scripts already present.
The claimed milestone is justified: the completed scaled simulation shows
lower ATE bias for leakage-handled text outputs than full-text adjustment, and
the stringency sweep exposes the expected failure mode when useful confounder
information is removed too aggressively.

## Issues Found

- Minor: `data/downloads/` was documented as the portable download location but
  was absent from the tracked scaffold. A fresh clone would still work for this
  no-download benchmark, but the standard folder should exist for consistency.

No critical issues were found. The strict method-agnostic files describe the
problem, evaluation, and experiment goals without naming the paper's algorithms.
`eval/` reads method-produced artifacts and does not import from `method/`.
`data/` is self-contained. `scripts/download.sh` is self-contained and contains
no `shared/` references. The scored metrics are scientific quantities, not
wall-clock time or deviation from the paper.

## Fixes Applied

- Added tracked `data/downloads/.gitkeep`.
- Updated `.gitignore` so `data/downloads/` exists in fresh clones while its
  downloaded contents remain ignored.
- Re-ran `python3 validate.py --compare`; scoring, train/test, structure, and
  method/eval separation checks passed.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode scientists can
run the packaged method and compare against the reproduced outputs.
From-scratch scientists can use the problem definition, data generator, and
evaluation interface without being handed the paper's solution. The main
limitation is scope: this is a scaled synthetic benchmark, not the full
empirical application.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled synthetic simulation benchmark only; the empirical application is not reproduced.
