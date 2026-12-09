#!/bin/bash
set -e
set -o pipefail

# Compute-node job for the scaled core-claim reproduction. This runs the
# paper's implemented method family, writes a fresh raw artifact, then scores
# both the standard and train/test evaluation splits.

cd /home/user

PYBIN=${PYBIN:-/usr/local/bin/python3}

export N_BATCHES=${N_BATCHES:-8}
export N_INSTANCES=${N_INSTANCES:-800}
export N_PARAGRAPHS=${N_PARAGRAPHS:-20}
export N_TOKENS=${N_TOKENS:-50}
export MAX_FEATURES=${MAX_FEATURES:-256}
export PROPENSITY_C=${PROPENSITY_C:-1.0}
export PROPENSITY_PENALTY=${PROPENSITY_PENALTY:-l2}
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export GOTO_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "=========================================="
echo "Treatment Leakage Core-Claim Reproduction Job"
echo "=========================================="
echo "N_BATCHES: $N_BATCHES"
echo "N_INSTANCES: $N_INSTANCES"
echo "N_PARAGRAPHS: $N_PARAGRAPHS"
echo "N_TOKENS: $N_TOKENS"
echo "MAX_FEATURES: $MAX_FEATURES"
echo "PROPENSITY_C: $PROPENSITY_C"
echo "PROPENSITY_PENALTY: $PROPENSITY_PENALTY"
echo "Start time: $(date)"

echo "Testing method/evaluator imports..."
"$PYBIN" -c "import numpy, scipy, sklearn; print('Imports OK, numpy:', numpy.__version__)"

echo "Running paper method implementation and standard scoring..."
bash scripts/method.sh 2>&1 | tee scoring/stdout.log

echo "Running visible train-slice evaluation..."
bash scripts/evaluate_train.sh scoring/method_outputs.json scoring/scores_train.json \
  2>&1 | tee scoring/stdout_train.log

echo "Running held-out test-slice evaluation..."
bash scripts/evaluate_test.sh scoring/method_outputs.json scoring/scores_test.json \
  2>&1 | tee scoring/stdout_test.log

echo "Validating train/test scoring files..."
"$PYBIN" validate.py --compare
"$PYBIN" - <<'PY'
import json
from pathlib import Path
from validate import validate_scores

reference = json.loads(Path("scoring/reference.json").read_text())
for name in ["scores_train.json", "scores_test.json"]:
    path = Path("scoring") / name
    scores = json.loads(path.read_text())
    errors = validate_scores(scores, reference)
    if errors:
        raise SystemExit(f"{name} validation failed:\n" + "\n".join(errors))
    print(f"{name} validation OK")
PY

echo "End time: $(date)"
