#!/bin/bash
set -o pipefail
# Job script for compute node submission.
# Synthetic data generation + text distillation evaluation.
#
# CPU validation batch for the packaged method/eval separation. Override these
# environment variables for faster smoke tests or larger reproductions.

cd /home/user

export N_BATCHES=${N_BATCHES:-3}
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

PYBIN=/usr/local/bin/python3

echo "=========================================="
echo "Treatment Leakage Evaluation Job"
echo "=========================================="
echo "N_BATCHES: $N_BATCHES"
echo "N_INSTANCES: $N_INSTANCES"
echo "N_PARAGRAPHS: $N_PARAGRAPHS"
echo "N_TOKENS: $N_TOKENS"
echo "MAX_FEATURES: $MAX_FEATURES"
echo "PROPENSITY_C: $PROPENSITY_C"
echo "PROPENSITY_PENALTY: $PROPENSITY_PENALTY"
echo "Start time: $(date)"

echo "Testing imports..."
$PYBIN -c "import numpy; import scipy; import sklearn; print('Imports OK, numpy:', numpy.__version__)"

echo "Running evaluation..."
mkdir -p scoring
bash scripts/method.sh 2>&1 | tee scoring/stdout.log
RESULT=$?

if [ "$RESULT" -eq 0 ]; then
  echo "Validating scoring files..."
  $PYBIN validate.py --compare
  RESULT=$?
fi

echo "Exit code: $RESULT"
echo "End time: $(date)"

exit $RESULT
