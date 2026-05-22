#!/bin/bash
# Job script for compute node submission.
# Synthetic data generation + text distillation evaluation.
#
# CPU stability batch for validating the packaged method/eval separation and
# the fixed treatment-exemplar matcher.  Override these environment variables
# for faster smoke tests or larger reproductions.

cd /home/user

export N_BATCHES=${N_BATCHES:-5}
export N_INSTANCES=${N_INSTANCES:-800}
export N_PARAGRAPHS=${N_PARAGRAPHS:-20}
export N_TOKENS=${N_TOKENS:-50}
export MAX_FEATURES=${MAX_FEATURES:-64}
export PROPENSITY_C=${PROPENSITY_C:-100000.0}
export PROPENSITY_PENALTY=${PROPENSITY_PENALTY:-l1}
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
bash scripts/method.sh > scoring/stdout.log 2>&1
RESULT=$?

echo "Exit code: $RESULT"
echo "End time: $(date)"
echo ""
echo "=== STDOUT ==="
cat scoring/stdout.log

exit $RESULT
