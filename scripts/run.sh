#!/bin/bash
# Job script for compute node submission.
# Synthetic data generation + text distillation evaluation.
#
# CPU smoke batch for validating the packaged method/eval separation.
# Full runs can override these environment variables in later submissions.

cd /home/user

export N_BATCHES=${N_BATCHES:-2}
export N_INSTANCES=${N_INSTANCES:-300}
export N_PARAGRAPHS=${N_PARAGRAPHS:-15}
export N_TOKENS=${N_TOKENS:-40}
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
