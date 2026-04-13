#!/bin/bash
# Job script for compute node submission.
# Synthetic data generation + text distillation evaluation.
#
# Usage:
#   N_BATCHES=20 N_INSTANCES=3000 bash scripts/run.sh
#
# Defaults: N_BATCHES=20, N_INSTANCES=3000, N_PARAGRAPHS=20, N_TOKENS=50

cd /home/user

export N_BATCHES=${N_BATCHES:-20}
export N_INSTANCES=${N_INSTANCES:-3000}
export N_PARAGRAPHS=${N_PARAGRAPHS:-20}
export N_TOKENS=${N_TOKENS:-50}
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export GOTO_NUM_THREADS=1

PYBIN=/usr/local/bin/python3

echo "=========================================="
echo "Treatment Leakage Evaluation Job"
echo "=========================================="
echo "N_BATCHES: $N_BATCHES"
echo "N_INSTANCES: $N_INSTANCES"
echo "N_PARAGRAPHS: $N_PARAGRAPHS"
echo "N_TOKENS: $N_TOKENS"
echo "Start time: $(date)"

echo "Python version:"
$PYBIN --version

echo "Testing imports..."
$PYBIN -c "import numpy; import scipy; import sklearn; print('OK')"

echo "Running evaluation..."
mkdir -p scoring
$PYBIN method/evaluate_main.py scoring/scores.json > scoring/stdout.log 2>&1
RESULT=$?

echo "Exit code: $RESULT"
echo "Stdout/stderr captured in scoring/stdout.log"
cat scoring/stdout.log

echo "=========================================="
echo "Job complete"
echo "End time: $(date)"
echo "=========================================="

exit $RESULT