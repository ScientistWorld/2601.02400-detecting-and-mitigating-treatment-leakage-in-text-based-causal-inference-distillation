#!/bin/bash
# Job script for compute node submission.
# Synthetic data generation + text distillation evaluation.
#
# Memory-optimized: smaller instance counts to avoid OOM.
# Defaults: N_BATCHES=20, N_INSTANCES=2000, N_PARAGRAPHS=20, N_TOKENS=50

cd /home/user

export N_BATCHES=${N_BATCHES:-20}
export N_INSTANCES=${N_INSTANCES:-1500}
export N_PARAGRAPHS=${N_PARAGRAPHS:-20}
export N_TOKENS=${N_TOKENS:-50}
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
$PYBIN method/evaluate_main.py scoring/scores.json > scoring/stdout.log 2>&1
RESULT=$?

echo "Exit code: $RESULT"
echo "End time: $(date)"
echo ""
echo "=== STDOUT ==="
cat scoring/stdout.log

exit $RESULT