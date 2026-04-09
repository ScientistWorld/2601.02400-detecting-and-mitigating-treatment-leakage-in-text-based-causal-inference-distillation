#!/bin/bash
# Job script for compute node submission.
# CPU-only, memory-optimized.
#
# Usage:
#   N_BATCHES=5 N_INSTANCES=500 bash scripts/run.sh
#
# Defaults: N_BATCHES=10, N_INSTANCES=1000

cd /home/user

# Configuration
export N_BATCHES=${N_BATCHES:-10}
export N_INSTANCES=${N_INSTANCES:-1000}
export PYTHONPATH=/home/user/.pylocal311/lib/python3.11/site-packages:$PYTHONPATH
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
echo "Start time: $(date)"

# Verify python is available
echo "Python version:"
$PYBIN --version

# Test import
echo "Testing imports..."
$PYBIN -c "import numpy; import scipy; import sklearn; print('All packages OK')"

# Run the evaluation with output capture
echo "Running evaluation..."
mkdir -p scoring
$PYBIN method/evaluate_main.py > scoring/stdout.log 2>&1
RESULT=$?

echo "Exit code: $RESULT"
echo "Stdout/stderr captured in scoring/stdout.log"
cat scoring/stdout.log

echo "=========================================="
echo "Job complete"
echo "End time: $(date)"
echo "=========================================="

exit $RESULT
