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

# Install Python packages locally if not already present
echo "Setting up Python packages..."
LOCALPKG=/home/user/.local_pkgs/lib/python3.11/site-packages
if ! $PYBIN -c "import numpy" 2>/dev/null; then
    mkdir -p "$LOCALPKG"
    # Download wheels and install to local directory
    for PKG in numpy scipy scikit-learn threadpoolctl joblib; do
        PKG_DIR="$LOCALPKG/${PKG}"*
        if [ ! -d "$PKG_DIR" ]; then
            echo "Installing $PKG..."
            uv pip install --target "$LOCALPKG" --python-version 3.11 --no-cache "$PKG" 2>&1 | tail -1
        fi
    done
fi

export PYTHONPATH="$LOCALPKG:$PYTHONPATH"

# Test import
echo "Testing imports..."
$PYBIN -c "import numpy; import scipy; import sklearn; print('numpy', numpy.__version__, 'sklearn', __import__('sklearn').__version__)"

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
