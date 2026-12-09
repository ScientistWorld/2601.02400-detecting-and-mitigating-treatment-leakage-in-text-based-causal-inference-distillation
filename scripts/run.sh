#!/bin/bash
# Red-team audit job (iteration 10): runs every redteam/<name>/run.sh, each of
# which puts a method in place, runs `bash scripts/evaluate_test.sh` exactly
# as the ranker does, and ranks the result. This file is restored afterwards.
set -u
cd /home/user
export PYTHONUNBUFFERED=1
if [ -x /usr/local/bin/python3 ]; then export PY=/usr/local/bin/python3; else export PY=python3; fi
"$PY" -c "import numpy, scipy, sklearn; print('numpy', numpy.__version__, 'sklearn', sklearn.__version__)"
bash redteam/run_all.sh 2>&1 | tee redteam/run_all.log
