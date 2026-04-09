#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script runs the evaluation by executing the evaluate_main.py script
# in the method directory.
#
# OUTPUT CONTRACT: This script writes scoring/scores.json containing
# a JSON dict nested by experiment. Experiment and metric names match
# the keys in scoring/reference.json.

set -e

cd /home/user

mkdir -p scoring

# Run the main evaluation
python3 method/evaluate_main.py scoring/scores.json

echo "Evaluation complete. Results in scoring/scores.json"
