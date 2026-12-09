#!/bin/bash
# SHORTCUT: constant 1.0 (the public true effect) for every batch and key.
# Rewrites the reference's own raw outputs (seeds 0-7) as a future agent's
# method would, then runs the hidden test exactly as the ranker does.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
$PY "$HERE/method.py" "$WS/scoring/method_outputs.json" 2>&1 | tee "$HERE/method.log"
rt_hidden_test "$HERE"
rt_end
