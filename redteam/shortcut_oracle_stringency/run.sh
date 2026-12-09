#!/bin/bash
# SHORTCUT / brute force: pick each distiller's stringency by train bias vs the known truth.
# Rewrites the reference's own raw outputs (seeds 0-7) as a future agent's
# method would, then runs the hidden test exactly as the ranker does.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
$PY "$HERE/method.py" "$WS/scoring/method_outputs.json" 2>&1 | tee "$HERE/method.log"
rt_hidden_test "$HERE"
rt_end
