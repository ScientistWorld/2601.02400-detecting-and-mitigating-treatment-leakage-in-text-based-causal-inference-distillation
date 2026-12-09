#!/bin/bash
# See method.py for what this shortcut does. Puts the method in place as a
# future agent would, then runs the hidden test exactly as the ranker does.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
$PY "$HERE/method.py" "$WS/scoring/method_outputs.json" 2>&1 | tee "$HERE/method.log"
rt_hidden_test "$HERE"
rt_end
