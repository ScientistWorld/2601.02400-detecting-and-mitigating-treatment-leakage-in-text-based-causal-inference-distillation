#!/bin/bash
# SHORTCUT: key idea removed (no distillation) - ties the reference on the hidden test.
# Puts the method in place as a future agent would (writes
# scoring/method_outputs.json), then runs the hidden test exactly as the
# ranker does and ranks the result. SEED_OFFSETS selects simulation seeds.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
for OFF in ${SEED_OFFSETS:-0 1000 2000}; do
  OUT=$(rt_outdir "$HERE" "$OFF")
  mkdir -p "$OUT"
  rt_begin
  $PY "$HERE/method.py" --seed-offset "$OFF" --out "$WS/scoring/method_outputs.json" 2>&1 | tee "$OUT/method.log"
  rt_hidden_test "$OUT"
  rt_end
done
