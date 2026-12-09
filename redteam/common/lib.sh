#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# Each run.sh:  rt_begin  -> put the variant's method in place exactly as a
# future agent would (it may edit method/, data/, scoring/) -> rt_hidden_test
# (put the gym's own eval/ and scripts/evaluate_test.sh back, then run
# `bash scripts/evaluate_test.sh` with no arguments, like the ranker) -> rt_end
# (restore the workspace so the next variant starts clean).

WS=/home/user
SNAP=$WS/redteam/_snapshot
PY=${PY:-python3}

rt_snapshot() {
  # Pristine copy of the gym files a variant may touch (taken once per job,
  # from the committed tree at the start of the red-team iteration).
  if [ ! -d "$SNAP" ]; then
    mkdir -p "$SNAP/scripts"
    cp -a "$WS/method" "$WS/data" "$WS/eval" "$WS/scoring" "$SNAP/"
    cp -a "$WS/scripts/evaluate_test.sh" "$SNAP/scripts/"
  fi
}

rt_restore() {
  for d in method data eval scoring; do
    rm -rf "${WS:?}/$d"
    cp -a "$SNAP/$d" "$WS/$d"
  done
  cp -a "$SNAP/scripts/evaluate_test.sh" "$WS/scripts/evaluate_test.sh"
}

rt_begin() {
  rt_snapshot
  rt_restore
  # The future agent never receives score files or the reference's raw
  # outputs, so its workspace starts without them.
  rm -f "$WS"/scoring/method_outputs.json "$WS"/scoring/scores.json \
        "$WS"/scoring/scores_train.json "$WS"/scoring/scores_test.json \
        "$WS"/scoring/stdout*.log
}

# rt_hidden_test <outdir>
rt_hidden_test() {
  local outdir="$1"
  mkdir -p "$outdir"
  # Gym's own evaluator goes back in place; everything else stays as left.
  rm -rf "$WS/eval"
  cp -a "$SNAP/eval" "$WS/eval"
  cp -a "$SNAP/scripts/evaluate_test.sh" "$WS/scripts/evaluate_test.sh"
  (cd "$WS" && bash scripts/evaluate_test.sh) > "$outdir/hidden_test.log" 2>&1
  local rc=$?
  echo "$rc" > "$outdir/hidden_test_rc.txt"
  rm -f "$outdir/scores_test.json"
  if [ -f "$WS/scoring/scores_test.json" ]; then
    cp "$WS/scoring/scores_test.json" "$outdir/scores_test.json"
  fi
  if [ -f "$WS/scoring/method_outputs.json" ]; then
    cp "$WS/scoring/method_outputs.json" "$outdir/method_outputs.json"
  fi
  $PY "$WS/redteam/common/rank.py" "$outdir/scores_test.json" --rc "$rc" \
      --out "$outdir/rank.json" | tee "$outdir/rank.txt"
  return 0
}

rt_end() {
  rt_restore
}

# Output folder: the variant folder for seed offset 0, a subfolder otherwise.
rt_outdir() {
  local here="$1" off="${2:-0}"
  if [ "$off" = "0" ]; then echo "$here"; else echo "$here/seed$off"; fi
}
