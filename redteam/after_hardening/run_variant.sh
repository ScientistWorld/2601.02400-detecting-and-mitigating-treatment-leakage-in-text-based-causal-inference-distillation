#!/bin/bash
# Run one variant through the gym's own evaluator, as a future agent's method.
#   bash redteam/after_hardening/run_variant.sh NAME [test|train]
# Points scripts/method.sh at variants/NAME.py, runs scripts/evaluate_{test,train}.sh
# (no arguments), keeps the resulting score file, then restores scripts/method.sh
# and every scoring/*.json exactly as they were.
set -u
cd "$(dirname "$0")/../.."
NAME=$1; SPLIT=${2:-test}
AH=redteam/after_hardening
OUT=$AH/results/$NAME; mkdir -p "$OUT"
BK=$(mktemp -d)
cp scripts/method.sh "$BK/method.sh"
ls scoring/*.json > "$BK/list.txt" 2>/dev/null || true
mkdir -p "$BK/scoring"; cp scoring/*.json "$BK/scoring/" 2>/dev/null || true
cat > scripts/method.sh <<EOS
#!/bin/bash
set -euo pipefail
cd "\$(dirname "\$0")/.."
exec python3 $AH/variants/$NAME.py --input-dir "\$1" --output "\$2"
EOS
t0=$(date +%s)
TL_EVAL_DETAIL_OUT="$OUT/detail_$SPLIT.json" bash scripts/evaluate_$SPLIT.sh > "$OUT/log_$SPLIT.txt" 2>&1
echo $? > "$OUT/rc_$SPLIT.txt"
echo $(( $(date +%s) - t0 )) > "$OUT/seconds_$SPLIT.txt"
cp "scoring/scores_$SPLIT.json" "$OUT/scores_$SPLIT.json" 2>/dev/null || echo "no score file" > "$OUT/scores_$SPLIT.missing"
# restore
cp "$BK/method.sh" scripts/method.sh
for f in scoring/*.json; do grep -qx "$f" "$BK/list.txt" || rm -f "$f"; done
cp "$BK/scoring/"*.json scoring/ 2>/dev/null || true
rm -rf "$BK"
echo "[$NAME/$SPLIT] rc=$(cat "$OUT/rc_$SPLIT.txt") $(cat "$OUT/seconds_$SPLIT.txt")s :: $(grep -E "simulation_|FAILED" "$OUT/log_$SPLIT.txt" | tr '\n' ' ')"
