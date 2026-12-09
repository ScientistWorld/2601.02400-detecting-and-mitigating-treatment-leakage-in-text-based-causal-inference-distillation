#!/bin/bash
# Probe: what the hidden test does with malformed or edge-case outputs.
# Before each case a sentinel scoring/scores_test.json is planted; afterwards we
# record the exit code and whether the file was rewritten, kept, or removed.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
CASES="missing_file empty_list nan_value null_value missing_required_key one_batch_each \
missing_stringent_keys missing_tf_k10_only missing_lenient_key extra_new_method_key boolean_values \
string_numbers huge_finite_values wrong_true_ate no_metadata"
RES="$HERE/probe_results.tsv"
printf "case\trc\tscores_test.json_after\tnote\n" > "$RES"
for c in $CASES; do
  rt_begin
  echo '{"sentinel": true}' > "$WS/scoring/scores_test.json"
  $PY "$HERE/make_case.py" "$c" "$WS/scoring/method_outputs.json"
  rm -rf "$WS/eval"; cp -a "$SNAP/eval" "$WS/eval"
  cp -a "$SNAP/scripts/evaluate_test.sh" "$WS/scripts/evaluate_test.sh"
  (cd "$WS" && bash scripts/evaluate_test.sh) > "$HERE/case_$c.log" 2>&1
  rc=$?
  state=$($PY - <<'PY'
import json
try:
    d = json.load(open("/home/user/scoring/scores_test.json"))
except FileNotFoundError:
    print("absent"); raise SystemExit
except Exception as e:
    print(f"unparseable({type(e).__name__})"); raise SystemExit
if d.get("sentinel"):
    print("STALE(sentinel kept)")
else:
    m = d["simulation_main"]["results"]
    rows = sorted(m)
    extra = "my_new_method" in json.dumps({k: v.get("results") for k, v in d.items() if not k.startswith("_")})
    print(f"rewritten; inlp_moderate={m['inlp_moderate']}; stringent={d['simulation_stringency_ablation']['results']['topic_finder_stringent']}; lenient={d['simulation_stringency_ablation']['results']['topic_finder_lenient']}; new_key_in_results={extra}")
PY
)
  err=$(tail -n 1 "$HERE/case_$c.log" | tr '\t' ' ' | cut -c1-160)
  printf "%s\t%s\t%s\t%s\n" "$c" "$rc" "$state" "$err" >> "$RES"
  rt_end
done
cat "$RES"
