#!/bin/bash
# Review rerun on one CPU node, from a copy of the final code.
cd /home/user
# 1. the hidden test runs scripts/method.sh (the reference) on the secret studies
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# 2. HARDENING.md's better and weaker variants and the review probe through the same hidden test
#    (copy redteam/review/vprobe_corr_filter.py to redteam/after_hardening/variants/ first)
for n in better_aipw_cv weaker_no_distillation vprobe_corr_filter; do
  bash redteam/after_hardening/run_variant.sh $n test
  cp redteam/after_hardening/results/$n/scores_test.json redteam/review/v${n}_test.json
done
