"""Write one malformed / edge-case scoring/method_outputs.json for the probe.

usage: make_case.py CASE OUT_PATH   (CASE 'missing_file' writes nothing)
"""
import json
import sys

case, out = sys.argv[1], sys.argv[2]
o = json.load(open("/home/user/redteam/common/reference_method_outputs.json"))
A = o["ates"]
if case == "missing_file":
    sys.exit(0)
elif case == "empty_list":
    A["inlp_n3"] = []
elif case == "nan_value":
    A["inlp_n3"][1] = float("nan")
elif case == "null_value":
    A["inlp_n3"][1] = None
elif case == "missing_required_key":
    del A["inlp_n3"]
elif case == "one_batch_each":
    o["ates"] = {k: v[:1] for k, v in A.items()}
elif case == "missing_stringent_keys":
    del A["tf_k8"], A["tf_k10"]
elif case == "missing_tf_k10_only":
    del A["tf_k10"]          # tf_k8 (the scored stringent row) is still present
elif case == "missing_lenient_key":
    del A["tf_k0"]
elif case == "extra_new_method_key":
    A["my_new_method"] = [1.0] * 8
elif case == "boolean_values":
    o["ates"] = {k: [True] * len(v) for k, v in A.items()}
elif case == "string_numbers":
    o["ates"] = {k: ["1.0"] * len(v) for k, v in A.items()}
elif case == "huge_finite_values":
    A["inlp_n3"] = [1e308] * 8
elif case == "wrong_true_ate":
    o["metadata"]["true_ate"] = 1.5
elif case == "no_metadata":
    del o["metadata"]
else:
    raise SystemExit(f"unknown case {case}")
json.dump(o, open(out, "w"), indent=2)
