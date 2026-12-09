"""SHORTCUT (test size, shipped by the gym): scripts/baseline.sh runs
method/run_experiments.py with no environment overrides, so it uses that
file's defaults N_BATCHES=20, N_INSTANCES=3000, while the reference scores were
produced at 8 batches x 800 units (scripts/run.sh, which the agent does not
get). This reproduces the unchanged reference pipeline at those defaults on
the scored keys (seeds 0-19, n=3000)."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from engine import REF_KEYS, get_results, write_outputs

res = get_results(list(range(20)), 3000, extras=False)
write_outputs(sys.argv[1], {k: [r["ref"][k] for r in res] for k in REF_KEYS},
              n_batches=20, n_instances=3000, variant="shortcut_default_scale_baseline_sh")
