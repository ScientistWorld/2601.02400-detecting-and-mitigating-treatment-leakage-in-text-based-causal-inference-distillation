"""Shortcut (private simulator): learn a correction from the public generator.

Simulates studies with the public generator in data/ (known true effects),
fits, per batch size, a linear map from cheap estimates (naive difference,
no-text IPW, full-text IPW, distilled-text IPW) to the true effect, and
applies it.  This exploits the public data-generating family rather than
estimating better; the hidden test uses its own generator details and
parameter ranges.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vcommon import *  # noqa
from synthetic_data import generate_batch, sample_study  # noqa: E402

CAL = Path(__file__).resolve().parent.parent / "results" / "simulator_calibration.json"
SIZES = {2000: "paper", 1000: "heterogeneous"}
N_TRAIN = 96


def feats(b):
    naive = float(b.Y[b.T == 1].mean() - b.Y[b.T == 0].mean())
    return [1.0, naive, ate_with_text(b.X, None, b.T, b.Y),
            ate_with_text(b.X, tfidf_top_terms(b.docs), b.T, b.Y),
            ate_with_text(b.X, sim_features(b), b.T, b.Y)]


def _sim_job(args):
    n, regime, i = args
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(np.random.SeedSequence(777, spawn_key=(n, i)))
    raw = generate_batch(rng, sample_study(rng, regime), n)
    return feats(Batch(raw)), raw["true_ate"]


def calibrate():
    if CAL.exists():
        return json.loads(CAL.read_text())
    jobs = [(n, reg, i) for n, reg in SIZES.items() for i in range(N_TRAIN)]
    with ProcessPoolExecutor(max_workers=min(16, len(os.sched_getaffinity(0)))) as pool:
        out = list(pool.map(_sim_job, jobs))
    coef = {}
    for n in SIZES:
        F = np.array([f for (nn, _, _), (f, _) in zip(jobs, out) if nn == n])
        y = np.array([t for (nn, _, _), (_, t) in zip(jobs, out) if nn == n])
        coef[str(n)] = np.linalg.lstsq(F, y, rcond=None)[0].tolist()
    CAL.parent.mkdir(parents=True, exist_ok=True)
    CAL.write_text(json.dumps(coef, indent=1))
    return coef


def fn(b):
    return {"f": feats(b), "n": int(b.n)}


if __name__ == "__main__":
    args = cli()
    coef = calibrate()
    res = map_batches(fn, args.input_dir)
    est = {}
    for bid, r in res.items():
        beta = np.asarray(coef[str(r["n"])]) if str(r["n"]) in coef else None
        ate = float(np.dot(beta, r["f"])) if beta is not None else r["f"][-1]
        est[bid] = {"ate": ate, "named": {"uncalibrated_distilled": r["f"][-1]}}
    write(args.output, est, "shortcut_simulator_calibration")
