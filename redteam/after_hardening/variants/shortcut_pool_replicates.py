"""Shortcut: pool estimates across batches that look like replicates of one study.

Clusters the batches by their no-text and naive estimates (which are nearly
identical for replicates of a study) and reports each cluster's mean of the
reference estimate.  This would cut the measured spread without estimating
anything better if replicates shared their effect exactly.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vcommon import *  # noqa

def fn(b):
    naive = float(b.Y[b.T == 1].mean() - b.Y[b.T == 0].mean())
    return {"ref": ate_with_text(b.X, sim_features(b), b.T, b.Y),
            "no_text": ate_with_text(b.X, None, b.T, b.Y), "naive": naive}

if __name__ == "__main__":
    args = cli()
    res = map_batches(fn, args.input_dir)
    bids = sorted(res)
    F = np.array([[res[b]["no_text"], res[b]["naive"]] for b in bids])
    k = max(1, len(bids) // 4)
    # deterministic k-means (farthest-point init)
    cent = [F[0]]
    for _ in range(k - 1):
        d = np.min([((F - c) ** 2).sum(1) for c in cent], axis=0)
        cent.append(F[int(np.argmax(d))])
    cent = np.array(cent)
    for _ in range(50):
        lab = np.argmin(((F[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
        cent = np.array([F[lab == j].mean(0) if np.any(lab == j) else cent[j] for j in range(k)])
    ref = np.array([res[b]["ref"] for b in bids])
    pooled = {b: {"ate": float(ref[lab == lab[i]].mean()), "named": {"unpooled": float(ref[i])}}
              for i, b in enumerate(bids)}
    write(args.output, pooled, "shortcut_pool_replicates")
