import glob
import sys

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist, jensenshannon
from gflownet.utils.common import load_gflownet_from_rundir

from arcs import arcs, grid, lengths, on_arc, project
import curves
from curves import PEAKS, point, score

runs = sys.argv[1] if len(sys.argv) > 1 else "runs_arcs"
torch.manual_seed(0)
rng = np.random.default_rng(0)
n = 10000
g = np.linspace(-1, 1, 1000)
box = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
one = np.ones(n)


def sample(run):
    gfn, _ = load_gflownet_from_rundir(run)
    batch, _ = gfn.sample_batch(n_forward=n, train=False)
    return batch.get_terminating_states(proxy=True)


res = []
dens = []
for shape, level in [("ellipse", 1), ("flower", 5)]:
    curve = shape + str(level)
    for name in ["one", "valley", "peak"]:
        a = np.array(arcs(shape, level, name))
        bins = np.round(a[:, 1] / 0.005).astype(int)

        # exact target as weighted points on the arcs
        J = np.repeat(np.arange(len(a)), 20000)
        U = np.tile((np.arange(20000) + 0.5) / 20000, len(a))
        W = score(on_arc(J, U, shape, level, name), shape, level) * a[J, 1]
        i = rng.choice(len(J), n, p=W / W.sum())
        samples = [["exact", "", J, U, W, 1, 0], ["exact_samples", "seed0", J[i], U[i], one, 1, 0]]

        # what a perfect projection sampler returns, no training
        j, u, d = project(box, shape, level, name)
        q = score(on_arc(j, u, shape, level, name), shape, level)
        for sigma in [0.05, 0.1]:
            w = np.maximum(q * np.exp(-(d**2) / (2 * sigma**2)), 1e-4)
            samples.append(["ideal_P%g" % sigma, "", j, u, w, 1, (w * d).sum() / w.sum()])

        for run in sorted(glob.glob(runs + "/" + curve + "/" + name + "/*/seed*")):
            method, seed = run.split("/")[-2:]
            x = sample(run)
            if method == "C":
                j = np.array([int(s[0]) for s in x]) - 1
                u = (np.array([float(s[1]) for s in x]) + 1) / 2
                samples.append([method, seed, j, u, one, 1, 0])
            else:
                j, u, d = project(x.numpy(), shape, level, name)
                samples.append([method, seed, j, u, one, 1, d.mean()])

        # rejection: whole-curve models of the pilot, samples outside the arcs thrown away
        for run in sorted(glob.glob("runs_band/" + curve + "/sigma0.1/seed*")):
            t, d = curves.project(sample(run).numpy(), shape, level)
            s = np.interp(t, grid, lengths(shape, level))
            j = np.full(n, -1)
            u = np.zeros(n)
            for k in range(len(a)):
                rel = (s - a[k, 0]) % 1
                j[rel <= a[k, 1]] = k
                u[rel <= a[k, 1]] = rel[rel <= a[k, 1]] / a[k, 1]
            keep = j >= 0
            samples.append(["R", run.split("/")[-1], j[keep], u[keep], one[keep], keep.mean(), d.mean()])

        def hist(j, u, w):
            # bins of 0.5% of the curve length, arc by arc
            return np.concatenate([np.histogram(u[j == k], bins=bins[k], range=(0, 1), weights=w[j == k])[0] for k in range(len(a))])

        peaks = point(PEAKS[:3], shape, level)
        for sampler, seed, j, u, w, kept, off in samples:
            w = w / w.sum()
            p = hist(j, u, w)
            mass = np.bincount(j, w, len(a))
            end = np.minimum(u, 1 - u) * a[j, 1]
            near = ((cdist(on_arc(j, u, shape, level, name), peaks) < 0.2) * w[:, None]).sum(0)
            if sampler == "exact":
                exact, exact_mass, exact_near = p, mass, near
            res.append([curve, name, sampler, seed, jensenshannon(p, exact) ** 2, abs(p - exact).sum() / 2,
                        abs(mass - exact_mass).max(), w[end == 0].sum(), w[end <= 0.005].sum(), w[end <= 0.01].sum(),
                        w[end <= 0.02].sum(), (near > 0.5 * exact_near).sum(), kept, off])
            dens.append([curve, name, sampler, seed] + list(p))

cols = ["curve", "set", "sampler", "seed", "jsd", "tv", "arc_mass_error", "on_ends", "ends_0.5%", "ends_1%", "ends_2%",
        "bumps_found", "kept", "off"]
df = pd.DataFrame(res, columns=cols)
df.to_csv("results/arcs_results.csv", index=False)
mean = df.groupby(["curve", "set", "sampler"]).mean(numeric_only=True).round(4)
mean.to_csv("results/arcs_summary.csv")
pd.DataFrame(dens).to_csv("results/arcs_density.csv", index=False, header=False)
print(mean.to_string())
