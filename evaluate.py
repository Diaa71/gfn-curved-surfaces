import glob

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist, jensenshannon, pdist
from gflownet.utils.common import load_gflownet_from_rundir

from curves import PEAKS, point, project, score, speed

torch.manual_seed(0)
rng = np.random.default_rng(0)
n = 10000
theta = np.linspace(0, 2 * np.pi, 20000, endpoint=False)
u = np.linspace(-1, 1, 1000)
box = np.stack(np.meshgrid(u, u), -1).reshape(-1, 2)


def hist(angle, w=None):
    h = np.histogram(angle, bins=100, range=(0, 2 * np.pi), weights=w)[0]
    return h / h.sum()


res = []
dens = []
for shape, level in [("ellipse", 1), ("ellipse", 2), ("ellipse", 4), ("flower", 3), ("flower", 5), ("flower", 8)]:
    curve = shape + str(level)
    xy = point(theta, shape, level)
    target = score(xy, shape, level) * speed(theta, shape, level)
    exact = hist(theta, target)
    dens.append([curve, "exact", ""] + list(exact))

    # correction reward integrated over the box and projected, no training
    t, d = project(box, shape, level)
    band = np.exp(-(d**2) / (2 * 0.05**2))
    p = hist(t, np.maximum(score(box, shape, level) * band, 1e-4))
    res.append([curve, "ideal_correction", "", jensenshannon(p, exact) ** 2, abs(p - exact).sum() / 2])
    p = hist(t, np.maximum(score(point(t, shape, level), shape, level) * band, 1e-4))
    res.append([curve, "ideal_correction_projected", "", jensenshannon(p, exact) ** 2, abs(p - exact).sum() / 2])

    # exact samples first, to know the noise level
    samples = [["exact_samples", "seed0", rng.choice(theta, n, p=target / target.sum()), np.zeros(n)]]
    for run in sorted(glob.glob("runs/" + curve + "/*/seed*")):
        gfn, _ = load_gflownet_from_rundir(run)
        batch, _ = gfn.sample_batch(n_forward=n, train=False)
        x = batch.get_terminating_states(proxy=True).numpy()
        sampler, seed = run.split("/")[2:]
        if x.shape[1] == 1:
            samples.append([sampler, seed, x[:, 0], np.zeros(n)])
        else:
            t, d = project(x, shape, level)
            samples.append([sampler, seed, t, d])

    peaks = point(PEAKS, shape, level)
    near = cdist(xy, peaks) < 0.2
    bump = (near * target[:, None]).sum(0) / target.sum()
    for sampler, seed, t, d in samples:
        p = hist(t)
        x = point(t, shape, level)
        found = (cdist(x, peaks) < 0.2).mean(0) > 0.5 * bump
        top = x[score(x, shape, level) > 0.5]
        res.append([curve, sampler, seed, jensenshannon(p, exact) ** 2, abs(p - exact).sum() / 2,
                    d.mean(), found.sum(), pdist(top).mean()])
        dens.append([curve, sampler, seed] + list(p))

cols = ["curve", "sampler", "seed", "jsd", "tv", "off_curve", "bumps_found", "top_spread"]
df = pd.DataFrame(res, columns=cols)
df.to_csv("results/results.csv", index=False)
df.groupby(["curve", "sampler"]).mean(numeric_only=True).round(4).to_csv("results/summary.csv")
pd.DataFrame(dens).to_csv("results/density.csv", index=False, header=False)
print(df.groupby(["curve", "sampler"]).jsd.mean().unstack().round(4))
