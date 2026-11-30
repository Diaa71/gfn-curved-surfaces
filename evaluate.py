import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist, jensenshannon, pdist
from gflownet.utils.common import load_gflownet_from_rundir

from curves import PEAKS, point, project, score, speed

CURVES = [("ellipse", 1), ("ellipse", 2), ("ellipse", 4), ("flower", 3), ("flower", 5), ("flower", 8)]
N = 10000  # samples drawn from each sampler
BINS = 100  # bins over the angle
SIGMA = 0.05
fine = np.linspace(0, 2 * np.pi, 20000, endpoint=False)
rng = np.random.default_rng(0)
torch.manual_seed(0)


def histogram(theta, weights=None):
    h = np.histogram(theta, bins=BINS, range=(0, 2 * np.pi), weights=weights)[0]
    return h / h.sum()


def bump_mass(theta, shape, level, weights=None):
    # share of the mass that lies within 0.2 of each bump of the score
    near = cdist(point(theta, shape, level), point(PEAKS, shape, level)) < 0.2
    return np.average(near, axis=0, weights=weights)


rows, hists = [], {}
for shape, level in CURVES:
    name = f"{shape}{level}"
    target = score(point(fine, shape, level), shape, level) * speed(fine, shape, level)
    exact = histogram(fine, target)
    hists[name, "exact"] = [exact]

    # what a perfectly trained correction sampler would return: the reward
    # over the whole box, pushed onto the curve
    u = np.linspace(-1, 1, 1000)
    box = np.stack(np.meshgrid(u, u), -1).reshape(-1, 2)
    theta, dist = project(box, shape, level)
    band = np.exp(-(dist**2) / (2 * SIGMA**2))
    for sampler, q in [("correction", score(box, shape, level)), ("correction_projected", score(point(theta, shape, level), shape, level))]:
        p = histogram(theta, np.maximum(q * band, 1e-4))
        rows.append({"curve": name, "sampler": "ideal_" + sampler, "jsd": jensenshannon(p, exact) ** 2, "tv": np.abs(p - exact).sum() / 2})

    # the exact target sampled N times, to see how much of the error is sampling noise
    samples = {("exact_samples", "seed0"): (rng.choice(fine, N, p=target / target.sum()), np.zeros(N))}

    for run in sorted(glob.glob(f"runs/{name}/*/seed*")):
        gfn, _ = load_gflownet_from_rundir(run)
        batch, _ = gfn.sample_batch(n_forward=N, train=False)
        x = batch.get_terminating_states(proxy=True).numpy()
        if x.shape[1] == 1:  # construction: the state is the angle
            samples[tuple(run.split("/")[2:])] = (x[:, 0], np.zeros(N))
        else:
            samples[tuple(run.split("/")[2:])] = project(x, shape, level)

    for (sampler, seed), (theta, dist) in samples.items():
        p = histogram(theta)
        xy = point(theta, shape, level)
        top = xy[score(xy, shape, level) > 0.5]  # samples in the upper half of the score range
        found = bump_mass(theta, shape, level) > 0.5 * bump_mass(fine, shape, level, target)
        rows.append({
            "curve": name,
            "sampler": sampler,
            "seed": seed,
            "jsd": jensenshannon(p, exact) ** 2,
            "tv": np.abs(p - exact).sum() / 2,
            "off_curve": dist.mean(),
            "bumps_found": found.sum(),
            "top_spread": pdist(top).mean(),
        })
        hists.setdefault((name, sampler), []).append(p)

os.makedirs("results", exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv("results/results.csv", index=False)
summary = df.groupby(["curve", "sampler"]).mean(numeric_only=True).round(4)
summary.to_csv("results/summary.csv")
print(summary.to_string())

# the six curves, coloured by the score
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
for ax, (shape, level) in zip(axes.flat, CURVES):
    xy = point(fine, shape, level)
    ax.scatter(xy[:, 0], xy[:, 1], c=score(xy, shape, level), s=2)
    ax.set(title=f"{shape}{level}", xlim=(-1, 1), ylim=(-1, 1), aspect="equal")
fig.savefig("results/curves.png", dpi=150, bbox_inches="tight")

# density over the angle, averaged over seeds
fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
angle = (np.arange(BINS) + 0.5) * 2 * np.pi / BINS
for ax, (shape, level) in zip(axes.flat, CURVES):
    name = f"{shape}{level}"
    for sampler in ["construction", "construction_nostretch", "correction", "correction_projected"]:
        if (name, sampler) in hists:
            ax.plot(angle, np.mean(hists[name, sampler], axis=0), lw=1, label=sampler)
    ax.plot(angle, hists[name, "exact"][0], "k", lw=2, label="exact")
    ax.set(title=name, xlabel="angle")
axes[0, 0].legend(fontsize=8)
fig.savefig("results/density.png", dpi=150, bbox_inches="tight")

# discrepancy as the curve gets more curved
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, shape in zip(axes, ["ellipse", "flower"]):
    part = df[df.curve.str.startswith(shape)]
    for sampler in df.sampler.unique():
        jsd = part[part.sampler == sampler].groupby("curve").jsd
        style = "--" if sampler.startswith(("ideal", "exact")) else "o-"
        ax.errorbar(jsd.mean().index, jsd.mean(), jsd.std().fillna(0), fmt=style, label=sampler)
    ax.set(title=shape, yscale="log")
axes[0].set_ylabel("JSD to the exact target")
axes[1].legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
fig.savefig("results/discrepancy.png", dpi=150, bbox_inches="tight")
