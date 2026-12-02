import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from curves import point, score

curves = [("ellipse", 1), ("ellipse", 2), ("ellipse", 4), ("flower", 3), ("flower", 5), ("flower", 8)]
samplers = ["construction", "construction_nostretch", "correction", "correction_projected"]
df = pd.read_csv("results/results.csv")
dens = pd.read_csv("results/density.csv", header=None)
theta = np.linspace(0, 2 * np.pi, 2000)
angle = (np.arange(100) + 0.5) * 2 * np.pi / 100

# the curves and the score
plt.figure(figsize=(12, 8))
for i, (shape, level) in enumerate(curves):
    xy = point(theta, shape, level)
    plt.subplot(2, 3, i + 1)
    plt.scatter(xy[:, 0], xy[:, 1], c=score(xy, shape, level), s=2)
    plt.title(shape + str(level))
    plt.gca().set_aspect("equal")
    plt.xlim(-1, 1)
    plt.ylim(-1, 1)
plt.savefig("results/curves.png", dpi=150, bbox_inches="tight")

# density over the angle, mean over seeds
plt.figure(figsize=(16, 8))
for i, (shape, level) in enumerate(curves):
    d = dens[dens[0] == shape + str(level)]
    plt.subplot(2, 3, i + 1)
    for s in samplers:
        plt.plot(angle, d[d[1] == s].iloc[:, 3:].mean(), lw=1, label=s)
    plt.plot(angle, d[d[1] == "exact"].iloc[0, 3:], "k", lw=2, label="exact")
    plt.title(shape + str(level))
    plt.xlabel("angle")
    if i == 0:
        plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/density.png", dpi=150)

# jsd for each curve
plt.figure(figsize=(12, 4.5))
for i, shape in enumerate(["ellipse", "flower"]):
    plt.subplot(1, 2, i + 1)
    part = df[df.curve.str.startswith(shape)]
    for s in df.sampler.unique():
        g = part[part.sampler == s].groupby("curve").jsd
        plt.errorbar(g.mean().index, g.mean(), g.std().fillna(0), fmt="o-" if s in samplers else "--", label=s)
    plt.yscale("log")
    plt.title(shape)
    plt.ylabel("JSD to the exact target")
plt.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
plt.savefig("results/discrepancy.png", dpi=150, bbox_inches="tight")
