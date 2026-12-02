import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sets = ["one", "valley", "peak"]
samplers = ["C", "P0.05", "P0.1", "R"]
dens = pd.read_csv("results/arcs_density.csv", header=None)

# share of the samples along the arcs, mean over seeds
plt.figure(figsize=(16, 8))
for i, curve in enumerate(["ellipse1", "flower5"]):
    for k, name in enumerate(sets):
        d = dens[(dens[0] == curve) & (dens[1] == name)].dropna(axis=1, how="all")
        x = 0.5 * np.arange(d.shape[1] - 4)
        plt.subplot(2, 3, 3 * i + k + 1)
        for s in samplers:
            plt.plot(x, d[d[2] == s].iloc[:, 4:].mean(), lw=1, label=s)
        plt.plot(x, d[d[2] == "exact"].iloc[0, 4:], "k", lw=2, label="exact")
        plt.yscale("log")
        plt.title(curve + ", " + name)
        plt.xlabel("position along the arcs (% of the curve length)")
        if i + k == 0:
            plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/arcs_density.png", dpi=150)
