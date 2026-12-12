
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb", "text.color": "#0b0b0b",
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
GREY, BLACK = "#52514e", "#0b0b0b"
COLOR = {"P": "#2a78d6", "C": "#eb6834", "Clocal": "#1baf7a"}
# the runs of a row: label, scenario, cells of their saved states, rewards of the last state
ROWS = [("Ellipse", "whole", "results/ellipse_cells.npz", 3000000),
        ("Flower A", "A", "results/A_cells.npz", 2000000),
        ("Flower B: continued", "B", "results/B_cells.npz", 2000000),
        ("Flower B: restart", "B", "restart_control/B_cells.npz", 2000000)]
reference = np.load("results/reference.npz")
edges = np.arange(201)

fig, axes = plt.subplots(4, 3, figsize=(8, 8), sharex=True, sharey="row")
for row, (label, scenario, file, last) in zip(axes, ROWS):
    cells = np.load(file)
    for ax, sampler in zip(row, COLOR):
        for seed in [301, 302, 303]:
            ax.stairs(cells["%s_seed%d_%s_%d" % (sampler, seed, scenario, last)], edges, baseline=None, color=COLOR[sampler], linewidth=0.6)
        ax.stairs(reference["target_" + scenario], edges, baseline=None, color=BLACK, linewidth=0.9)
        if sampler == "P":
            ax.stairs(reference["ideal_" + scenario], edges, baseline=None, color=BLACK, linestyle=":", linewidth=0.9)
        if scenario != "whole":
            # the two allowed regions of the flower have 100 bins each
            ax.axvline(100, color=GREY, linewidth=0.8)
    row[0].set_ylabel(label)
for ax, name in zip(axes[0], ["P", "C", "C-local"]):
    ax.set_title(name)
for ax in axes[-1]:
    ax.set_xlabel("Bin")
fig.supylabel("Probability per bin")
handles = [plt.Line2D([], [], color=GREY, linewidth=0.6, label="Three seeds"), plt.Line2D([], [], color=BLACK, linewidth=0.9, label="Target"),
           plt.Line2D([], [], color=BLACK, linestyle=":", linewidth=0.9, label="P's native target")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("results/density.png", dpi=200)
