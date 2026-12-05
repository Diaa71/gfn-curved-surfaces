# the figures of results/ and restart_control/, drawn from the result tables
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reference import REGIONS

plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb", "text.color": "#0b0b0b",
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e1e0d9", "font.size": 9,
                     "lines.linewidth": 1.3, "lines.markersize": 4, "legend.frameon": False})
GREY, BLACK = "#52514e", "#0b0b0b"
COLOR = {"P": "#2a78d6", "C": "#eb6834", "Clocal": "#1baf7a"}
NAME = {"P": "P: box, then nearest point", "C": "C: five angle steps", "Clocal": "C-local: one angle step, four short ones"}
STAGE = {"ellipse": "ellipse, whole curve", "A": "flower, scenario A", "B": "flower, scenario B (after A)"}
SCENARIO = {"ellipse": "whole", "A": "A", "B": "B"}
MARK = {"seed301": "o", "seed302": "s", "seed303": "^"}
reference = np.load("results/reference.npz")

df = pd.concat([pd.read_csv("results/%s.csv" % stage) for stage in STAGE]).reset_index(drop=True)
# a B run starts from the last state of its A run, which the table of the A runs also scores on B
a_on_b = (df.stage == "A") & (df.scenario == "B")
b_start = df[a_on_b & (df.mark == df[df.stage == "A"].mark.max())].assign(stage="B", mark=0, updates=0, rewards=0)
df = pd.concat([df[~a_on_b], b_start]).sort_values(["stage", "sampler", "seed", "mark"])
df["share2"] = df.raw_region2 / df.acceptance
runs = df.groupby(["stage", "sampler", "seed"], sort=False)


def lines(ax, stage, x, y):
    for (run_stage, sampler, seed), d in runs:
        if run_stage == stage:
            ax.plot(d[x], d[y], "-", marker=MARK[seed], color=COLOR[sampler])


def seed_handles():
    return [plt.Line2D([], [], color=GREY, marker=m, linestyle="", label=seed.replace("seed", "seed ")) for seed, m in MARK.items()]


def legend(fig):
    handles = [plt.Line2D([], [], color=COLOR[s], label=NAME[s]) for s in COLOR]
    fig.legend(handles=handles + seed_handles(), loc="lower center", ncol=6)


# results/accuracy.png: distance to the target against rewards and updates
fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharey="row")
labels = {"rewards": "rewards computed in training", "updates": "updates"}
for row, stage in zip(axes, STAGE):
    for ax, x in zip(row, labels):
        lines(ax, stage, x, "jsd")
        ax.axhline(0.02, color=GREY, linestyle="--", linewidth=0.8)
        sample_reference = df[df.stage == stage].groupby("mark")[[x, "jsd_noise"]].mean()
        ax.plot(sample_reference[x], sample_reference.jsd_noise, color=GREY, linestyle=":", linewidth=1)
        ax.set_yscale("log")
        ax.set_xlabel(labels[x])
    row[0].set_ylabel("JSD to the target\n" + STAGE[stage])
fig.text(0.01, 0.995, "dashed: 0.02. dotted: finite-sample reference, the JSD of as many samples of the target itself (20,000, and 50,000 at the last state)", va="top", fontsize=8)
legend(fig)
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
fig.savefig("results/accuracy.png", dpi=150)

# results/flower.png: acceptance, share of the second region and the two parts of the JSD
fig, axes = plt.subplots(2, 4, figsize=(13, 6.5))
titles = {"acceptance": "share of samples that are feasible", "share2": "share of feasible samples in the second region",
          "jsd_split": "JSD from the split between regions", "jsd_inside": "JSD from inside the regions"}
for row, stage in zip(axes, ["A", "B"]):
    target_share = reference["target_" + stage].reshape(2, 100).sum(1)[1]
    for ax, y in zip(row, titles):
        lines(ax, stage, "rewards", y)
        ax.set_xlabel("rewards computed in training")
        ax.set_title(titles[y], loc="left", fontsize=9)
    row[0].set_ylabel(STAGE[stage])
    row[0].set_ylim(0, 1.02)
    row[1].axhline(target_share, color=BLACK, linestyle="--", linewidth=0.8)
    row[1].text(0, target_share, " target %.3f" % target_share, va="bottom", fontsize=8)
    row[1].set_ylim(0, 1)
    row[2].set_yscale("symlog", linthresh=1e-4)
    row[3].set_yscale("log")
legend(fig)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig("results/flower.png", dpi=150)

# results/paired.png: C-local minus C, seed by seed
wide = df.pivot_table(index=["stage", "seed", "mark"], columns="sampler", values=["jsd", "acceptance", "mass_error"])
pair = pd.DataFrame({k: wide[k]["Clocal"] - wide[k]["C"] for k in ["jsd", "acceptance", "mass_error"]}).reset_index()
pair.to_csv("results/paired.csv", index=False)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, stage in zip(axes, STAGE):
    for seed, d in pair[pair.stage == stage].groupby("seed"):
        ax.plot(d.mark, d.jsd, marker=MARK[seed], color=GREY, label=seed.replace("seed", "seed "))
    ax.axhline(0, color=BLACK, linewidth=0.8)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel("rewards computed in training")
    ax.set_title(STAGE[stage], loc="left", fontsize=9)
axes[0].set_ylabel("JSD of C-local minus JSD of C\n(below 0: C-local is closer to the target)")
axes[0].legend()
fig.tight_layout()
fig.savefig("results/paired.png", dpi=150)

# results/density.png: the feasible samples of the last states along the curve, against the target
fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharey="row", sharex="row")
for row, stage in zip(axes, STAGE):
    scenario = SCENARIO[stage]
    cells = np.load("results/%s_cells.npz" % stage)
    last = df[df.stage == stage].mark.max()
    for ax, sampler in zip(row, COLOR):
        for seed in MARK:
            ax.plot(cells["%s_%s_%s_%d" % (sampler, seed, scenario, last)], color=COLOR[sampler], linewidth=0.8)
        ax.plot(reference["target_" + scenario], color=BLACK, linewidth=1)
        if sampler == "P":
            ax.plot(reference["ideal_" + scenario], color=BLACK, linestyle=":", linewidth=1)
        if len(REGIONS[scenario]) > 1:
            ax.axvline(99.5, color=GREY, linewidth=0.8)
        ax.set_title(NAME[sampler] if stage == "ellipse" else "", loc="left", fontsize=9)
        ax.set_xlabel("cell along the curve" if stage == "ellipse" else "cell along the first region, then along the second")
    row[0].set_ylabel("share of feasible samples per cell\n" + STAGE[stage])
fig.text(0.01, 0.005, "black: target. dotted black: P's native target (an exact sampler of P's reward, put on the curve). colour: the last state of each of the three seeds", fontsize=8)
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig("results/density.png", dpi=150)

# results/targets.png: the target and the native target of P
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, stage in zip(axes, STAGE):
    ax.plot(reference["target_" + SCENARIO[stage]], color=BLACK, label="target")
    ax.plot(reference["ideal_" + SCENARIO[stage]], color=COLOR["P"], label="native target of P")
    ax.set_title(STAGE[stage].replace(" (after A)", ""), loc="left", fontsize=9)
    ax.set_xlabel("cell along the curve")
axes[0].set_ylabel("share per cell")
axes[0].legend()
fig.text(0.01, 0.01, "native target of P: what an exact sampler of P's reward gives once its points are put on the curve (feasible part)", fontsize=8)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig("results/targets.png", dpi=150)

# results/movement.png: 60 trajectories of seed 301 on B, and the size of the later steps of all of them
paths = np.load("results/movement.npz")
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, sampler in zip(axes, ["C", "Clocal"]):
    for start, width, n_cells in REGIONS["B"]:
        ax.axhspan(start, start + width, color="#e1e0d9")
    # the angle after each step. a step across angle 0 is drawn through the top or the bottom
    angles = np.unwrap(paths["B_%s_seed301" % sampler][:60], axis=1)
    ax.plot(np.arange(6), angles.T % (2 * np.pi), color=COLOR[sampler], linewidth=0.6, marker=".", markersize=3)
    ax.set_ylim(0, 2 * np.pi)
    ax.set_xlabel("steps made")
    ax.set_title(NAME[sampler], loc="left", fontsize=9)
axes[0].set_ylabel("angle on the flower (rad). grey: allowed in B")
for sampler in ["C", "Clocal"]:
    steps = [abs(np.diff(np.unwrap(paths[run], axis=1), axis=1))[:, 1:].ravel() for run in paths if run.startswith("B_%s_" % sampler)]
    axes[2].hist(np.concatenate(steps), bins=np.logspace(-5, np.log10(np.pi), 60), color=COLOR[sampler], alpha=0.7, label=sampler.replace("Clocal", "C-local"))
axes[2].axvline(0.10284258, color=BLACK, linestyle="--", linewidth=0.8)
axes[2].set_xscale("log")
axes[2].set_xlabel("size of a later step (rad). dashed: limit of C-local")
axes[2].set_ylabel("steps, all seeds on B")
axes[2].legend()
fig.tight_layout()
fig.savefig("results/movement.png", dpi=150)

# restart_control/compare.png: scenario B from the untrained state against the runs that continue from A,
# at the same number of rewards computed on B. both first states are in the table of the A runs, scored on B
a = pd.read_csv("results/A.csv")
a_on_b = a[a.scenario == "B"]
continued_start = a_on_b[a_on_b.mark == a_on_b.mark.max()].assign(mark=0, updates=0, rewards=0, seconds=0)
continued = pd.concat([continued_start, pd.read_csv("results/B.csv")]).assign(start="from A")
untrained = pd.concat([a_on_b[a_on_b.mark == 0], pd.read_csv("restart_control/B.csv")]).assign(start="untrained")
both = pd.concat([continued, untrained]).sort_values(["sampler", "seed", "start", "mark"])
both["percent"] = both.mark / 20000
both["share2"] = both.raw_region2 / both.acceptance
both["meets"] = (both.jsd <= 0.02) & (both.mass_error <= 0.05)
columns = ["sampler", "seed", "start", "percent", "rewards", "updates", "samples", "acceptance", "share2", "jsd", "mass_error", "jsd_split",
           "jsd_inside", "jsd_region1", "jsd_region2", "jsd_noise", "meets", "seconds"]
both[columns].to_csv("restart_control/compare.csv", index=False)

plt.rcParams["lines.markersize"] = 5
labels = {"acceptance": "share of samples that are feasible", "jsd": "JSD to the target (dashed: 0.02)",
          "mass_error": "error of the region shares (dashed: 0.05)", "jsd_inside": "JSD from inside the regions"}
dashed = {"jsd": 0.02, "mass_error": 0.05}
fig, axes = plt.subplots(4, 3, figsize=(11, 11.5), sharex=True, sharey="row")
for row, y in zip(axes, labels):
    for ax, sampler in zip(row, COLOR):
        for (seed, start), d in both[both.sampler == sampler].groupby(["seed", "start"]):
            line, face = ("-", COLOR[sampler]) if start == "from A" else ("--", "#fcfcfb")
            ax.plot(d.mark / 1e6, d[y], line, marker=MARK[seed], color=COLOR[sampler], markerfacecolor=face)
        if y != "acceptance":
            ax.set_yscale("log")
        if y in dashed:
            ax.axhline(dashed[y], color=GREY, linestyle="--", linewidth=0.8)
    row[0].set_ylabel(labels[y])
for ax, sampler in zip(axes[0], COLOR):
    ax.set_title(NAME[sampler], loc="left", fontsize=9)
    ax.set_ylim(0, 1.02)
for ax in axes[-1]:
    ax.set_xlabel("million rewards computed on B")
    ax.set_xticks([0, 0.5, 1, 2])
handles = [plt.Line2D([], [], color=GREY, marker="o", label="continues from the last A state (2.0 million rewards on A before)"),
           plt.Line2D([], [], color=GREY, marker="o", markerfacecolor="#fcfcfb", linestyle="--", label="from the untrained state")]
fig.legend(handles=handles + seed_handles(), loc="lower center", ncol=5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("restart_control/compare.png", dpi=150)
