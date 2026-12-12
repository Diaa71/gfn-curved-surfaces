
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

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

NAME = {
    "P": "P: box, then nearest point",
    "Clocal": "C-local: one angle step, four short ones"
}
MARK = {"seed301": "o", "seed302": "s", "seed303": "^"}

df = pd.concat([pd.read_csv(f"results/{stage}.csv") for stage in ["ellipse", "A", "B"]])

a_on_b = (df.stage == "A") & (df.scenario == "B")
b_start = df[a_on_b & (df.mark == df[df.stage == "A"].mark.max())].assign(stage="B", mark=0, updates=0, rewards=0)

df = pd.concat([df[~a_on_b], b_start]).sort_values(["stage", "sampler", "seed", "mark"])
df["share2"] = df.raw_region2 / df.acceptance


def seed_handles():
    return [plt.Line2D([], [], color=GREY, marker=m, linestyle="", label=seed.replace("seed", "seed ")) for seed, m in MARK.items()]

# local-search comparisons at the same reward budgets
ls_dir = Path("results/local_search")

if (ls_dir / "ellipse.csv").exists() and (ls_dir / "B.csv").exists():
    samplers = ["P", "Clocal"]
    baseline_ls = df[df.stage.isin(["ellipse", "B"]) & df.sampler.isin(samplers)]
    search = pd.concat([pd.read_csv(ls_dir / f"{stage}.csv") for stage in ["ellipse", "B"]])

    # both methods start B from the same final A checkpoint
    if not ((search.stage == "B") & (search.mark == 0)).any():
        search = pd.concat([search, baseline_ls[(baseline_ls.stage == "B") & (baseline_ls.mark == 0)]])

    search["share2"] = search.raw_region2 / search.acceptance

    keys = ["stage", "sampler", "seed", "mark"]
    metrics = ["acceptance", "jsd", "mass_error"]
    columns = keys + ["rewards", "updates", "share2"] + metrics

    ls_pair = baseline_ls[columns].merge(search[columns], on=keys, suffixes=("_baseline", "_ls"), validate="one_to_one")
    ls_pair = ls_pair.sort_values(keys)

    assert len(ls_pair) == 48, "Expected 48 paired local-search measurements"

    for metric in metrics:
        ls_pair[f"{metric}_change"] = ls_pair[f"{metric}_ls"] - ls_pair[f"{metric}_baseline"]

    ls_pair.to_csv(ls_dir / "paired_comparison.csv", index=False)

    final = ls_pair[ls_pair.mark == ls_pair.groupby("stage").mark.transform("max")].copy()
    final.to_csv(ls_dir / "final_comparison.csv", index=False)

    metric_columns = [f"{metric}_{mode}" for metric in metrics for mode in ["baseline", "ls"]]

    ls_pair.groupby(["stage", "sampler", "mark"])[metric_columns].mean().to_csv(ls_dir / "mean_comparison.csv")
    final.groupby(["stage", "sampler"])[metric_columns].agg(["mean", "std"]).to_csv(ls_dir / "final_summary.csv")

    # distributional accuracy with and without local search
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharey="row")

    panels = [
        ("ellipse", "jsd", "JSD to the target\nellipse, whole curve"),
        ("B", "jsd", "JSD to the target\nflower, scenario B"),
        ("B", "mass_error", "error of the region shares\nflower, scenario B")
    ]

    for row, (stage, metric, label) in zip(axes, panels):
        for ax, mode in zip(row, ["baseline", "ls"]):
            data = ls_pair[ls_pair.stage == stage]

            for (sampler, seed), d in data.groupby(["sampler", "seed"]):
                ax.plot(d[f"rewards_{mode}"], d[f"{metric}_{mode}"], "-", marker=MARK[seed], color=COLOR[sampler])

            ax.axhline(0.02 if metric == "jsd" else 0.05, color=GREY, linestyle="--", linewidth=0.8)

            if metric == "jsd":
                noise = baseline_ls[baseline_ls.stage == stage].groupby("mark").jsd_noise.mean()
                rewards = data.groupby("mark")[f"rewards_{mode}"].mean()
                ax.plot(rewards, noise.reindex(rewards.index), color=GREY, linestyle=":", linewidth=1)
                ax.set_yscale("log")
            else:
                ax.set_yscale("symlog", linthresh=1e-4)

            ax.set_xlabel("rewards computed in training")

        row[0].set_ylabel(label)

    axes[0, 0].set_title("without local search", loc="left", fontsize=9)
    axes[0, 1].set_title("with local search", loc="left", fontsize=9)

    handles = [plt.Line2D([], [], color=COLOR[s], label=NAME[s]) for s in samplers]

    fig.text(0.01, 0.995, "dashed: accuracy criteria (0.02 for JSD, 0.05 for mass error). dotted: finite-sample JSD reference", va="top", fontsize=8)
    fig.legend(handles=handles + seed_handles(), loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(ls_dir / "local_search_comparison.png", dpi=150)
    fig.savefig(ls_dir / "local_search_comparison.pdf")
    plt.close(fig)


    # probability assigned to the newly allowed region in B
    target_share = reference["target_B"].reshape(2, 100).sum(1)[1]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5), sharey=True, sharex=True)

    for row, sampler in zip(axes, samplers):
        for ax, seed in zip(row, MARK):
            data = ls_pair[(ls_pair.stage == "B") & (ls_pair.sampler == sampler) & (ls_pair.seed == seed)]

            for mode in ["baseline", "ls"]:
                line, face = ("-", COLOR[sampler]) if mode == "baseline" else ("--", "#fcfcfb")
                ax.plot(data[f"rewards_{mode}"] / 1e6, data[f"share2_{mode}"], line, marker=MARK[seed], color=COLOR[sampler], markerfacecolor=face)

            ax.axhline(target_share, color=BLACK, linestyle=":", linewidth=0.8)
            ax.set_title(f"{sampler.replace('Clocal', 'C-local')}, {seed.replace('seed', 'seed ')}", loc="left", fontsize=9)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 0.5, 1, 2])

        row[0].set_ylabel("share of feasible samples\nin the second region")

    for ax in axes[-1]:
        ax.set_xlabel("million rewards computed on B")

    handles = [
        plt.Line2D([], [], color=GREY, marker="o", label="without local search"),
        plt.Line2D([], [], color=GREY, marker="o", markerfacecolor="#fcfcfb", linestyle="--", label="with local search"),
        plt.Line2D([], [], color=BLACK, linestyle=":", label="target")
    ]

    fig.legend(handles=handles, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(ls_dir / "region_shares.png", dpi=150)
    plt.close(fig)


# backtracking-depth comparison
depth_dir = Path("results/local_search/depth_comparison")
modes = ["off", "k1", "k2"]

if all((depth_dir / mode / f"{stage}.csv").exists() for mode in modes for stage in ["ellipse", "B"]):
    depth = pd.concat([
        pd.read_csv(depth_dir / mode / f"{stage}.csv").assign(mode=mode)
        for mode in modes for stage in ["ellipse", "B"]
    ])

    columns = ["stage", "sampler", "mode", "seed", "mark", "rewards", "updates", "acceptance", "jsd", "mass_error"]
    depth[columns].sort_values(["stage", "sampler", "mark", "mode"]).to_csv(depth_dir / "comparison.csv", index=False)

    stats = []

    for mode in ["k1", "k2"]:
        for stage in ["ellipse", "B"]:
            for sampler in ["P", "Clocal"]:
                data = pd.read_csv(depth_dir / mode / f"{stage}_{sampler}_search_stats.tsv", sep="\t")
                final = data.iloc[-1].to_dict()
                final.update(mode=mode, stage=stage, sampler=sampler)

                if "source_jump_rate" not in final:
                    final["source_jump_rate"] = final["source_jumps"] / final["attempted"]

                stats.append(final)

    pd.DataFrame(stats).to_csv(depth_dir / "search_stats.csv", index=False)