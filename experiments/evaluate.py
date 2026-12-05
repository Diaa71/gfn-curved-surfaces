# scores every saved state of the runs of one stage: evaluate.py <ellipse|A|B> [folder of the runs]
# the runs of runs/ are written to results/, the runs of another folder to that folder
import glob
import sys

import numpy as np
import pandas as pd
import torch
from gflownet.utils.common import load_gflownet_from_rundir

from curve import feasible, point, score
from reference import measure, nearest, noise

COUNTERS = ["mark", "updates", "rewards", "scores", "projections", "constraint", "actions", "seconds", "logZ", "memory_mb"]
stage = sys.argv[1]
runs = sys.argv[2] if len(sys.argv) > 2 else "runs"
out = "results" if runs == "runs" else runs
reference = np.load("results/reference.npz")
rng = np.random.default_rng(0)

rows, cells = [], {}
for run in sorted(glob.glob("%s/%s/*/seed*" % (runs, stage))):
    sampler, seed = run.split("/")[-2:]
    gfn, config = load_gflownet_from_rundir(run, load_last_checkpoint=False)
    shape = config.proxy.shape
    torch.manual_seed(int(seed[4:]))
    marks = np.loadtxt(run + "/marks.txt", ndmin=2)
    for counters in marks:
        mark = counters[0]
        if stage == "B" and mark == 0:
            # the last state of the A run, which is scored on B with the A runs
            continue
        gfn.forward_policy.model.load_state_dict(torch.load("%s/ckpts/%07d.ckpt" % (run, mark))["forward"])
        # 50,000 samples of the last state and 20,000 of the others, without random actions
        batches = 5 if mark == marks[-1, 0] else 2
        x = np.concatenate([gfn.sample_batch(n_forward=10000, train=False)[0].get_terminating_states(proxy=True).numpy() for _ in range(batches)])
        if x.shape[1] == 1:
            theta, distance = x[:, 0], np.zeros(len(x))
        else:
            theta, distance = nearest(x, shape)
        z = point(theta, shape)
        # a state trained on A is also scored on B, where its B run starts
        for scenario in ["A", "B"] if stage == "A" else [config.proxy.scenario]:
            target = reference["target_" + scenario]
            measures, cells["%s_%s_%s_%d" % (sampler, seed, scenario, mark)] = measure(theta, shape, scenario, target)
            row = {"stage": stage, "sampler": sampler, "seed": seed, "scenario": scenario, "samples": len(x), **dict(zip(COUNTERS, counters)), **measures}
            row["jsd_noise"], row["jsd_noise95"] = noise(measures["accepted"], target, rng)
            # the box sampler is also compared with what an exact sampler of its own reward would give
            box = measure(theta, shape, scenario, reference["ideal_" + scenario])[0] if sampler == "P" else {}
            for name in ["jsd", "tv", "mass_error"]:
                row[name + "_ideal"] = box.get(name, np.nan)
            ok = feasible(z, scenario)
            row["score"] = score(z[ok], shape).mean() if ok.any() else np.nan
            row["off_curve"], row["off_curve_max"] = distance.mean(), distance.max()
            rows.append(row)

pd.DataFrame(rows).to_csv("%s/%s.csv" % (out, stage), index=False)
np.savez("%s/%s_cells.npz" % (out, stage), **cells)
