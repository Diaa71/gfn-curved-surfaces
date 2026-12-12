import glob
import sys

import numpy as np
import pandas as pd
import torch
from gflownet.utils.common import load_gflownet_from_rundir

from reference import compare, noise
from torus import project, residual, score
from torus_reference import place

COUNTERS = ["mark", "updates", "rewards", "scores", "projections", "constraint", "actions", "seconds", "logZ", "memory_mb"]
stage = sys.argv[1]
runs = sys.argv[2] if len(sys.argv) > 2 else "runs"
out = "results_torus" if runs == "runs" else runs
reference = np.load("results_torus/reference.npz")
rng = np.random.default_rng(0)

rows, cells = [], {}
for run in sorted(glob.glob("%s/%s/*/seed*" % (runs, stage))):
    sampler, seed = run.split("/")[-2:]
    gfn, config = load_gflownet_from_rundir(run, load_last_checkpoint=False)
    torch.manual_seed(int(seed[4:]))
    marks = np.loadtxt(run + "/marks.txt", ndmin=2)
    
    for counters in marks:
        mark = counters[0]
        if stage == "torusB" and mark == 0:
            # the state the run starts from, which is scored on B with the A runs
            continue
        gfn.forward_policy.model.load_state_dict(torch.load("%s/ckpts/%07d.ckpt" % (run, mark))["forward"])
        # 50,000 samples of the last state and 20,000 of the others, without random actions
        batches = 5 if mark == marks[-1, 0] else 2
        
        x = np.concatenate([gfn.sample_batch(n_forward=10000, train=False)[0].get_terminating_states(proxy=True).numpy() for _ in range(batches)])
        
        if x.shape[1] == 2:
            u, v, distance = x[:, 0], x[:, 1], np.zeros(len(x))
        else:
            u, v, distance = project(x)

        for scenario in ["A", "B"] if stage == "torusA" else [config.proxy.scenario]:
            target = reference["target_" + scenario]
            n_regions = 1 if scenario == "whole" else 2
            
            measures, cells["%s_%s_%s_%d" % (sampler, seed, scenario, mark)] = compare(*place(u, v, scenario), target, n_regions)
            
            row = {"stage": stage, "sampler": sampler, "seed": seed, "scenario": scenario, "samples": len(x), **dict(zip(COUNTERS, counters)), **measures}
            
            row["jsd_noise"], row["jsd_noise95"] = noise(measures["accepted"], target, rng)

            box = compare(*place(u, v, scenario), reference["ideal_" + scenario], n_regions)[0] if sampler == "P" else {}
            
            for name in ["jsd", "tv", "mass_error"]:
            
                row[name + "_ideal"] = box.get(name, np.nan)
                
            ok = residual(u, v, scenario) <= 0
            
            row["score"] = score(u[ok], v[ok]).mean() if ok.any() else np.nan
            
            row["off_surface"], row["off_surface_max"] = distance.mean(), distance.max()
            
            rows.append(row)

pd.DataFrame(rows).to_csv("%s/%s.csv" % (out, stage), index=False)
np.savez("%s/%s_cells.npz" % (out, stage), **cells)
