# how C and C-local move along the curve: 1,000 trajectories without random actions from the last state of every
# run on the ellipse and on B. writes results/movement.csv and the trajectories in results/movement.npz
import glob

import numpy as np
import pandas as pd
import torch
from gflownet import gflownet
from gflownet.utils.common import load_gflownet_from_rundir

from curve import LENGTH, feasible, point
from reference import along

rows, paths = [], {}
for run in sorted(glob.glob("runs/ellipse/C*/seed*") + glob.glob("runs/B/C*/seed*")):
    stage, sampler, seed = run.split("/")[-3:]
    gfn, config = load_gflownet_from_rundir(run, load_last_checkpoint=False)
    shape, scenario = config.proxy.shape, config.proxy.scenario
    gfn.forward_policy.model.load_state_dict(torch.load(sorted(glob.glob(run + "/ckpts/*.ckpt"))[-1])["forward"])
    torch.manual_seed(int(seed[4:]))
    gfn.random_action_prob = 0
    # the sampling of the library: forward trajectories only
    batch = gflownet.GFlowNetAgent.sample_batch(gfn, n_forward=1000)[0]
    states = np.array(batch.get_states(policy=False))
    parents = np.array(batch.get_parents(policy=False))
    actions = np.array(batch.get_actions())[:, 0]
    trajectory = np.array(batch.get_trajectory_indices(consecutive=True))

    # for each trajectory, the angle before each of its five steps and the step. a state is [angle, steps made],
    # and the stop action is infinite
    is_step = ~np.isinf(actions)
    number = states[is_step, 1].astype(int) - 1
    start, step = np.zeros((1000, 5)), np.zeros((1000, 5))
    start[trajectory[is_step], number], step[trajectory[is_step], number] = parents[is_step, 0], actions[is_step]
    covered = abs(along(start + step, shape) - along(start, shape)) / LENGTH[shape]

    # is the point allowed where the first step lands, and at five points along each later step
    along_later_steps = (start[:, 1:, None] + np.arange(1, 6) / 5 * step[:, 1:, None]).reshape(1000, 20)
    z = point(np.column_stack([start[:, 1], along_later_steps]).ravel(), shape)
    allowed = feasible(z, scenario).reshape(1000, 21)
    # steps are shares of the length of the curve
    rows.append({
        "stage": stage, "sampler": sampler, "seed": seed,
        "first_step": covered[:, 0].mean(), "later_step": covered[:, 1:].mean(), "later_step_max": covered[:, 1:].max(),
        "landing_allowed": allowed[:, 0].mean(), "all_later_points_allowed": allowed[:, 1:].all(1).mean(),
        "end_allowed": allowed[:, -1].mean()})
    paths["%s_%s_%s" % (stage, sampler, seed)] = np.column_stack([start, start[:, 4] + step[:, 4]])

pd.DataFrame(rows).to_csv("results/movement.csv", index=False)
np.savez("results/movement.npz", **paths)
