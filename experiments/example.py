# loads a saved state, samples end states, walks each back to the start with the backward policy, builds the same
# trajectories again from the start, and prints log PF, log PB and log R of both, which agree.
# usage: example.py runs/A/Clocal/seed301/ckpts/2000000.ckpt
import sys

import torch
from gflownet.utils.batch import Batch, compute_logprobs_trajectories
from gflownet.utils.common import load_gflownet_from_rundir, tbool

state_file = sys.argv[1]
# the loader of the library does not know these saved states, so the model is loaded in two steps
gfn, config = load_gflownet_from_rundir(state_file.split("/ckpts")[0], load_last_checkpoint=False)
gfn.load_checkpoint(torch.load(state_file))
env, n = gfn.env, 3

ends = gfn.sample_batch(n_forward=n, train=False)[0].get_terminating_states()

# the first backward action only undoes the stop action, and the last one is the forced step back to the start
back = Batch(env=env, proxy=gfn.proxy, device=gfn.device, float_type=gfn.float)
envs = [env.copy().reset(i) for i in range(n)]
paths = [[] for _ in range(n)]
for e, end in zip(envs, ends):
    e.set_state(end, done=True)
while envs:
    actions, logprobs, logprobs_rev = gfn.sample_actions(envs, back, None, backward=True, no_random=True)
    envs, actions, valids = gfn.step(envs, actions, backward=True)
    back.add_to_batch(envs, actions, logprobs, logprobs_rev, valids, backward=True, train=True)
    for e, action in zip(envs, actions):
        paths[e.id].append(action)
    envs = [e for e in envs if not e.equal(e.state, e.source)]

# a batch takes the parent of a first forward transition to be the start, so a trajectory is built from the start
forward = Batch(env=env, proxy=gfn.proxy, device=gfn.device, float_type=gfn.float)
for i, path in enumerate(paths):
    e = env.copy().reset(i)
    for action in reversed(path):
        mask = tbool([e.get_mask_invalid_actions_forward()], device=gfn.device)
        logprob = env.get_logprobs(gfn.forward_policy(env.states2policy([e.state])), [action], mask, [e.state], False)
        e.step(action)
        forward.add_to_batch([e], [action], logprob, [None], [True], train=True)

for name, batch in [("sampled backward", back), ("built forward again", forward)]:
    with torch.no_grad():
        log_pf = compute_logprobs_trajectories(batch, forward_policy=gfn.forward_policy, backward=False)
        log_pb = compute_logprobs_trajectories(batch, backward_policy=gfn.backward_policy, backward=True)
        log_r = batch.get_terminating_rewards(log=True, sort_by="trajectory")
    print("%-20s log PF %s  log PB %s  log R %s" % (name, log_pf.numpy().round(6), log_pb.numpy().round(6), log_r.numpy().round(6)))
