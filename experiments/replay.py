from collections import deque

import torch
from gflownet import gflownet
from gflownet.utils.batch import Batch


# the library checks the name of the agent class, so a subclass keeps it
class GFlowNetAgent(gflownet.GFlowNetAgent):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # the feasible uniform end states found so far, the newest 2,000. nothing the sampler produces goes in
        self.bank = deque(maxlen=2000)
        self.envs = [self.env.copy() for _ in range(50)]
        self.actions = 0

    def parameters(self):
        # the library lists the layers shared by the two networks twice, and the optimizer would step them twice
        once = []
        for p in super().parameters():
            if all(p is not q for q in once):
                once.append(p)
        return once

    def sample_batch(self, n_forward=0, train=True, **kwargs):
        # a training batch: n_forward forward trajectories and 50 backward ones, from 25 uniform end states and
        # 25 end states of the bank (50 uniform ones while the bank is empty)
        if not train:
            return super().sample_batch(n_forward=n_forward, train=False, **kwargs)
        masks = {"collect_forwards_masks": True, "collect_backwards_masks": self.collect_backwards_masks}
        proxy = self.proxy

        torch.set_rng_state(self.rng_states["forward"])
        batch, times = super().sample_batch(n_forward=n_forward, **masks)
        self.rng_states["forward"] = torch.get_rng_state()

        # only the rewards of the bank are remembered from one update to the next
        in_bank = self.env.states2proxy(list(self.bank)).tolist() if self.bank else []
        proxy.memory = {tuple(k): proxy.memory[tuple(k)] for k in in_bank}

        n_uniform = 25 if self.bank else 50
        uniform_ends = self.env.get_uniform_terminating_states(n_uniform, int(self.uniform_rng.integers(2**62)))
        bank_ends = [self.bank[k] for k in self.bank_rng.integers(len(self.bank), size=25)] if self.bank else []
        is_feasible = proxy.look(self.env.states2proxy(uniform_ends))[1]
        self.bank.extend(end for end, ok in zip(uniform_ends, is_feasible) if ok)

        torch.set_rng_state(self.rng_states["backward"])
        back = Batch(env=self.env, proxy=proxy, device=self.device, float_type=self.float, **masks)
        envs = [env.reset(i) for i, env in enumerate(self.envs)]
        for env, end in zip(envs, uniform_ends + bank_ends):
            env.set_state(end, done=True)
        while envs:
            actions, logprobs, logprobs_rev = self.sample_actions(
                envs, back, None, backward=True, no_random=True, times=times,
                compute_reversed_logprobs=self.collect_reversed_logprobs)
            envs, actions, valids = self.step(envs, actions, backward=True)
            back.add_to_batch(envs, actions, logprobs, logprobs_rev, valids, backward=True, train=True)
            envs = [env for env in envs if not env.equal(env.state, env.source)]
        self.rng_states["backward"] = torch.get_rng_state()

        batch.merge(back)
        self.actions += len(batch)
        return batch, times
