import torch
import replay


class GFlowNetAgent(replay.GFlowNetAgent):

    def __init__(self, search_depth=1, search_refinements=1, search_anchors=1, **kwargs):
        """Set the depth, refinements, and number of anchors for local search."""
        super().__init__(**kwargs)
        if min(search_depth, search_refinements, search_anchors) < 1:
            raise ValueError("Search depth, refinements, and anchors must all be positive.")
        self.search_depth = search_depth
        self.search_refinements = search_refinements
        self.search_anchors = search_anchors

    @torch.no_grad()
    def _propose_endpoint(self, endpoint, depth):
        """Backtrack from an endpoint and sample a new ending."""
        if depth < 1:
            raise ValueError("Backtracking depth must be at least one.")
        env = self.env.copy().reset(0)
        env.set_state(endpoint, done=True)
        for step_number in range(depth + 1):
            actions, _, _ = self.sample_actions([env], backward=True, no_random=True)
            _, _, valid = self.step([env], actions, backward=True)
            if not valid[0]:
                raise RuntimeError("Local search sampled an invalid backward action.")
            if step_number == 0 and (env.done or not env.equal(env.state, endpoint)):
                raise RuntimeError("The first backward action must undo the stop without moving.")
            if env.equal(env.state, env.source):
                return None
        while not env.done:
            actions, _, _ = self.sample_actions([env], no_random=True)
            _, _, valid = self.step([env], actions)
            if not valid[0]:
                raise RuntimeError("Local search sampled an invalid forward action.")
        return env.state
    
    def sample_batch(self, n_forward=0, train=True, reward_limit=None, **kwargs):
        """Add backward training paths from proposals on randomly chosen forward anchors."""
        """Add local-search training paths without exceeding the reward budget."""
        if not train:
            return super().sample_batch(n_forward=n_forward, train=False, **kwargs)
        batch, times, forward_endpoints = self._sample_baseline_training_batch(n_forward)
        self.proxy.look(batch.get_terminating_states(proxy=True))
        if forward_endpoints:
            if "search" not in self.rng_states:
                search_seed = int(self.rng.integers(2**62))
                self.rng_states["search"] = torch.Generator().manual_seed(search_seed).get_state()
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(self.rng_states["search"])
                anchor_indices = torch.randperm(len(forward_endpoints))[:self.search_anchors].tolist()
                proposals = []
                for index in anchor_indices:
                    if reward_limit is not None and self.proxy.count["rewards"] >= reward_limit:
                        break
                    incumbent = forward_endpoints[index]
                    incumbent_log_reward = self.proxy.look(self.env.states2proxy([incumbent]))[0][0]
                    for _ in range(self.search_refinements):
                        if reward_limit is not None and self.proxy.count["rewards"] >= reward_limit:
                            break
                        candidate = self._propose_endpoint(incumbent, depth=self.search_depth)
                        if candidate is None:
                            continue
                        candidate_log_reward = self.proxy.look(self.env.states2proxy([candidate]))[0][0]
                        proposals.append(candidate)
                        if candidate_log_reward > incumbent_log_reward:
                            incumbent = candidate
                            incumbent_log_reward = candidate_log_reward
                if proposals:
                    masks = {"collect_forwards_masks": True, "collect_backwards_masks": self.collect_backwards_masks}
                    environments = [self.env.copy() for _ in proposals]
                    batch.merge(self._sample_backward_batch(proposals, environments, masks, times))
                self.rng_states["search"] = torch.get_rng_state()
        self.actions += len(batch)
        return batch, times