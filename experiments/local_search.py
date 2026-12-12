import numpy as np
import torch
import replay

from curve import point

class GFlowNetAgent(replay.GFlowNetAgent):

    def __init__(self, search_depth=1, search_refinements=1, search_anchors=1, **kwargs):
        """Set the depth, refinements, and number of anchors for local search."""
        super().__init__(**kwargs)
        if min(search_depth, search_refinements, search_anchors) < 1:
            raise ValueError("Search depth, refinements, and anchors must all be positive.")
        self.search_depth = search_depth
        self.search_refinements = search_refinements
        self.search_anchors = search_anchors
        self.search_stats = dict.fromkeys(("attempted", "source_jumps", "valid_proposals", "fresh_rewards", "cache_hits", "improved", "infeasible", "training_paths", "displacement_sum", "max_displacement"), 0)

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
        """Add local-search paths and record search statistics within the reward budget."""
        if not train:
            return super().sample_batch(n_forward=n_forward, train=False, **kwargs)
        batch, times, forward_endpoints = self._sample_baseline_training_batch(n_forward)
        self.proxy.look(batch.get_terminating_states(proxy=True))
        stats = self.search_stats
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
                    incumbent_state = self.env.states2proxy([incumbent])
                    incumbent_log_reward = self.proxy.look(incumbent_state)[0][0]
                    for _ in range(self.search_refinements):
                        if reward_limit is not None and self.proxy.count["rewards"] >= reward_limit:
                            break
                        stats["attempted"] += 1
                        candidate = self._propose_endpoint(incumbent, depth=self.search_depth)
                        if candidate is None:
                            stats["source_jumps"] += 1
                            continue

                        candidate_state = self.env.states2proxy([candidate])
                        previous_count = self.proxy.count["rewards"]
                        candidate_log_reward, feasible = self.proxy.look(candidate_state)[:, 0]
                        fresh_rewards = self.proxy.count["rewards"] - previous_count

                        stats["valid_proposals"] += 1
                        stats["fresh_rewards"] += fresh_rewards
                        stats["cache_hits"] += int(fresh_rewards == 0)
                        stats["infeasible"] += int(not feasible)

                        points = torch.cat((incumbent_state, candidate_state)).numpy()
                        if points.shape[1] == 1:
                            points = point(points[:, 0], self.proxy.shape)
                        displacement = float(np.linalg.norm(points[1] - points[0]))
                        stats["displacement_sum"] += displacement
                        stats["max_displacement"] = max(stats["max_displacement"], displacement)

                        proposals.append(candidate)
                        if candidate_log_reward > incumbent_log_reward:
                            stats["improved"] += 1
                            incumbent = candidate
                            incumbent_state = candidate_state
                            incumbent_log_reward = candidate_log_reward

                if proposals:
                    masks = {"collect_forwards_masks": True, "collect_backwards_masks": self.collect_backwards_masks}
                    environments = [self.env.copy() for _ in proposals]
                    batch.merge(self._sample_backward_batch(proposals, environments, masks, times))
                    stats["training_paths"] += len(proposals)
                self.rng_states["search"] = torch.get_rng_state()

        self.actions += len(batch)
        return batch, times