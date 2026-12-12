import numpy as np
import torch
from gflownet.envs.ctorus import ContinuousTorus
from gflownet.proxy.base import Proxy
from gflownet.utils.common import tfloat
from scipy.spatial import cKDTree

# length of each curve, and the largest length per unit of angle along it
LENGTH = {"ellipse": 3.63316808, "flower": 4.97884491}
TOP_SPEED = {"ellipse": np.sqrt(125 / 192), "flower": np.sqrt(15 / 16)}
# angles and heights of the four bumps of the score
PEAKS = np.array([0.0, 1.5, 3.0, 4.5])
HEIGHTS = np.array([1.0, 0.5, 0.8, 0.3])
# directions of the two allowed caps of the flower in each scenario. a cap has half width 0.45 rad
CAPS = {"A": [0, 1.5], "B": [1.5, 3]}
HALF_WIDTH = 0.45


def point(theta, shape):
    if shape == "ellipse":
        r = 0.75 / np.sqrt(np.cos(theta) ** 2 + (2 * np.sin(theta)) ** 2)
    else:
        r = 0.6 * (1 + 0.25 * np.cos(5 * theta))
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=-1)


def speed(theta, shape):
    # length of curve per unit of angle
    h = 1e-5
    return np.linalg.norm(point(theta + h, shape) - point(theta - h, shape), axis=-1) / (2 * h)


def score(x, shape):
    q = 0.05
    for centre, height in zip(point(PEAKS, shape), HEIGHTS):
        q = q + height * np.exp(-((x - centre) ** 2).sum(-1) / (2 * 0.1**2))
    return q


GRID = np.linspace(0, 2 * np.pi, 20000)
TREES = {shape: cKDTree(point(GRID, shape)) for shape in LENGTH}


def project(x, shape):
    # angle of the nearest of 20,000 points of the curve, and the distance to it
    distance, i = TREES[shape].query(x)
    return GRID[i], distance


def feasible(x, scenario):
    if scenario == "whole":
        return np.ones(len(x), bool)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    # each factor is negative inside its cap. the caps do not overlap, so the product is negative inside either
    b1, b2 = [np.cos(HALF_WIDTH) - unit @ [np.cos(a), np.sin(a)] for a in CAPS[scenario]]
    return b1 * b2 <= 0


class Reward(Proxy):
    def __init__(self, shape, scenario, **kwargs):
        super().__init__(**kwargs)
        self.shape = shape
        self.scenario = scenario
        # rewards already computed, so that an end state taken again from the bank is not computed or counted again
        self.memory = {}
        self.count = {"rewards": 0, "scores": 0, "projections": 0, "constraint": 0}

    def look(self, states):
        # log reward and feasibility of every state
        keys = [tuple(k) for k in states.tolist()]
        new = list(dict.fromkeys(k for k in keys if k not in self.memory))
        if new:
            if len(new[0]) == 1:
                # an angle: the point is on the curve, and the speed makes the density one per unit of length
                theta = np.array(new)[:, 0]
                x = point(theta, self.shape)
                log_reward = np.log(score(x, self.shape) * speed(theta, self.shape))
            else:
                # a point of the box: the score of its nearest curve point, times a band of width 0.1
                theta, distance = project(np.array(new), self.shape)
                x = point(theta, self.shape)
                log_reward = np.log(score(x, self.shape)) - distance**2 / (2 * 0.1**2)
                self.count["projections"] += len(new)
            ok = feasible(x, self.scenario)
            self.count["rewards"] += len(new)
            self.count["scores"] += len(new)
            self.count["constraint"] += len(new) * (self.scenario != "whole")
            # an infeasible end state keeps 1e-4 of its reward
            log_reward = log_reward + np.where(ok, 0, np.log(1e-4))
            self.memory.update(zip(new, zip(log_reward, ok)))
        return np.array([self.memory[k] for k in keys]).T

    def __call__(self, states):
        return tfloat(self.look(states)[0], device=self.device, float_type=self.float)


class Angles(ContinuousTorus):
    def _extract_vonmises_parameters(self, policy_outputs):
        # the concentration (every third output, as a log) is kept below 1000: without this the gated reward gives NaN
        top = torch.full_like(policy_outputs, torch.inf)
        top[:, 2::3] = np.log(1000 - self.vonmises_min_concentration)
        return super()._extract_vonmises_parameters(torch.minimum(policy_outputs, top))


class Local(Angles):
    # the first step is a whole angle u in [-pi, pi). each later step is u * width / pi, at most 2% of the curve
    def __init__(self, shape, **kwargs):
        super().__init__(**kwargs)
        assert self.n_dim == 1 and self.distr_type == "von_mises"
        self.width = 0.02 * LENGTH[shape] / TOP_SPEED[shape]

    def step_scale(self, states_from, is_backward):
        # a forward step from a state with t steps made is step t + 1. a backward step from it undoes step t
        steps_made = tfloat([s[-1] for s in states_from], float_type=self.float, device=self.device)
        scale = torch.full_like(steps_made, self.width / np.pi)
        scale[steps_made + (not is_backward) == 1] = 1
        return scale

    def sample_actions_batch(self, policy_outputs, mask=None, states_from=None, is_backward=False, **kwargs):
        actions = super().sample_actions_batch(policy_outputs, mask, states_from, is_backward, **kwargs)
        return [(a[0] * c,) for a, c in zip(actions, self.step_scale(states_from, is_backward).tolist())]

    def get_logprobs(self, policy_outputs, actions, mask, states_from=None, is_backward=False):
        scale = self.step_scale(states_from, is_backward)
        actions = tfloat(actions, float_type=self.float, device=self.device)
        logp = super().get_logprobs(policy_outputs, actions / scale[:, None], mask, states_from, is_backward)
        # change of variable for a real step. the stop action and the forced step back to the start keep 0
        is_step = torch.all(~mask, dim=1)
        logp = logp - torch.log(scale) * is_step
        # a short step longer than the width cannot happen (1e-9 is room for rounding)
        too_long = is_step & (scale < 1) & (actions[:, 0].abs() > self.width * (1 + 1e-9))
        return torch.where(too_long, -torch.inf, logp)
