import sys

import numpy as np
from scipy.spatial import cKDTree
from gflownet.envs.choice import Choice
from gflownet.envs.composite.stack import Stack
from gflownet.envs.cube import ContinuousCube
from gflownet.proxy.base import Proxy
from gflownet.utils.common import tfloat

# the curves and the score are in experiment_one
sys.path.append("../experiment_one")
from curves import PEAKS, point, score, speed

grid = np.linspace(0, 2 * np.pi, 20001)

# fraction of the curve length at each angle of the grid
def lengths(shape, level):
    s = np.concatenate([[0], np.cumsum(speed((grid[:-1] + grid[1:]) / 2, shape, level))])
    return s / s[-1]

# feasible arcs as (start, length), in fractions of the curve length
def arcs(shape, level, name):
    b = np.interp(PEAKS, grid, lengths(shape, level))
    if name == "one":
        start = (b[3] + 1) / 2
        return [(start, (b[2] + b[3]) / 2 + 1 - start)]
    if name == "valley":
        return [(x - 0.075, 0.15) for x in b[:3]]
    if name == "peak":
        return [(x, 0.15) for x in b[:3]]



# point at position u in [0, 1] along arc j
def on_arc(j, u, shape, level, name):
    a = np.array(arcs(shape, level, name))
    s = (a[j, 0] + u * a[j, 1]) % 1
    return point(np.interp(s, lengths(shape, level), grid), shape, level)


def project(x, shape, level, name):                    # nearest feasible point: arc, position on the arc, distance
    n = 10000
    u = np.linspace(0, 1, n)
    pts = [on_arc(j, u, shape, level, name) for j in range(len(arcs(shape, level, name)))]
    dist, i = cKDTree(np.concatenate(pts)).query(x)
    return i // n, u[i % n], dist

# the sampler picks an arc, then a position on it
class Arcs(Stack):
    def __init__(self, n_arcs, **kwargs):
        super().__init__(subenvs=(Choice(n_options=n_arcs), ContinuousCube(n_dim=1, n_comp=5)), **kwargs)


class OnArcs(Proxy):
    def __init__(self, shape, level, name, **kwargs):
        super().__init__(**kwargs)
        self.shape = shape
        self.level = level
        self.name = name

    def __call__(self, states):
        j = np.array([int(a) for a, b in states]) - 1
        u = (np.array([float(b) for a, b in states]) + 1) / 2
        length = np.array(arcs(self.shape, self.level, self.name))[j, 1]
        r = score(on_arc(j, u, self.shape, self.level, self.name), self.shape, self.level) * length
        return tfloat(r, device=self.device, float_type=self.float)


class NearArcs(Proxy):
    def __init__(self, shape, level, name, sigma, **kwargs):
        super().__init__(**kwargs)
        self.shape = shape
        self.level = level
        self.name = name
        self.sigma = sigma

    def __call__(self, states):
        j, u, dist = project(states.numpy(), self.shape, self.level, self.name)
        r = score(on_arc(j, u, self.shape, self.level, self.name), self.shape, self.level)
        r = r * np.exp(-(dist**2) / (2 * self.sigma**2))
        return tfloat(r, device=self.device, float_type=self.float)
