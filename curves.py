import numpy as np
from scipy.spatial import cKDTree
from gflownet.proxy.base import Proxy
from gflownet.utils.common import tfloat

# bumps of the score (angle, height)
PEAKS = np.array([0.0, 1.5, 3.0, 4.5])
HEIGHTS = np.array([1.0, 0.5, 0.8, 0.3])


def point(theta, shape, level):
    if shape == "ellipse":
        r = 0.75 / np.sqrt(np.cos(theta) ** 2 + (level * np.sin(theta)) ** 2)
    else:
        r = 0.6 * (1 + 0.25 * np.cos(level * theta))
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=-1)


def speed(theta, shape, level):
    h = 1e-5
    dx = point(theta + h, shape, level) - point(theta - h, shape, level)
    return np.linalg.norm(dx, axis=-1) / (2 * h)


def score(x, shape, level):
    q = 0.05
    for c, a in zip(point(PEAKS, shape, level), HEIGHTS):
        q = q + a * np.exp(-((x - c) ** 2).sum(-1) / (2 * 0.1**2))
    return q


def project(x, shape, level):
    theta = np.linspace(0, 2 * np.pi, 20000)
    dist, i = cKDTree(point(theta, shape, level)).query(x)
    return theta[i], dist


class OnCurve(Proxy):
    def __init__(self, shape, level, stretch=True, **kwargs):
        super().__init__(**kwargs)
        self.shape = shape
        self.level = level
        self.stretch = stretch

    def __call__(self, states):
        theta = states[:, 0].numpy()
        r = score(point(theta, self.shape, self.level), self.shape, self.level)
        if self.stretch:
            r = r * speed(theta, self.shape, self.level)
        return tfloat(r, device=self.device, float_type=self.float)


class NearCurve(Proxy):
    def __init__(self, shape, level, sigma=0.05, score_projected=False, **kwargs):
        super().__init__(**kwargs)
        self.shape = shape
        self.level = level
        self.sigma = sigma
        self.score_projected = score_projected

    def __call__(self, states):
        x = states.numpy()
        theta, dist = project(x, self.shape, self.level)
        if self.score_projected:
            x = point(theta, self.shape, self.level)
        r = score(x, self.shape, self.level) * np.exp(-(dist**2) / (2 * self.sigma**2))
        return tfloat(r, device=self.device, float_type=self.float)
