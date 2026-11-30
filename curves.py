import numpy as np
from scipy.spatial import cKDTree
from gflownet.proxy.base import Proxy
from gflownet.utils.common import tfloat

# the score has four bumps on the curve, at these angles
PEAKS = np.array([0.0, 1.5, 3.0, 4.5])
HEIGHTS = np.array([1.0, 0.5, 0.8, 0.3])


def point(theta, shape, level):
    # ellipse: level is the aspect ratio. flower: level is the number of petals
    if shape == "ellipse":
        r = 0.75 / np.sqrt(np.cos(theta) ** 2 + (level * np.sin(theta)) ** 2)
    else:
        r = 0.6 * (1 + 0.25 * np.cos(level * theta))
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=-1)


def speed(theta, shape, level):
    # length of curve per unit of angle
    h = 1e-5
    step = point(theta + h, shape, level) - point(theta - h, shape, level)
    return np.linalg.norm(step, axis=-1) / (2 * h)


def score(x, shape, level):
    q = 0.05
    for peak, height in zip(point(PEAKS, shape, level), HEIGHTS):
        q = q + height * np.exp(-((x - peak) ** 2).sum(-1) / (2 * 0.1**2))
    return q


def project(x, shape, level):
    # nearest point of the curve: returns its angle and the distance to it
    theta = np.linspace(0, 2 * np.pi, 20000)
    dist, i = cKDTree(point(theta, shape, level)).query(x)
    return theta[i], dist


class OnCurve(Proxy):
    # construction: the state is the angle of a point on the curve
    def __init__(self, shape, level, stretch=True, **kwargs):
        super().__init__(**kwargs)
        self.shape, self.level, self.stretch = shape, level, stretch

    def __call__(self, states):
        theta = states[:, 0].numpy()
        r = score(point(theta, self.shape, self.level), self.shape, self.level)
        if self.stretch:
            r = r * speed(theta, self.shape, self.level)
        return tfloat(r, device=self.device, float_type=self.float)


class NearCurve(Proxy):
    # correction: the state is a point in the box [-1, 1]^2
    def __init__(self, shape, level, sigma=0.05, score_projected=False, **kwargs):
        super().__init__(**kwargs)
        self.shape, self.level, self.sigma, self.score_projected = shape, level, sigma, score_projected

    def __call__(self, states):
        x = states.numpy()
        theta, dist = project(x, self.shape, self.level)
        if self.score_projected:
            x = point(theta, self.shape, self.level)
        r = score(x, self.shape, self.level) * np.exp(-(dist**2) / (2 * self.sigma**2))
        return tfloat(r, device=self.device, float_type=self.float)
