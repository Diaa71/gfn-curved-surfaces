import numpy as np

import curve


R, r = 0.5, 0.25
PEAKS = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [5.2, 3.0]])
HEIGHTS = np.array([1.0, 0.5, 0.8, 0.3])
RADII = np.array([0.5, 1.0])
PATCHES = {"A": [0, 1], "B": [1, 2]}
WIDTH = [0.1 / np.sqrt(2) / (R + r), 0.1 / np.sqrt(2) / r]


def point(u, v):
    return np.stack([(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)], axis=-1)


def area(v):

    return r * (R + r * np.cos(v))


def project(x):
    # angles of the nearest point of the torus, and the distance to it
    u = np.arctan2(x[..., 1], x[..., 0]) % (2 * np.pi)
    from_circle = np.hypot(x[..., 0], x[..., 1]) - R
    return u, np.arctan2(x[..., 2], from_circle) % (2 * np.pi), abs(np.hypot(from_circle, x[..., 2]) - r)


def score(u, v):
    x = point(u, v)
    q = 0.05
    for centre, height in zip(point(*PEAKS.T), HEIGHTS):
        q = q + height * np.exp(-((x - centre) ** 2).sum(-1) / (2 * 0.1**2))
    return q


def offset(u, v, patch):
    du = (u - PEAKS[patch, 0] + np.pi) % (2 * np.pi) - np.pi
    dv = (v - PEAKS[patch, 1] + np.pi) % (2 * np.pi) - np.pi
    return du / RADII[0], dv / RADII[1]


def residual(u, v, scenario):

    if scenario == "whole":
        return np.full(np.shape(u), -1.0)
    return np.min([np.square(offset(u, v, patch)).sum(0) - 1 for patch in PATCHES[scenario]], axis=0)


class Reward(curve.Reward):
    def compute(self, x):
        if x.shape[1] == 2:
            u, v = x.T
            log_reward = np.log(score(u, v) * area(v))
        else:
            # a point of the box: the score of its nearest point of the torus, times a band of width 0.1
            u, v, distance = project(x)
            log_reward = np.log(score(u, v)) - distance**2 / (2 * 0.1**2)
            self.count["projections"] += len(x)
        return log_reward, residual(u, v, self.scenario) <= 0


class Local(curve.Local):
    def __init__(self, shape, **kwargs):
        super().__init__(width=WIDTH, **kwargs)
