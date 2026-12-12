import numpy as np

from reference import settle
from torus import PATCHES, PEAKS, RADII, R, area, offset, r, score


def place(u, v, scenario):

    if scenario == "whole":
        cell = (u / (2 * np.pi) * 24).astype(int) % 24 * 12 + (v / (2 * np.pi) * 12).astype(int) % 12
        return np.zeros(len(u), int), cell
    region = np.full(len(u), -1)
    cell = np.zeros(len(u), int)
    for k, patch in enumerate(PATCHES[scenario]):
        du, dv = offset(u, v, patch)
        inside = du**2 + dv**2 - 1 <= 0
        i, j = [np.clip((d + 1) * 6, 0, 11).astype(int) for d in (du, dv)]
        region[inside] = k
        cell[inside] = (k * 144 + i * 12 + j)[inside]
    return region, cell


def integrate(density, scenario, n):
    # mass of every cell: the density per unit of the two angles, summed over n x n angles inside each cell
    share = lambda cells: (np.arange(cells * n) + 0.5) / (cells * n)
    if scenario == "whole":
        grids = [(2 * np.pi * share(24), 2 * np.pi * share(12))]
    else:
        grids = [[PEAKS[patch, i] + (2 * share(12) - 1) * RADII[i] for i in (0, 1)] for patch in PATCHES[scenario]]
    mass = np.zeros(288)
    for us, vs in grids:
        for rows in np.array_split(us, len(us) // 48):
            u, v = [a.ravel() % (2 * np.pi) for a in np.meshgrid(rows, vs, indexing="ij")]
            region, cell = place(u, v, scenario)
            mass += np.bincount(cell, density(u, v) * (region >= 0), minlength=288) * (us[1] - us[0]) * (vs[1] - vs[0])
    return mass


def band(u, v):

    wall = 1 / np.maximum(abs(np.cos(u)), abs(np.sin(u)))
    with np.errstate(divide="ignore"):
        reach = np.minimum(np.where(np.cos(v) > 0, wall - R, R) / abs(np.cos(v)), 1 / abs(np.sin(v)))
    nodes, weights = np.polynomial.legendre.leggauss(64)
    t = reach * (nodes[:, None] + 1) / 2
    return (weights[:, None] * np.exp(-((t - r) ** 2) / (2 * 0.1**2)) * t * (R + t * np.cos(v))).sum(0) * reach / 2


def target(scenario, n):

    mass = integrate(lambda u, v: score(u, v) * area(v), scenario, n)
    return mass / mass.sum()


def ideal(scenario, n):
    # what an exact sampler of the reward of the box sampler would give, counted in the cell of the nearest point of the torus. 
    reward = lambda u, v: score(u, v) * band(u, v)
    mass = integrate(reward, scenario, n)
    outside = integrate(reward, "whole", n).sum() - mass.sum()
    return mass / (mass.sum() + 1e-4 * outside)


if __name__ == "__main__":
    arrays = {}
    for scenario in ["whole", "A", "B"]:
        print(scenario)
        arrays["target_" + scenario] = settle(lambda n: target(scenario, n), 10)
        box = settle(lambda n: ideal(scenario, n), 10)
        arrays["ideal_" + scenario], arrays["ideal_acceptance_" + scenario] = box / box.sum(), box.sum()
    np.savez("results_torus/reference.npz", **arrays)
