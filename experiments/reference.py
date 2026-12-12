# the targets the evaluation compares with. python reference.py computes them and writes results/reference.npz
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import jensenshannon

from curve import CAPS, HALF_WIDTH, LENGTH, feasible, point, project, score, speed

# the allowed regions as (first angle, width in angle, number of cells). the cells of a region have equal length
REGIONS = {"whole": [(0, 2 * np.pi, 200)]}
for scenario, directions in CAPS.items():
    REGIONS[scenario] = [(direction - HALF_WIDTH, 2 * HALF_WIDTH, 100) for direction in directions]

FINE_GRID = np.linspace(0, 2 * np.pi, 400001)
# length of curve from angle 0 to each angle of the fine grid
ARC = {shape: np.concatenate([[0], np.cumsum(speed((FINE_GRID[:-1] + FINE_GRID[1:]) / 2, shape))]) * FINE_GRID[1] for shape in LENGTH}
TREES = {shape: cKDTree(point(np.arange(20000) * 2 * np.pi / 20000, shape)) for shape in LENGTH}


def along(theta, shape):
    # length of curve from angle 0 to angle theta, which may be negative or more than a full turn
    return np.interp(theta % (2 * np.pi), FINE_GRID, ARC[shape]) + ARC[shape][-1] * np.floor(theta / (2 * np.pi))


def place(theta, shape, scenario):
    # region of each angle (-1 outside the regions) and its cell, numbered through the regions
    region = np.full(len(theta), -1)
    cell = np.zeros(len(theta), int)
    first_cell = 0
    for k, (start, width, n_cells) in enumerate(REGIONS[scenario]):
        turn = (theta - start) % (2 * np.pi)
        inside = turn <= width
        fraction = (along(start + turn, shape) - along(start, shape)) / (along(start + width, shape) - along(start, shape))
        region[inside] = k
        cell[inside] = first_cell + np.minimum(fraction[inside] * n_cells, n_cells - 1).astype(int)
        first_cell += n_cells
    return region, cell


def nearest(x, shape):
    # where the evaluation puts a point of the box on the curve: the nearest of 20,000 points of the curve, moved
    # to the lowest point of the parabola through the squared distances at that point and its two neighbours
    h = 2 * np.pi / 20000
    i = TREES[shape].query(x, workers=-1)[1]
    d = [((point((i + k) * h, shape) - x) ** 2).sum(1) for k in [-1, 0, 1]]
    theta = ((i - (d[2] - d[0]) / np.maximum(d[2] - 2 * d[1] + d[0], 1e-300) / 2) * h) % (2 * np.pi)
    return theta, np.linalg.norm(point(theta, shape) - x, axis=1)


def target(shape, scenario, n):
    # mass of the target in every cell: score times speed, summed over n angles
    theta = (np.arange(n) + 0.5) * 2 * np.pi / n
    region, cell = place(theta, shape, scenario)
    mass = score(point(theta, shape), shape) * speed(theta, shape) * (region >= 0)
    return np.bincount(cell, mass, minlength=200) / mass.sum()


def ideal(shape, scenario, n):
    # what an exact sampler of the reward of the box sampler would give: over an n x n grid of the box, each point
    # weighted by its training reward (curve.project) and counted in the cell the evaluation puts it in (nearest).
    # the shares of the cells sum to the acceptance, a little below 1 because the 1e-4 gate lets a little through
    side = (np.arange(n) + 0.5) / n * 2 - 1
    mass, total = np.zeros(200), 0
    for rows in np.array_split(side, n // 100):
        x = np.stack(np.meshgrid(side, rows), -1).reshape(-1, 2)
        theta, distance = project(x, shape)
        z = point(theta, shape)
        reward = score(z, shape) * np.exp(-(distance**2) / (2 * 0.1**2)) * np.where(feasible(z, scenario), 1, 1e-4)
        region, cell = place(nearest(x, shape)[0], shape, scenario)
        mass += np.bincount(cell, reward * (region >= 0), minlength=200)
        total += reward.sum()
    return mass / total


def settle(f, n):
    # doubles the resolution n until no cell moves by more than 1e-4 and the total variation is at most 1e-3
    old = f(n)
    while True:
        n = 2 * n
        new = f(n)
        change = abs(new - old)
        print("   resolution %d: largest change of a cell %.1e, total variation %.1e" % (n, change.max(), change.sum() / 2), flush=True)
        if change.max() <= 1e-4 and change.sum() / 2 <= 1e-3:
            return new
        old = new


def measure(theta, shape, scenario, goal):
    # the samples at the angles theta against a goal over the cells. the JSD (natural log) of the accepted samples is
    # split into a part from the shares of the regions and a part from inside them. also returns the share of the
    # accepted samples in every cell
    region, cell = place(theta, shape, scenario)
    accepted = region >= 0
    if not accepted.any():
        undefined = dict.fromkeys(["jsd", "tv", "mass_error", "jsd_split", "jsd_inside", "jsd_region1", "jsd_region2"], np.nan)
        return {"acceptance": 0.0, "accepted": 0, "raw_region1": 0.0, "raw_region2": 0.0, **undefined}, np.zeros(200)
    k = len(REGIONS[scenario])
    p = np.bincount(cell[accepted], minlength=200) / accepted.sum()
    goal = goal / goal.sum()
    shares, goal_shares = p.reshape(k, -1).sum(1), goal.reshape(k, -1).sum(1)
    jsd = jensenshannon(p, goal) ** 2
    jsd_split = jensenshannon(shares, goal_shares) ** 2
    jsd_regions = [jensenshannon(a, b) ** 2 for a, b in zip(p.reshape(k, -1), goal.reshape(k, -1))] + [np.nan] * (2 - k)
    raw = np.bincount(region[accepted], minlength=2) / len(theta)
    return {"acceptance": accepted.mean(), "accepted": accepted.sum(), "raw_region1": raw[0], "raw_region2": raw[1],
            "jsd": jsd, "tv": abs(p - goal).sum() / 2, "mass_error": abs(shares - goal_shares).max(),
            "jsd_split": jsd_split, "jsd_inside": jsd - jsd_split, "jsd_region1": jsd_regions[0], "jsd_region2": jsd_regions[1]}, p


def noise(n, goal, rng):
    # the JSD that n samples of the goal itself show: mean and 95% point of 200 draws
    if n == 0:
        return [np.nan, np.nan]
    goal = goal / goal.sum()
    draws = [jensenshannon(rng.multinomial(n, goal) / n, goal) ** 2 for _ in range(200)]
    return [np.mean(draws), np.quantile(draws, 0.95)]


if __name__ == "__main__":
    arrays = {}
    for shape, scenario in [("ellipse", "whole"), ("flower", "A"), ("flower", "B")]:
        print(shape, scenario)
        arrays["target_" + scenario] = settle(lambda n: target(shape, scenario, n), 250000)
        box = settle(lambda n: ideal(shape, scenario, n), 1000)
        arrays["ideal_" + scenario], arrays["ideal_acceptance_" + scenario] = box / box.sum(), box.sum()
    np.savez("results/reference.npz", **arrays)
