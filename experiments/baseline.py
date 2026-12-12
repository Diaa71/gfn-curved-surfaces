# the targets sampled without training, by rejection: a uniform angle is kept with probability proportional to
# score * speed, and only the kept angles are asked for feasibility. writes results/baseline.csv
import numpy as np
import pandas as pd

from curve import TOP_SPEED, feasible, point, score, speed
from reference import measure, noise

reference = np.load("results/reference.npz")
rng = np.random.default_rng(0)

rows = []
for shape, scenario in [("ellipse", "whole"), ("flower", "A"), ("flower", "B")]:
    target = reference["target_" + scenario]
    # the score is at most 0.05 + 1 + 0.5 + 0.8 + 0.3, so this is above score * speed everywhere
    top = 2.65 * TOP_SPEED[shape]
    samples, scores, kept_by_score, constraint = np.zeros(0), 0, 0, 0
    while len(samples) < 5000:
        theta = rng.uniform(0, 2 * np.pi, 10000)
        x = point(theta, shape)
        kept = rng.random(10000) < score(x, shape) * speed(theta, shape) / top
        scores += 10000
        kept_by_score += kept.sum()
        constraint += kept.sum() * (scenario != "whole")
        samples = np.concatenate([samples, theta[kept][feasible(x[kept], scenario)]])
    measures = measure(samples, shape, scenario, target)[0]
    row = {"curve": shape, "scenario": scenario, "scores": scores, "kept_by_score": kept_by_score, "constraint": constraint,
           "samples": len(samples), "scores_per_sample": scores / len(samples), "constraint_per_sample": constraint / len(samples)}
    for name in ["jsd", "tv", "mass_error", "jsd_split", "jsd_inside"]:
        row[name] = measures[name]
    row["jsd_noise"], row["jsd_noise95"] = noise(len(samples), target, rng)
    rows.append(row)

pd.DataFrame(rows).to_csv("results/baseline.csv", index=False)
