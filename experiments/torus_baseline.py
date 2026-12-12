
import numpy as np
import pandas as pd

from reference import compare, noise
from torus import R, area, r, residual, score
from torus_reference import place

reference = np.load("results_torus/reference.npz")
rng = np.random.default_rng(0)

rows = []
for scenario in ["whole", "A", "B"]:
    target = reference["target_" + scenario]
    top = 2.65 * r * (R + r)
    u, v, scores, kept_by_score, constraint = np.zeros(0), np.zeros(0), 0, 0, 0
    
    while len(u) < 50000:
        angles = rng.uniform(0, 2 * np.pi, (2, 100000))
        kept = rng.random(100000) < score(*angles) * area(angles[1]) / top
        angles = angles[:, kept]
        scores += 100000
        kept_by_score += kept.sum()
        
        constraint += kept.sum() * (scenario != "whole")
        angles = angles[:, residual(*angles, scenario) <= 0]
        
        u, v = np.concatenate([u, angles[0]]), np.concatenate([v, angles[1]])
        
    measures = compare(*place(u, v, scenario), target, 1 if scenario == "whole" else 2)[0]
    row = {"scenario": scenario, "scores": scores, "kept_by_score": kept_by_score, "constraint": constraint,
           "samples": len(u), "scores_per_sample": scores / len(u), "constraint_per_sample": constraint / len(u)}
    for name in ["jsd", "tv", "mass_error", "jsd_split", "jsd_inside"]:
        row[name] = measures[name]
    row["jsd_noise"], row["jsd_noise95"] = noise(len(u), target, rng)
    rows.append(row)

pd.DataFrame(rows).to_csv("results_torus/baseline.csv", index=False)
