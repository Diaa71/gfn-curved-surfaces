
import pandas as pd


def final(tables, out):

    rows = []
    for start, table in tables:
        d = pd.read_csv(table)
        # the table of the A runs also scores them on B, where the B runs start
        rows.append(d[(d.mark == d.mark.max()) & ~(d.stage.str.endswith("A") & (d.scenario == "B"))].assign(start=start))
    d = pd.concat(rows)
    d["meets"] = (d.jsd <= 0.02) & (d.mass_error <= 0.05)
    columns = ["stage", "start", "sampler", "seed", "rewards", "samples", "acceptance", "jsd", "mass_error", "meets", "jsd_noise", "jsd_ideal", "mass_error_ideal"]
    d[columns].to_csv(out, index=False)


def compare(a, continued, untrained, out):
    a = pd.read_csv(a)
    a_on_b = a[a.scenario == "B"]
    continued_start = a_on_b[a_on_b.mark == a_on_b.mark.max()].assign(mark=0, updates=0, rewards=0, seconds=0)
    continued = pd.concat([continued_start, pd.read_csv(continued)]).assign(start="from A")
    untrained = pd.concat([a_on_b[a_on_b.mark == 0], pd.read_csv(untrained)]).assign(start="untrained")
    both = pd.concat([continued, untrained]).sort_values(["sampler", "seed", "start", "mark"])
    both["percent"] = both.mark / 20000
    both["share2"] = both.raw_region2 / both.acceptance
    both["meets"] = (both.jsd <= 0.02) & (both.mass_error <= 0.05)
    columns = ["sampler", "seed", "start", "percent", "rewards", "updates", "samples", "acceptance", "share2", "jsd", "mass_error", "jsd_split",
               "jsd_inside", "jsd_region1", "jsd_region2", "jsd_noise", "meets", "seconds"]
    both[columns].to_csv(out, index=False)


final([("untrained", "results/ellipse.csv"), ("untrained", "results/A.csv"), ("from A", "results/B.csv"), ("untrained", "restart_control/B.csv")], "results/final.csv")
final([("untrained", "results_torus/torusU.csv"), ("untrained", "results_torus/torusA.csv"), ("from A", "results_torus/torusB.csv"),
       ("untrained", "restart_control/torusB.csv")], "results_torus/final.csv")
compare("results/A.csv", "results/B.csv", "restart_control/B.csv", "restart_control/compare.csv")
compare("results_torus/torusA.csv", "results_torus/torusB.csv", "restart_control/torusB.csv", "restart_control/torus_compare.csv")


df = pd.concat([pd.read_csv("results/%s.csv" % stage) for stage in ["ellipse", "A", "B"]]).reset_index(drop=True)


a_on_b = (df.stage == "A") & (df.scenario == "B")
b_start = df[a_on_b & (df.mark == df[df.stage == "A"].mark.max())].assign(stage="B", mark=0, updates=0, rewards=0)
df = pd.concat([df[~a_on_b], b_start]).sort_values(["stage", "sampler", "seed", "mark"])
wide = df.pivot_table(index=["stage", "seed", "mark"], columns="sampler", values=["jsd", "acceptance", "mass_error"])
pair = pd.DataFrame({k: wide[k]["Clocal"] - wide[k]["C"] for k in ["jsd", "acceptance", "mass_error"]}).reset_index()
pair.to_csv("results/paired.csv", index=False)
