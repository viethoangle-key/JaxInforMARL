"""Pair B1 with baseline on the same layouts, then check wall velocity on layout 0."""
import csv
from pathlib import Path
from statistics import mean

output = Path(__file__).resolve().parents[1] / "output"
roots = [output, output / "B1"]
arenas = {"nano": (0.05, 0.05, 0.001), "mini": (0.25, 0.25, 0.005),
          "small": (0.5, 0.5, 0.01), "large": (5.4, 6, 0.01)}


def read_runs(root, version, env):
    with (root / "benchmarks" / f"{version}_{env}.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    runs = {(r["deterministic"], int(r["layout"])): r for r in rows}
    assert len(runs) == len(rows) == 40
    return runs


def trace(root, version, env, mode):
    suffix = "" if mode == "True" else "-stochastic"
    path = root / "logs" / f"{version}_log-{env}-debug-agents{suffix}.txt"
    width, height, radius = arenas[env]
    last_hit = [False] * 3
    stationary = after_hit = outward = 0

    def vector(line, name):
        return [float(v) for v in line.split(name + "=[")[1].split("]")[0].split()]

    # Velocity is logged before the action. Check the next input for the same agent.
    with path.open() as handle:
        for line in handle:
            if " remaining=0 " in line:
                break
            if " agent=" not in line:
                continue
            i = int(line.split(" agent=")[1].split()[0])
            if last_hit[i]:
                after_hit += 1
                outward += any((p <= radius + 1e-5 and v < 0) or (p >= edge - radius - 1e-5 and v > 0)
                               for p, v, edge in zip(vector(line, "position"), vector(line, "velocity"), (width, height)))
            stationary += not any(vector(line, "displacement"))
            last_hit[i] = " boundary_hits=1 " in line
    return after_hit, outward, stationary


def compare():
    for env in arenas:
        for version in ("v208", "v214", "v225"):
            baseline, b1 = [read_runs(root, version, env) for root in roots]
            for mode in ("True", "False"):
                keys = [(mode, i) for i in range(20)]
                for key in keys:
                    assert all(baseline[key][k] == b1[key][k] for k in ("artifact", "scenario", "environment", "reachable"))

                # Compare time only where both runs completed the same layout.
                both = [k for k in keys if baseline[k]["completed"] == b1[k]["completed"] == "True"]
                row = dict(environment=env, version=version, deterministic=mode, both_completed=len(both))
                for label, root, runs in zip(("base", "b1"), roots, (baseline, b1)):
                    row[label + "_wins"] = sum(runs[k]["completed"] == "True" for k in keys)
                    for field in ("coverage_fraction", "boundary_hits", "obstacle_hits", "max_steps_without_progress"):
                        row[label + "_" + field] = mean(float(runs[k][field]) for k in keys)
                    row[label + "_paired_seconds_sum"] = sum(float(runs[k]["seconds_to_full"]) for k in both)
                    hits, outward, stationary = trace(root, version, env, mode)
                    row[label + "_trace_followups"] = hits
                    row[label + "_trace_outward"] = outward
                    row[label + "_trace_stationary"] = stationary
                yield row


if __name__ == "__main__":
    rows = list(compare())
    with (roots[1] / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
