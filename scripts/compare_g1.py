"""Compare train_b1.sh and train_b1_g1.sh after collecting both sets of CSVs in output/G1/benchmarks."""
import argparse
import csv
from pathlib import Path
from statistics import mean

output = Path(__file__).resolve().parents[1] / "output/G1"


def read_runs(run, env):
    # Pair by action mode and layout, independent of CSV order.
    with (output / "benchmarks" / f"{run}_{env}.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    index = {(r["deterministic"], int(r["layout"])): r for r in rows}
    if len(rows) != 40 or len(index) != 40:
        raise ValueError(f"Expected 20 layouts per mode for {run}/{env}")
    return index


def compare(tag):
    for env in ("nano", "mini", "small", "large"):
        b1 = read_runs(f"coverage-b1-{tag}", env)
        g1 = read_runs(f"coverage-b1-g1-{tag}", env)
        for mode in ("True", "False"):
            keys = [(mode, i) for i in range(20)]
            for k in keys:
                if any(b1[k][f] != g1[k][f] for f in ("scenario", "environment", "reachable")):
                    raise ValueError(f"Unmatched layout: {env} {k}")

            # Compare completion times on joint successes only.
            both = [k for k in keys if b1[k]["completed"] == g1[k]["completed"] == "True"]
            row = dict(environment=env, deterministic=mode, both_completed=len(both))
            for label, data in (("b1", b1), ("b1_g1", g1)):
                row[label + "_wins"] = sum(data[k]["completed"] == "True" for k in keys)
                for field in ("coverage_fraction", "boundary_hits", "obstacle_hits", "max_steps_without_progress"):
                    row[label + "_" + field] = mean(float(data[k][field]) for k in keys)
                for field in ("seconds_to_full", "steps_to_completion"):
                    row[label + "_paired_" + field] = mean(float(data[k][field]) for k in both) if both else None
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    tag = parser.parse_args().tag
    rows = list(compare(tag))
    path = output / f"comparison-{tag}.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Env    Mode  B1 wins   B1+G1 wins   Coverage (B1 / B1+G1)")
    for r in rows:
        mode = "D" if r["deterministic"] == "True" else "S"
        print(f"{r['environment']:6} {mode}     {r['b1_wins']:2}/20     {r['b1_g1_wins']:2}/20        "
              f"{r['b1_coverage_fraction']:.1%} / {r['b1_g1_coverage_fraction']:.1%}")
    print(path)
