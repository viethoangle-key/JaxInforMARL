"""Print a Markdown comparison from a scenario's rl.csv and fs.csv."""
import argparse
import csv
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory that contains rl.csv and fs.csv")
    args = parser.parse_args()

    runs = {}
    for policy in ("rl", "fs"):
        path = args.directory / f"{policy}.csv"
        if not path.is_file():
            parser.error(f"missing {path}. Run the {policy.upper()} benchmark first.")
        with path.open(newline="") as handle:
            runs[policy] = list(csv.DictReader(handle))

    def cases(rows):
        return sorted((row["scenario"], row["layout"], row["settings"], row["reachable"]) for row in rows)

    if not runs["rl"] or cases(runs["rl"]) != cases(runs["fs"]):
        parser.error("RL and FS results must use the same scenario, layouts, and environment settings")

    print("| Policy | Complete | Mean full time (s) | Collisions | Mean coverage |")
    print("|---|---:|---:|---:|---:|")
    for policy, rows in runs.items():
        times = [float(row["seconds_to_full"]) for row in rows if row["completed"] == "True"]
        seconds = f"{mean(times):.1f}" if times else "—"
        collisions = sum(int(row["collisions"]) for row in rows)
        coverage = 100 * mean(int(row["covered"]) / int(row["reachable"]) for row in rows)
        label = "MAPPO" if policy == "rl" else "FS"
        print(f"| {label} | {len(times)}/{len(rows)} | {seconds} | {collisions} | {coverage:.1f}% |")


if __name__ == "__main__":
    main()
