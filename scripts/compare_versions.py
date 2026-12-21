"""Compare saved benchmarks offline. Omit versions to include all available weights.

python3 scripts/compare_versions.py
python3 scripts/compare_versions.py 253 v278 283
python3 scripts/compare_versions.py --holdout large-20-69 v294-a7-1 v400-g7-1
python3 scripts/compare_versions.py --collisions large 294-a4-4-a7-1 307-g6-4-a7-1
python3 scripts/compare_versions.py 283 283-a2 283-a4-8 283-a5-0.9 283-a6
"""
import argparse
import re
from pprint import pprint

from eval_metrics import arenas, compare, output, save


VERSION = (r"[0-9]+(?:-g6-[1-9][0-9]*)?(?:-g7-[1-9][0-9]*)?(?:-g8)?(?:-g9[d-i])?"
           r"(?:-a[1236]|(?:-a1|-a4-[1-9][0-9]*)?-a7-[1-9][0-9]*|-a4-[1-9][0-9]*|-a5-0\.[0-9]+)?(?:-a8)?"
           r"(?:-a(?:9|10|11))?(?:-r0\.[0-9]+)?")


def available_versions():
    # Include exported runs and cached W&B weights even if evaluation is pending.
    versions = set()
    for root in (output / "benchmark", output / "wandb", output.parent / "artifacts"):
        for path in root.glob("*"):
            match = re.fullmatch(rf"(?:.*PPO_RNN_Runner_State[:_])?(v{VERSION})", path.name)
            if match and path.is_dir():
                versions.add(match[1])

    # A comparison needs CSVs for every arena, not model files.
    ready, missing = [], []
    for version in sorted(versions, key=lambda v: (int(v[1:].split("-")[0]), v)):
        folder = output / "benchmark" / version
        if all(any(folder.glob(f"*_{env}.csv")) for env in arenas):
            ready.append(version)
        else:
            missing.append(version)
    if missing:
        print("Skipped (missing benchmarks):", *missing)
    return ready


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", help="Large holdout folder under output/benchmark")
    parser.add_argument("--collisions", choices=arenas, help="print obstacle hit statistics for one arena")
    parser.add_argument("versions", nargs="*")
    args = parser.parse_args()
    names = []
    for name in args.versions:
        if re.fullmatch(rf"v?{VERSION}", name):
            name = "v" + name.removeprefix("v")
        elif not re.fullmatch(r"coverage-[A-Za-z0-9_.-]+", name):
            parser.error("Expected an artifact version or a local coverage benchmark folder")
        if name not in names:
            names.append(name)
    holdout = output / "benchmark" / args.holdout if args.holdout else None
    if holdout and not names:
        names = sorted(p.stem.removesuffix("_large") for p in holdout.glob("v*_large.csv"))
    if not holdout and not names:
        names = available_versions()
    if not names:
        parser.error("No complete benchmarks found in output/benchmark")

    # Keep explicit comparisons separate from the default summary.
    tag = "-".join(names) if args.versions else "all"
    folder = output / "compare-versions" / tag
    try:
        rows = list(compare(names, holdout=holdout))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    save(folder / (f"{holdout.name}.csv" if holdout else "comparison.csv"), rows)

    # Show the selected arena while keeping all arenas in the CSV.
    if args.collisions:
        print(f"{args.collisions}  {'Version':<24} Mode  Wins  Zero-hit wins   Mean  Median   P95")
        for row in rows:
            if row["environment"] != args.collisions:
                continue
            mode = "D" if row["deterministic"] == "True" else "S"
            for v in names:
                wins = f"{row[v + '_wins']}/{row['layouts']}"
                print(f"       {v:<24} {mode:^4} {wins:>6} {row[v + '_collision_free_completion_rate']:>13.1%}"
                      f" {row[v + '_obstacle_hits']:6.1f} {row[v + '_obstacle_hits_median']:7.1f}"
                      f" {row[v + '_obstacle_hits_p95']:5}")
        raise SystemExit

    # Pass one table to pprint, with one row per arena and mode.
    width = max(max(map(len, names)), 2 * len(str(max(r["layouts"] for r in rows))) + 1)
    table = [["Arena", "Mode", *(name.rjust(width) for name in names)]]
    for row in rows:
        mode = "D" if row["deterministic"] == "True" else "S"
        scores = [f"{row[v + '_wins']}/{row['layouts']}" for v in names]
        table.append([row["environment"].ljust(5), mode.center(4), *(s.rjust(width) for s in scores)])
    pprint(table, width=len(str(table[0])) + 4)
