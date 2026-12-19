"""Compare saved benchmarks offline. Omit versions to include all available weights.

python3 scripts/compare_versions.py
python3 scripts/compare_versions.py 253 v278 283
python3 scripts/compare_versions.py 283 283-a2 283-a4-8 283-a5-0.9 283-a6
"""
import argparse
import re
from pprint import pprint

from eval_metrics import arenas, compare, output, save


VERSION = r"[0-9]+(?:-g6-[1-9][0-9]*)?(?:-g7-[1-9][0-9]*)?(?:-a[1236]|(?:-a1)?-a7-[1-9][0-9]*|-a4-[1-9][0-9]*|-a5-0\.[0-9]+)?"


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
    parser.add_argument("versions", nargs="*")
    args = parser.parse_args()
    if any(not re.fullmatch(rf"v?{VERSION}", v) for v in args.versions):
        parser.error("Expected version numbers such as 253, v253 or 253-a1")
    names = list(dict.fromkeys("v" + v.removeprefix("v") for v in args.versions)) or available_versions()
    if not names:
        parser.error("No complete benchmarks found in output/benchmark")

    # Keep explicit comparisons separate from the default summary.
    tag = "-".join(names) if args.versions else "all"
    folder = output / "compare-versions" / tag
    try:
        rows = list(compare(names))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    save(folder / "comparison.csv", rows)

    # Pass one table to pprint, with one row per arena and mode.
    width = max(max(map(len, names)), 2 * len(str(max(r["layouts"] for r in rows))) + 1)
    table = [["Arena", "Mode", *(name.rjust(width) for name in names)]]
    for row in rows:
        mode = "D" if row["deterministic"] == "True" else "S"
        scores = [f"{row[v + '_wins']}/{row['layouts']}" for v in names]
        table.append([row["environment"].ljust(5), mode.center(4), *(s.rjust(width) for s in scores)])
    pprint(table, width=len(str(table[0])) + 4)
