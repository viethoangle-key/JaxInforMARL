"""Read exported results offline from the repository root.

python3 scripts/eval_metrics.py --history
python3 scripts/eval_metrics.py --history --b1
python3 scripts/eval_metrics.py --training 253 278
python3 scripts/eval_metrics.py --fs output/static-obs
"""
import argparse
import csv
import json
from pathlib import Path
from math import ceil
from statistics import mean, median

output = Path(__file__).resolve().parents[1] / "output"
history_dir = output / "compare-versions" / "history"
arenas = {"nano": (0.05, 0.05, 0.001), "mini": (0.25, 0.25, 0.005),
          "small": (0.5, 0.5, 0.01), "large": (5.4, 6, 0.01)}


def training(version):
    # Each version directory contains one W&B export and its config.
    folder = output / "wandb" / version
    files = list(folder.glob("wandb_*.csv"))
    if len(files) != 1:
        raise ValueError(f"Expected one run in {folder}")
    base = files[0]
    config = json.loads(base.with_name(base.stem + "_config.json").read_text())["config"]
    run = base.stem.split("_")[-1]
    horizon = config["coverage_env"]["max_steps"]
    train = config["training_config"]
    rollout = train["ppo_config"]["num_steps_per_update"]
    with base.with_suffix(".csv").open() as handle:
        rows = list(csv.DictReader(handle))
    planned = config["derived_values"]["num_updates"]
    if not 50 <= len(rows) <= planned:
        raise ValueError(f"{run}: expected 50 to {planned} logged updates, got {len(rows)}")
    for i, row in enumerate(rows):
        assert int(row["_step"]) == i
        n = train["num_envs"] * (((i + 1) * rollout) // horizon - (i * rollout) // horizon)
        row["episodes"] = n
        # Long episodes span updates with no terminal metrics.
        row["wins"] = round(n * float(row["completion_rate"])) if n else 0

    # Report the final four windows and the 2M comparison for longer runs.
    ends = sorted({50, 438, 488, 650, 976, 1464, *range(len(rows) - 150, len(rows) + 1, 50)})
    for end in ends:
        if end > len(rows):
            continue
        window = rows[end - 50:end]
        n = sum(r["episodes"] for r in window)
        wins = sum(r["wins"] for r in window)
        steps = sum(r["wins"] * float(r["steps_to_completion"] or 0) for r in window)
        result = dict(version=version, run=run, horizon=horizon, last_update=end - 1, episodes=n, wins=wins,
                      planned_updates=planned, logged_updates=len(rows),
                      completion=wins/n, steps=steps/wins if wins else None)
        for key in ("coverage_fraction", "remaining_cells", "episode_collisions"):
            result[key] = sum(float(r[key]) * r["episodes"] for r in window if r["episodes"]) / n
        for key in ("returns", "total_loss", "entropy", "critic_grad_norm", "explained_variance"):
            result[key] = mean(float(r[key]) for r in window)
        yield result


def history_trace(suffix_dir, version, env, deterministic, limit, first_finish):
    # Align layout 0 with the benchmark cutoff and exclude post-completion frames.
    suffix = "" if deterministic else "-stochastic"
    path = output / "logs" / f"v{version}{suffix_dir}" / f"v{version}_log-{env}-debug-agents{suffix}.txt"
    lines = [line for line in path.read_text().splitlines() if " agent=" in line]
    assert len(lines) == 3 * limit
    lines = lines[:3 * int(first_finish or limit)]

    def vector(line, key):
        return list(map(float, line.split(key + "=[")[1].split("]")[0].split()))
    def field(line, key):
        return float(line.split(key + "=")[1].split()[0])
    return dict(trace_boundary=sum(field(line, "boundary_hits") for line in lines),
                stationary_with_velocity=sum(not any(vector(line, "displacement")) and
                                             any(vector(line, "velocity")) for line in lines),
                min_peers=min(field(line, "visible_neighbors") for line in lines),
                mean_pmax=mean(max(vector(line, "action_probs")) for line in lines),
                mean_hidden=mean(field(line, "hidden_state_norm") for line in lines),
                mean_embedding=mean(field(line, "graph_embedding_norm") for line in lines))


def evaluation(suffix_dir, version, horizon):
    for env, limit in dict(nano=25, mini=100, small=100, large=2000).items():
        # Pair by layout ID even if CSV rows were reordered.
        with (output / "benchmark" / f"v{version}{suffix_dir}" / f"v{version}_{env}.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        pairs = {(int(r["layout"]), r["deterministic"]): r for r in rows}
        assert len(pairs) == len(rows) == 40
        for mode, other in [("True", "False"), ("False", "True")]:
            group = [pairs[i, mode] for i in range(20)]
            peers = [pairs[i, other] for i in range(20)]
            assert all(a["reachable"] == b["reachable"] for a,b in zip(group, peers))
            assert all(r["environment"] == env and r["artifact"].endswith(f":v{version}") for r in group)
            success = [r for r in group if r["completed"] == "True"]
            result = dict(version=version, environment=env, deterministic=mode, wins=len(success),
                          exclusive=sum(r["completed"] == "True" and p["completed"] == "False"
                                        for r,p in zip(group, peers)),
                          by_train_limit=sum(int(r["steps_to_completion"]) <= horizon for r in success))
            for key in ("coverage_fraction", "obstacle_hits", "boundary_hits", "max_steps_without_progress"):
                result[key] = mean(float(r[key]) for r in group)
            for key in ("steps_to_completion", "seconds_to_full"):
                result[key] = mean(float(r[key]) for r in success) if success else None
            result["layout0_boundary"] = group[0]["boundary_hits"]
            result.update(history_trace(suffix_dir, version, env, mode == "True", limit, group[0]["steps_to_completion"]))
            yield result



def history(b1):
    # The original six runs used three different episode limits for the paired eval.
    rows = [row for v in (183, 191, 197, 208, 214, 225) for row in training(f"v{v}")]
    horizons = {r["version"]: r["horizon"] for r in rows}
    if not b1:
        save(history_dir / "coverage_training_summary.csv", rows)
    suffix = "-b1" if b1 else ""
    rows = [row for v in (208, 214, 225) for row in evaluation(suffix, v, horizons[f"v{v}"])]
    save(history_dir / ("b1-evaluation.csv" if b1 else "coverage_evaluation_summary.csv"), rows)


def compare_fs(directory):
    runs = {}
    for policy in ("rl", "fs"):
        path = directory / f"{policy}.csv"
        if not path.is_file():
            raise SystemExit(f"missing {path}. Run the {policy.upper()} benchmark first.")
        with path.open(newline="") as handle:
            runs[policy] = list(csv.DictReader(handle))

    def cases(rows):
        return sorted((row["scenario"], row["layout"], row["settings"], row["reachable"]) for row in rows)

    if not runs["rl"] or cases(runs["rl"]) != cases(runs["fs"]):
        raise SystemExit("RL and FS results must use the same scenario, layouts, and environment settings")

    print("| Policy | Complete | Mean full time (s) | Collisions | Mean coverage |")
    print("|---|---:|---:|---:|---:|")
    for policy, rows in runs.items():
        times = [float(row["seconds_to_full"]) for row in rows if row["completed"] == "True"]
        seconds = f"{mean(times):.1f}" if times else "—"
        collisions = sum(int(row["collisions"]) for row in rows)
        coverage = 100 * mean(int(row["covered"]) / int(row["reachable"]) for row in rows)
        label = "MAPPO" if policy == "rl" else "FS"
        print(f"| {label} | {len(times)}/{len(rows)} | {seconds} | {collisions} | {coverage:.1f}% |")


def read_runs(version, env, other, suffix="", holdout=None, root=output / "benchmark"):
    if holdout:
        path = holdout / f"{version}_{env}.csv"
    else:
        # v253 was evaluated three times. Keep each original pairing reproducible.
        folder = root / (version + suffix)
        paired = folder / f"with-{other}"
        if paired.is_dir():
            folder = paired
        paths = list(folder.glob(f"*_{env}.csv"))
        if len(paths) != 1:
            raise ValueError(f"Expected one {env} CSV in {folder}")
        path = paths[0]
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    # Evaluation variants share the same W&B artifact.
    artifact = version.split("-")[0]
    for row in rows:
        if artifact == "fs":
            matches = row["artifact"] == "fs"
        elif version.startswith("coverage-"):
            run = Path(row["artifact"]).parent.name
            matches = run.startswith("coverage-") and (version == run or version.startswith(run + "-"))
        else:
            matches = row["artifact"].endswith(f":{artifact}")
        if row["environment"] != env or not matches:
            raise ValueError(f"Unexpected artifact or arena for {version}/{env}")
    runs = {(r["deterministic"], int(r["layout"])): r for r in rows}
    if not runs or len(runs) != len(rows):
        raise ValueError(f"Empty data or duplicate layout/mode: {version} {env}")
    layouts = {i for _, i in runs}
    modes = ("True",) if artifact == "fs" else ("True", "False")
    if runs.keys() != {(mode, i) for i in layouts for mode in modes}:
        raise ValueError(f"Unexpected action modes per layout: {version} {env}")
    return runs


def trace(suffix_dir, version, env, mode):
    suffix = "" if mode == "True" else "-stochastic"
    path = output / "logs" / f"{version}{suffix_dir}" / f"{version}_log-{env}-debug-agents{suffix}.txt"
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


def compare(versions=None, holdout=None):
    # The historical B1 test reused the same weights with different boundary physics.
    labels = versions or ("base", "b1")
    fields = ("scenario", "environment", "reachable")
    for env in (("large",) if holdout else arenas):
        for version in ([None] if versions else ("v208", "v214", "v225")):
            if versions:
                # Only a two-version comparison uses the historical paired copies of v253.
                others = versions[::-1] if len(versions) == 2 else [""] * len(versions)
                datasets = [read_runs(v, env, other, holdout=holdout) for v, other in zip(versions, others)]
            else:
                datasets = [read_runs(version, env, "", suffix) for suffix in ("", "-b1")]
            reference = datasets[0]
            for label, data in zip(labels[1:], datasets[1:]):
                if data.keys() != reference.keys():
                    raise ValueError(f"Different layout IDs: {label} {env}")
                for key in reference:
                    if any(reference[key][f] != data[key][f] for f in fields):
                        raise ValueError(f"Unmatched layout: {label} {env} {key}")

            # Use the same successful layouts for comparable completion times.
            for mode in ("True", "False"):
                keys = [k for k in reference if k[0] == mode]
                common = [k for k in keys if all(data[k]["completed"] == "True" for data in datasets)]
                row = dict(environment=env, deterministic=mode, layouts=len(keys))
                row["both_completed" if len(labels) == 2 else "all_completed"] = len(common)
                if not versions:
                    row["version"] = version
                for label, data in zip(labels, datasets):
                    wins = [k for k in keys if data[k]["completed"] == "True"]
                    row[label + "_wins"] = len(wins)
                    for field in ("coverage_fraction", "boundary_hits", "obstacle_hits", "max_steps_without_progress"):
                        row[label + "_" + field] = mean(float(data[k][field]) for k in keys)
                    if versions:
                        # Count only completed, zero-obstacle-hit runs as clean wins.
                        clean = sum(int(data[k]["obstacle_hits"]) == 0 for k in wins)
                        row[label + "_collision_free_wins"] = clean
                        row[label + "_collision_free_completion_rate"] = clean / len(keys)

                        # Include timeouts in the median and nearest-rank P95.
                        hits = sorted(int(data[k]["obstacle_hits"]) for k in keys)
                        row[label + "_obstacle_hits_median"] = median(hits)
                        row[label + "_obstacle_hits_p95"] = hits[ceil(0.95 * len(hits)) - 1]
                        row[label + "_obstacle_hits_completed"] = mean(int(data[k]["obstacle_hits"]) for k in wins) if wins else None
                        if env == "mini":
                            row[label + "_wins_by_50"] = sum(float(data[k]["steps_to_completion"]) <= 50 for k in wins)
                        for field in ("seconds_to_full", "steps_to_completion"):
                            if len(labels) != 2:
                                row[label + "_" + field] = mean(float(data[k][field]) for k in wins) if wins else None
                            row[label + "_paired_" + field] = mean(float(data[k][field]) for k in common) if common else None
                    else:
                        row[label + "_paired_seconds_sum"] = sum(float(data[k]["seconds_to_full"]) for k in common)
                        hits, outward, stationary = trace("-b1" if label == "b1" else "", version, env, mode)
                        row[label + "_trace_followups"] = hits
                        row[label + "_trace_outward"] = outward
                        row[label + "_trace_stationary"] = stationary
                yield row


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=dict.fromkeys(k for row in rows for k in row))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--b1", action="store_true")
    parser.add_argument("--fs", type=Path)
    parser.add_argument("--training", nargs="+", metavar="VERSION")
    args = parser.parse_args()
    if args.fs:
        compare_fs(args.fs)
    elif args.history:
        history(args.b1)
    elif args.training:
        versions = [v.removeprefix("v") for v in args.training]
        if not all(v.isdecimal() for v in versions):
            parser.error("Expected numeric versions")
        names = ["v" + v for v in versions]
        rows = [row for name in names for row in training(name)]
        save(output / "compare-versions" / "-".join(names) / "training.csv", rows)
    else:
        save(history_dir / "b-vs-b1.csv", list(compare()))
