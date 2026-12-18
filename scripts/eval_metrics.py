"""Compare coverage checkpoints, RL and FS, or reproduce the historical summaries."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

output = Path(__file__).resolve().parents[1] / "output"
roots = [output, output / "B1"]
arenas = {"nano": (0.05, 0.05, 0.001), "mini": (0.25, 0.25, 0.005),
          "small": (0.5, 0.5, 0.01), "large": (5.4, 6, 0.01)}


historical_runs = {183: "qutqqfbx", 191: "lpawkh51", 197: "2xiyaik7", 208: "5m8g17yc", 214: "xpkqdzdv", 225: "me7zrvqc"}


def training(version, run):
    # Weight each update by the number of synchronous episodes ending in it.
    base = output / "wandb" / f"wandb_newitch123-lab_JaxInforMARL_{run}"
    config = json.loads(base.with_name(base.name + "_config.json").read_text())["config"]
    horizon = config["coverage_env"]["max_steps"]
    train = config["training_config"]
    rollout = train["ppo_config"]["num_steps_per_update"]
    with base.with_suffix(".csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == config["derived_values"]["num_updates"]
    for i, row in enumerate(rows):
        assert int(row["_step"]) == i
        n = train["num_envs"] * (((i + 1) * rollout) // horizon - (i * rollout) // horizon)
        row["episodes"] = n
        row["wins"] = round(n * float(row["completion_rate"]))

    # Report the final four windows and the 2M comparison for longer runs.
    ends = sorted({50, 438, 488, 650, 976, 1464, *range(len(rows) - 150, len(rows) + 1, 50)})
    for end in ends:
        if end > len(rows):
            continue
        window = rows[end - 50:end]
        n = sum(r["episodes"] for r in window)
        wins = sum(r["wins"] for r in window)
        steps = sum(r["wins"] * float(r["steps_to_completion"] or 0) for r in window)
        result = dict(version=version, horizon=horizon, last_update=end - 1, episodes=n, wins=wins,
                      completion=wins/n, steps=steps/wins if wins else None)
        for key in ("coverage_fraction", "remaining_cells", "episode_collisions"):
            result[key] = sum(float(r[key]) * r["episodes"] for r in window) / n
        for key in ("returns", "entropy", "critic_grad_norm", "explained_variance"):
            result[key] = mean(float(r[key]) for r in window)
        yield result


def history_trace(root, version, env, deterministic, limit, first_finish):
    # Align layout 0 with the benchmark cutoff and exclude post-completion frames.
    suffix = "" if deterministic else "-stochastic"
    path = root / "logs" / f"v{version}_log-{env}-debug-agents{suffix}.txt"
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


def evaluation(root, version, horizon):
    for env, limit in dict(nano=25, mini=100, small=100, large=2000).items():
        # Pair by layout ID even if CSV rows were reordered.
        with (root / "benchmarks" / f"v{version}_{env}.csv").open() as handle:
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
            result.update(history_trace(root, version, env, mode == "True", limit, group[0]["steps_to_completion"]))
            yield result



def history(root):
    # Rebuild the original training and evaluation tables from local exports.
    rows = [row for version, run in historical_runs.items() for row in training(version, run)]
    horizons = {r["version"]: r["horizon"] for r in rows}
    if root == output:
        save(root / "coverage_training_summary.csv", rows)
    rows = [row for v in (208, 214, 225) for row in evaluation(root, v, horizons[v])]
    save(root / "coverage_evaluation_summary.csv", rows)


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


def read_runs(root, version, env):
    with (root / "benchmarks" / f"{version}_{env}.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    runs = {(r["deterministic"], int(r["layout"])): r for r in rows}
    if not runs or len(runs) != len(rows):
        raise ValueError(f"Empty data or duplicate layout/mode: {version} {env}")
    layouts = {i for _, i in runs}
    if runs.keys() != {(mode, i) for i in layouts for mode in ("True", "False")}:
        raise ValueError(f"Expected both action modes per layout: {version} {env}")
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


def compare(tag, variants, folder):
    # Legacy experiments reuse weights. Retrained policies share only the layouts.
    labels = [v.replace("-", "_") for v in variants] if tag else ("base", "b1")
    fields = ("scenario", "environment", "reachable")
    if not tag:
        fields += ("artifact",)
    for env in arenas:
        for version in ([tag] if tag else ("v208", "v214", "v225")):
            if tag:
                pair = [read_runs(folder, f"coverage-{name}-{tag}", env) for name in variants]
            else:
                pair = [read_runs(root, version, env) for root in roots]
            if pair[0].keys() != pair[1].keys():
                raise ValueError(f"Different layout IDs: {version} {env}")
            for mode in ("True", "False"):
                keys = [k for k in pair[0] if k[0] == mode]
                for key in keys:
                    if any(pair[0][key][f] != pair[1][key][f] for f in fields):
                        raise ValueError(f"Unmatched layout: {env} {key}")

                # Compare time only where both policies finished.
                both = [k for k in keys if all(data[k]["completed"] == "True" for data in pair)]
                row = dict(environment=env, deterministic=mode, layouts=len(keys), both_completed=len(both))
                if not tag:
                    row["version"] = version
                for label, root, data in zip(labels, roots, pair):
                    wins = [k for k in keys if data[k]["completed"] == "True"]
                    row[label + "_wins"] = len(wins)
                    for field in ("coverage_fraction", "boundary_hits", "obstacle_hits", "max_steps_without_progress"):
                        row[label + "_" + field] = mean(float(data[k][field]) for k in keys)
                    if tag:
                        if env == "mini":
                            row[label + "_wins_by_50"] = sum(float(data[k]["steps_to_completion"]) <= 50 for k in wins)
                        for field in ("seconds_to_full", "steps_to_completion"):
                            row[label + "_paired_" + field] = mean(float(data[k][field]) for k in both) if both else None
                    else:
                        row[label + "_paired_seconds_sum"] = sum(float(data[k]["seconds_to_full"]) for k in both)
                        hits, outward, stationary = trace(root, version, env, mode)
                        row[label + "_trace_followups"] = hits
                        row[label + "_trace_outward"] = outward
                        row[label + "_trace_stationary"] = stationary
                yield row


def save(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=dict.fromkeys(k for row in rows for k in row))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["G1", "G2", "steps"], default="G1")
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--b1", action="store_true")
    parser.add_argument("--fs", type=Path)
    parser.add_argument("tag", nargs="?")
    parser.add_argument("runs", nargs="*")
    args = parser.parse_args()
    if args.fs:
        raise SystemExit(compare_fs(args.fs))
    if args.history:
        raise SystemExit(history(roots[int(args.b1)]))

    variants = {"G1": ("b1", "b1-g1"), "G2": ("b1-g1", "b1-g1-g2"),
                "steps": ("b1-g1-4m", "b1-g1-8m")}[args.group]
    folder = output / args.group
    names = [v.upper().replace("-", "+") for v in variants]
    if args.group != "G1" and not args.tag:
        parser.error("Supply the checkpoint pair tag")
    if len(args.runs) not in (0, 2):
        parser.error("Supply both run IDs together")

    # Check training configs before labelling the exported histories.
    if args.runs:
        summaries = []
        for label, run in zip(names, args.runs):
            run = run.split("/")[-1]
            path = output / "wandb" / f"wandb_newitch123-lab_JaxInforMARL_{run}_config.json"
            env = json.loads(path.read_text())["config"]["coverage_env"]
            if (env["normalize_observation"], env.get("normalize_graph", False)) != ("G1" in label, "G2" in label):
                parser.error(f"{run} does not match {label}")
            windows = list(training(label, run))
            if args.group == "steps" and windows[-1]["last_update"] + 1 != (976 if label.endswith("4M") else 1952):
                parser.error(f"Unexpected update count for {label}")
            summaries.extend(dict(run=run, **window) for window in windows)
            print(f"{label} {run} final 50 updates: {windows[-1]['completion']:.2%}")
        save(folder / f"training-{args.tag}.csv", summaries)

    # Keep each checkpoint pair in a separate file.
    rows = list(compare(args.tag, variants, folder))
    if args.tag:
        save(folder / f"comparison-{args.tag}.csv", rows)
        print("Env    Mode", *names, "(completed/layouts)")
        keys = [v.replace("-", "_") + "_wins" for v in variants]
        for row in rows:
            mode = "D" if row["deterministic"] == "True" else "S"
            print(f"{row['environment']:6} {mode}    ", *(f"{row[k]}/{row['layouts']}" for k in keys))
    else:
        save(roots[1] / "comparison.csv", rows)
