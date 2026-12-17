"""Recompute the six training summaries and paired evaluations in TRAINING_SUGGESTIONS.md."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

base_output = Path(__file__).resolve().parents[1] / "output"
output = base_output
runs = {183: "qutqqfbx", 191: "lpawkh51", 197: "2xiyaik7", 208: "5m8g17yc", 214: "xpkqdzdv", 225: "me7zrvqc"}


def training(version, run):
    # Weight each update by the number of synchronous episodes ending in it.
    base = base_output / "wandb" / f"wandb_newitch123-lab_JaxInforMARL_{run}"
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
    ends = sorted({50, 438, 488, 650, *range(len(rows) - 150, len(rows) + 1, 50)})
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


def trace(version, env, deterministic, limit, first_finish):
    # Align layout 0 with the benchmark cutoff and exclude post-completion frames.
    suffix = "" if deterministic else "-stochastic"
    path = output / "logs" / f"v{version}_log-{env}-debug-agents{suffix}.txt"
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


def evaluation(version, horizon):
    for env, limit in dict(nano=25, mini=100, small=100, large=2000).items():
        # Pair by layout ID even if CSV rows were reordered.
        with (output / "benchmarks" / f"v{version}_{env}.csv").open() as handle:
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
            result.update(trace(version, env, mode == "True", limit, group[0]["steps_to_completion"]))
            yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b1", action="store_true", help="summarize the B1 evaluation separately")
    if parser.parse_args().b1:
        output = base_output / "B1"

    # Keep generated summaries separate from the original CSVs.
    train_rows = [row for version, run in runs.items() for row in training(version, run)]
    horizons = {r["version"]: r["horizon"] for r in train_rows}
    eval_rows = [row for v in (208, 214, 225) for row in evaluation(v, horizons[v])]
    for name, rows in [("training", train_rows), ("evaluation", eval_rows)]:
        if name == "training" and output != base_output:
            continue
        with (output / f"coverage_{name}_summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
