"""Export selected scalar metrics from W&B runs into separate CSV files."""
import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", metavar="ENTITY/PROJECT/RUN_ID")
    parser.add_argument("--metrics", nargs="+", default=[
        "returns", "total_loss", "value_loss", "actor_loss", "entropy", "approx_kl",
        "clip_frac", "ratio", "ratio_0", "completion_rate", "coverage_fraction",
        "remaining_cells", "steps_to_completion", "episode_collisions", "min_robot_distance",
        "actor_grad_norm", "critic_grad_norm", "explained_variance",
    ])
    args = parser.parse_args()

    import wandb

    api = wandb.Api()
    output = Path("output")
    output.mkdir(exist_ok=True)
    metrics = list(dict.fromkeys(args.metrics))
    columns = list(dict.fromkeys(["_step", "env_step", *metrics]))

    # Scan full history so metrics logged on different steps can share a CSV.
    for run_path in args.runs:
        run = api.run(run_path)
        path = output / f"wandb_{'_'.join(run.path)}.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in run.scan_history():
                if any(row.get(metric) is not None for metric in metrics):
                    writer.writerow({column: row.get(column) for column in columns})
        print(path)


if __name__ == "__main__":
    main()
