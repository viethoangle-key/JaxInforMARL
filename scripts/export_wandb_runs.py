"""Export history, config and source into output/wandb/vVERSION/.
python3 scripts/export_wandb_runs.py --version 283 newitch123-lab/JaxInforMARL/wu5jfbgf
Omit --version to store multiple runs by run ID until their versions are known.
"""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def export_run_details(run, path):
    # Read the recorded entry point and arguments without relying on the current checkout.
    files = {file.name: file for file in run.files()}
    metadata = {}
    with TemporaryDirectory(dir=path.parent) as tmp:
        if "wandb-metadata.json" in files:
            with files["wandb-metadata.json"].download(root=tmp) as handle:
                metadata = json.load(handle)

        # Look for the original script in run files or a logged code artifact.
        names = []
        for key in ("codePath", "codePathLocal", "program"):
            name = metadata.get(key)
            if name and not Path(name).is_absolute() and ".." not in Path(name).parts:
                names.append(Path(name).as_posix())
        candidates = [f"code/{name}" for name in names] + names
        source = next((files[name] for name in candidates if name in files), None)
        script = path.with_suffix(".py")
        saved = False
        if source:
            with source.download(root=tmp) as handle:
                script.write_bytes(Path(handle.name).read_bytes())
            saved = True
        elif names:
            for artifact in run.logged_artifacts():
                if artifact.type != "code":
                    continue
                match = next((name for name in candidates if name in artifact.manifest.entries), None)
                if match:
                    script.write_bytes(Path(artifact.get_entry(match).download(root=tmp)).read_bytes())
                    saved = True
                    break

    # Keep launch details even when W&B did not save the source.
    details = {key: metadata.get(key) for key in ("program", "codePath", "args", "git")}
    details.update(config=run.config, script=script.name if saved else None)
    path.with_name(path.stem + "_config.json").write_text(json.dumps(details, indent=2) + "\n")
    if not saved:
        print(f"{run.id}: training script unavailable in W&B")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version")
    parser.add_argument("runs", nargs="+", metavar="ENTITY/PROJECT/RUN_ID")
    parser.add_argument("--metrics", nargs="+", default=[
        "returns", "total_loss", "value_loss", "actor_loss", "entropy", "approx_kl",
        "clip_frac", "ratio", "ratio_0", "completion_rate", "coverage_fraction",
        "remaining_cells", "steps_to_completion", "episode_collisions", "min_robot_distance",
        "actor_grad_norm", "critic_grad_norm", "explained_variance",
        "reachable_cells", "boundary_hits", "new_cells_per_step", "completion_step_p50", "completion_step_p90",
    ])
    args = parser.parse_args()

    if args.version and (len(args.runs) != 1 or not args.version.removeprefix("v").isdecimal()):
        parser.error("--version requires one version number and one W&B run")

    import wandb

    api = wandb.Api()
    output = Path("output/wandb")
    metrics = list(dict.fromkeys(args.metrics))
    columns = list(dict.fromkeys(["_step", "env_step", *metrics]))

    # Scan full history so metrics logged on different steps can share a CSV.
    for run_path in args.runs:
        run = api.run(run_path)
        name = "v" + args.version.removeprefix("v") if args.version else f"run-{run.id}"
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"wandb_{'_'.join(run.path)}.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in run.scan_history():
                if any(row.get(metric) is not None for metric in metrics):
                    writer.writerow({column: row.get(column) for column in columns})
        export_run_details(run, path)
        print(path)


if __name__ == "__main__":
    main()
