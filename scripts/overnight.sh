#!/usr/bin/env bash
# Run one group per notebook after activating the project environment.
# bash scripts/overnight.sh g4
# bash scripts/overnight.sh g6
set -euo pipefail
cd "$(dirname "$0")/.."
export JAX_PLATFORMS=cuda,cpu PYTHONUNBUFFERED=1 MPLBACKEND=Agg

# Check the accelerator before starting a series of offline runs.
python3 -c 'import jax; print("Train device", jax.devices()[0]); assert jax.default_backend() in ("gpu", "cuda")'
train=(bash scripts/train.sh --exp-name g3 --max-steps 4M --wandb-mode offline)

# Run the strongest candidates first. Reuse v306 and v307 for seed 1.
case ${1:-} in
    g4)
        "${train[@]}" --g4 --seed 1 --g7 2
        for seed in 2 3; do
            "${train[@]}" --g4 --seed "$seed"
            "${train[@]}" --g4 --seed "$seed" --g7 2
        done

        # Split the remaining runs across notebooks to balance GPU time.
        "${train[@]}" --g6 4 --seed 2 --g7 2
        "${train[@]}" --g4 --seed 2 --g7 1
        ;;
    g6)
        "${train[@]}" --g6 4 --seed 1 --g7 1
        "${train[@]}" --g6 4 --seed 2
        "${train[@]}" --g6 4 --seed 2 --g7 1

        # Compare both limits against the original seed 1 checkpoints.
        "${train[@]}" --g6 4 --seed 1 --g7 2
        "${train[@]}" --g4 --seed 1 --g7 1
        ;;
    *) echo "Expected g4 or g6" >&2; exit 2 ;;
esac
echo "[$(date +%T)] Finished $1"
