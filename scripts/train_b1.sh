#!/usr/bin/env bash
# Machine 1: bash scripts/train_b1.sh exp01
# Eval only: bash scripts/train_b1.sh eval exp01
set -euo pipefail
cd "$(dirname "$0")/.."

# Share the same training and evaluation settings with train_b1_g1.sh.
variant=b1
flags=(--b1)
if [[ ${1:-} == --g1 ]]; then
    variant=b1-g1
    flags+=(--g1)
    shift
fi

# Use the same explicit tag on both machines.
mode=train
if [[ ${1:-} == train || ${1:-} == eval ]]; then
    mode=$1
    shift
fi
if [[ $# != 1 || ! $1 =~ ^[[:alnum:]_.-]+$ ]]; then
    echo "Usage: bash $0 [train|eval] TAG" >&2
    exit 1
fi
run="coverage-$variant-$1"

# Activate the local GPU environment.
source "$HOME/.virtualenvs/jaxinformarl/bin/activate"
unset LD_LIBRARY_PATH
export JAX_PLATFORMS=cuda,cpu MPLBACKEND=Agg

# Train just this variant and save its final checkpoint locally.
if [[ $mode == train ]]; then
    [[ ! -e "saved_actor/$run" ]] || { echo "Run already exists: $run" >&2; exit 1; }
    python3 algorithm/coverage_ppo.py --static-obs "${flags[@]}" --run-name "$run" \
        --coverage-arena 0.25 0.25 --coverage-cell-resolution 0.05 \
        --coverage-robot-radius 0.005 --coverage-max-steps 50 --coverage-updates 976
fi

# Collect both machines' CSVs in output/G1/benchmarks, then run compare_g1.py TAG.
export WANDB_MODE=disabled
bash scripts/benchmark_artifacts.sh "$run" --benchmark --layouts 20 "${flags[@]}"
