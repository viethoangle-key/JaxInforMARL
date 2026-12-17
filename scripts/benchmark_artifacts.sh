#!/usr/bin/env bash
# bash scripts/benchmark_artifacts.sh --all               # offline GPU evaluation, v208/v214/v225
# bash scripts/benchmark_artifacts.sh --all --b1          # same evaluation in output/B1/
# bash scripts/benchmark_artifacts.sh 208                 # original GIFs and logs
# bash scripts/benchmark_artifacts.sh 214 --debug-agents  # detailed deterministic logs
# bash scripts/benchmark_artifacts.sh 214 --debug-agents --stochastic
# bash scripts/benchmark_artifacts.sh 225 --benchmark --layouts 20
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --all ]]; then
    shift
    # Require cached checkpoints before starting the GPU jobs.
    versions=(208 214 225)
    for version in "${versions[@]}"; do
        checkpoint="artifacts/newitch123-lab_JaxInforMARL_PPO_RNN_Runner_State_v$version"
        [[ -d "$checkpoint" ]] || { echo "Missing checkpoint: $checkpoint" >&2; exit 1; }
    done

    # Use the virtualenv CUDA libraries and verify an actual GPU computation.
    source "$HOME/.virtualenvs/jaxinformarl/bin/activate"
    unset LD_LIBRARY_PATH
    # Keep CUDA first for evaluation and CPU available for jax.debug.callback.
    export WANDB_MODE=disabled MPLBACKEND=Agg JAX_PLATFORMS=cuda,cpu
    python3 - <<'PY'
import jax
import jax.numpy as jnp

x = jnp.ones((256, 256))
y = (x @ x).block_until_ready()
if y.device.platform != "gpu" or float(y[0, 0]) != 256:
    raise SystemExit("JAX GPU check failed")
print("JAX GPU OK", y.device, "| callback CPU", jax.local_devices(backend="cpu")[0])
PY

    # Evaluate 20 paired layouts and trace layout 0 in both modes.
    for version in "${versions[@]}"; do
        echo "v$version: benchmark"
        bash scripts/benchmark_artifacts.sh "$version" --benchmark --layouts 20 "$@"
        echo "v$version: deterministic trace"
        bash scripts/benchmark_artifacts.sh "$version" --debug-agents "$@"
        echo "v$version: stochastic trace"
        bash scripts/benchmark_artifacts.sh "$version" --debug-agents --stochastic "$@"
    done
    exit 0
fi

version=${1:?Supply an artifact version, e.g. 208}
shift
label="v$version"
source_args=(--wandb-artifact "newitch123-lab/JaxInforMARL/PPO_RNN_Runner_State:v$version")
output=output
for flag in "$@"; do
    if [[ $flag == --b1 ]]; then
        output=output/B1
    fi
done
# Named training runs use their final local checkpoint without downloading artifacts.
if [[ $version == coverage-* ]]; then
    source_args=(--checkpoint "saved_actor/$version/PPO_Runner_Checkpoint_final")
    label=$version
    output=output/G1
fi
mkdir -p "$output/benchmarks" "$output/gifs" "$output/logs"

benchmark=false
if [[ ${1:-} == --benchmark ]]; then
    benchmark=true
    shift
fi

# Use the same arena settings for GIFs and paired CSV evaluations.
run_environment() {
    local name=$1 width=$2 height=$3 steps=$4 cell=$5 radius=$6
    shift 6
    local args=(--static-obs "${source_args[@]}" --environment "$name"
                --coverage-arena "$width" "$height" --coverage-max-steps "$steps"
                --coverage-cell-resolution "$cell" --coverage-robot-radius "$radius")
    if "$benchmark"; then
        python3 algorithm/visualize_coverage.py "${args[@]}" "$@" \
            --benchmark-csv "$output/benchmarks/${label}_${name}.csv"
    else
        # Keep diagnostic runs separate from the original logs.
        local suffix=""
        for flag in "$@"; do
            case "$flag" in
                --debug-agents|--stochastic) suffix+="${flag#-}" ;;
            esac
        done
        python3 algorithm/visualize_coverage.py "${args[@]}" "$@" \
            --output "$output/gifs/${label}_coverage-rl-${name}${suffix}.gif" \
            > "$output/logs/${label}_log-${name}${suffix}.txt"
    fi
}

run_environment nano  0.05 0.05 25   0.01 0.001 "$@"
run_environment mini  0.25 0.25 100  0.05 0.005 "$@"
run_environment small 0.5  0.5  100  0.1  0.01  "$@"
run_environment large 5.4  6.0  2000 0.8  0.01  "$@"
