#!/usr/bin/env bash
# bash scripts/benchmark.sh [both|cpu|cuda] [updates] [extra coverage flags]
set -euo pipefail
cd "$(dirname "$0")/.."

# Use a separate JAX process per backend, keeping CPU callbacks available.
case ${1:-both} in
    both) backends=(cpu cuda) ;;
    cpu|cuda) backends=("$1") ;;
    *) echo "Expected both, cpu or cuda" >&2; exit 2 ;;
esac
updates=${2:-10}
extra=("${@:3}")
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# Expose CUDA libraries installed by pip in the active virtualenv.
if [[ -n ${VIRTUAL_ENV:-} ]]; then
    for lib in "$VIRTUAL_ENV"/lib/python*/site-packages/nvidia/*/lib; do
        if [[ -d $lib ]]; then
            export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
    done
fi

# Match the Kaggle G2 Mini benchmark, including checkpoint and static evaluation.
for backend in "${backends[@]}"; do
    export JAX_PLATFORMS=cpu
    if [[ $backend == cuda ]]; then
        export JAX_PLATFORMS=cuda,cpu
        python3 -c 'import jax
if jax.default_backend() not in ("gpu", "cuda"):
    raise SystemExit("CUDA unavailable, refusing to benchmark CPU as GPU")'
    fi
    echo "Benchmark $backend ($updates updates)"
    TIMEFORMAT='Process time: %3R s'
    time python3 -u algorithm/coverage_ppo.py --timing --wandb-mode offline \
        --static-obs --b1 --g1 --g2 --seed 42 --coverage-updates "$updates" \
        --coverage-arena 0.25 0.25 --coverage-cell-resolution 0.05 \
        --coverage-robot-radius 0.005 --coverage-max-steps 50 \
        --run-name "benchmark-$backend-$(date +%s%N)" "${extra[@]}"
done
