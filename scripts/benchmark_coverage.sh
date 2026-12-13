#!/usr/bin/env bash
# Run RL and FS separately from the repository root:
#   scripts/benchmark_coverage.sh --rl --static-obs
#   scripts/benchmark_coverage.sh --fs --static-obs
# These call python3 -m algorithm.coverage_ppo and python3 -m algorithm.coverage_fs.
# Swap --static-obs for --dynamic-obs in both commands to evaluate the moving obstacle.
# RL trains on static layouts in either mode. Only RL accepts --coverage-updates N.
# Use matching environment options for both runs. Then print the comparison:
#   python3 scripts/compare_coverage.py output/static-obs
#   python3 scripts/compare_coverage.py output/dynamic-obs
# RL logs to W&B offline and saves actor checkpoints under saved_actor/.
# Set PYTHON to your project's Python interpreter if needed.
set -euo pipefail
cd "$(dirname "$0")/.."
export WANDB_MODE=offline

module=
args=()
for arg in "$@"; do
    case "$arg" in
        --rl|--fs)
            if [[ -n "$module" ]]; then
                echo "Choose one of --rl or --fs." >&2
                exit 2
            fi
            case "$arg" in
                --rl) module=algorithm.coverage_ppo ;;
                --fs) module=algorithm.coverage_fs ;;
            esac
            ;;
        *) args+=("$arg") ;;
    esac
done

if [[ -z "$module" ]]; then
    echo "Usage: $0 (--rl | --fs) (--static-obs | --dynamic-obs) [options]" >&2
    exit 2
fi
exec "${PYTHON:-python3}" -m "$module" "${args[@]}"
