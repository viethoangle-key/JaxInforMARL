#!/usr/bin/env bash
# bash scripts/train.sh --exp-name g3-g5 --max-steps 4M [--g4]
set -euo pipefail
cd "$(dirname "$0")/.."

# Select a cumulative experiment and a total training budget.
extra=()
wandb_mode=online
while (( $# )); do
    case $1 in
        --exp-name) exp=$2 ;;
        --max-steps) budget=${2,,} ;;
        --wandb-mode) wandb_mode=$2 ;;
        --g3|--g4|--g5) extra+=("$1"); shift; continue ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift 2
done
case ${exp:-} in
    b1) variant=b1; flags=(--b1) ;;
    g1) variant=b1-g1; flags=(--b1 --g1) ;;
    g2) variant=b1-g1-g2; flags=(--b1 --g1 --g2) ;;
    g3) variant=b1-g1-g2-g3; flags=(--b1 --g1 --g2 --g3) ;;
    g4) variant=b1-g1-g2-g4; flags=(--b1 --g1 --g2 --g4) ;;
    g5) variant=b1-g1-g2-g5; flags=(--b1 --g1 --g2 --g5) ;;
    g3-g5) variant=b1-g1-g2-g3-g5; flags=(--b1 --g1 --g2 --g3 --g5) ;;
    *) echo "Expected --exp-name b1|g1|g2|g3|g4|g5|g3-g5" >&2; exit 2 ;;
esac
for flag in "${extra[@]}"; do
    flags+=("$flag")
    variant+="-${flag#--}"
done
case ${budget:-} in
    2m) updates=488 ;;
    4m) updates=976 ;;
    8m) updates=1952 ;;
    *) echo "Expected --max-steps 2M|4M|8M" >&2; exit 2 ;;
esac

# Keep the historical Mini settings and refuse to overwrite a checkpoint.
run="coverage-$variant-$budget"
[[ ! -e saved_actor/$run ]] || { echo "Run already exists: $run" >&2; exit 1; }
exec python3 algorithm/coverage_ppo.py --static-obs --train-only --wandb-mode "$wandb_mode" "${flags[@]}" --run-name "$run" \
    --coverage-arena 0.25 0.25 --coverage-cell-resolution 0.05 \
    --coverage-robot-radius 0.005 --coverage-max-steps 50 --coverage-updates "$updates"
