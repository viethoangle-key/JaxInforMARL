#!/usr/bin/env bash
# bash scripts/train.sh b1 exp01 976
# bash scripts/train.sh b1-g1 exp01 976
set -euo pipefail
cd "$(dirname "$0")/.."

# Select the policy and give each run its own checkpoint directory.
variant=${1:?Expected b1, b1-g1 or b1-g1-g2}
tag=${2:?Supply a run tag}
updates=${3:-976}
case "$variant" in
    b1) flags=(--b1) ;;
    b1-g1) flags=(--b1 --g1) ;;
    b1-g1-g2) flags=(--b1 --g1 --g2) ;;
    *) echo "Unknown variant: $variant" >&2; exit 2 ;;
esac
[[ $# -le 3 && $tag =~ ^[[:alnum:]_.-]+$ ]] || { echo "Expected VARIANT TAG [UPDATES]" >&2; exit 2; }
run="coverage-$variant-$tag"
[[ ! -e "saved_actor/$run" ]] || { echo "Run already exists: $run" >&2; exit 1; }

# Train on Mini with a 50-step limit. Evaluate saved weights separately.
exec python3 algorithm/coverage_ppo.py --static-obs --train-only "${flags[@]}" --run-name "$run" \
    --coverage-arena 0.25 0.25 --coverage-cell-resolution 0.05 \
    --coverage-robot-radius 0.005 --coverage-max-steps 50 --coverage-updates "$updates"
