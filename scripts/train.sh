#!/usr/bin/env bash
# bash scripts/train.sh --exp-name g3 --g6 4 --max-steps 4M
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

# Select a cumulative experiment and a total training budget.
extra=()
interval=
g7=
g8=false
g9=
seed=
arena=mini
penalty=5
wandb_mode=online
while (( $# )); do
    case $1 in
        --seed) seed=${2:?Supply a training seed} ;;
        --arena) arena=${2:?Supply mini, half or large} ;;
        --collision-penalty) penalty=${2:?Supply a positive penalty} ;;
        --g9) g9=${2:?Supply d, e, f, g, h or i} ;;
        --g8) g8=true; shift; continue ;;
        --g7) g7=${2:?Supply a goal limit in cells} ;;
        --exp-name) exp=$2 ;;
        --max-steps) budget=${2,,} ;;
        --wandb-mode) wandb_mode=$2 ;;
        --g6|--actor-reset-interval) interval=${2:?Supply an actor reset interval} ;;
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
if [[ -n $interval ]]; then
    [[ $interval =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive reset interval" >&2; exit 2; }
    [[ " ${flags[*]} " != *" --g4 "* ]] || { echo "G6 requires the actor GRU" >&2; exit 2; }
    flags+=(--g6 "$interval")
    variant+="-g6-$interval"
fi
if [[ -n $g7 ]]; then
    [[ $g7 =~ ^[1-9][0-9]*$ && " ${flags[*]} " == *" --g1 "* ]] || { echo "G7 requires a positive limit and G1" >&2; exit 2; }
    flags+=(--g7 "$g7")
    variant+="-g7-$g7"
fi
if "$g8"; then
    flags+=(--g8)
    variant+="-g8"
fi
if [[ -n $g9 ]]; then
    [[ $g9 =~ ^[d-i]$ ]] || { echo "Expected --g9 d|e|f|g|h|i" >&2; exit 2; }
    flags+=(--g9 "$g9")
    variant+="-g9$g9"
fi
# Keep the Large cell size and robot radius when halving the workspace.
case $arena in
    mini)  size=(0.25 0.25); cell=0.05; radius=0.005; horizon=50 ;;
    half)  size=(2.7 3.0);   cell=0.8;  radius=0.01;  horizon=1000 ;;
    large) size=(5.4 6.0);   cell=0.8;  radius=0.01;  horizon=2000 ;;
    *) echo "Expected --arena mini|half|large" >&2; exit 2 ;;
esac
[[ $penalty =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer penalty" >&2; exit 2; }
if [[ $arena != mini || $penalty != 5 ]]; then
    variant+="-$arena-p$penalty"
fi
if [[ -n $seed ]]; then
    [[ $seed =~ ^[0-9]+$ ]] || { echo "Expected a nonnegative seed" >&2; exit 2; }
    flags+=(--seed "$seed")
    variant+="-seed$seed"
fi
case ${budget:-} in
    2m) updates=488 ;;
    4m) updates=976 ;;
    8m) updates=1952 ;;
    *) echo "Expected --max-steps 2M|4M|8M" >&2; exit 2 ;;
esac

# Preserve historical Mini names and refuse to overwrite a checkpoint.
run="coverage-$variant-$budget"
[[ ! -e saved_actor/$run ]] || { echo "Run already exists: $run" >&2; exit 1; }
echo "[$(date +%T)] Train $run"
exec python3 algorithm/coverage_ppo.py --static-obs --train-only --wandb-mode "$wandb_mode" "${flags[@]}" --run-name "$run" \
    --coverage-arena "${size[@]}" --coverage-cell-resolution "$cell" --coverage-robot-radius "$radius" \
    --coverage-max-steps "$horizon" --collision-penalty "$penalty" --coverage-updates "$updates"
