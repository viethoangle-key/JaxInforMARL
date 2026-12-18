#!/usr/bin/env bash
# bash scripts/eval.sh benchmark 253 --b1 --g1
# bash scripts/eval.sh --steps pair 253 G1_8M_VERSION [RUN1 RUN2]
# bash scripts/eval.sh --g2 pair 253 G2_4M_VERSION [RUN1 RUN2] [--layouts 100]
# bash scripts/eval.sh --trace local exp01
# bash scripts/eval.sh compare v241-v253 odxiy1bq hzdfoakc
# bash scripts/eval.sh fs --static-obs
# bash scripts/eval.sh compare-fs output/static-obs
set -euo pipefail
cd "$(dirname "$0")/.."

# Select the comparison and optional layout-0 traces.
group=G1
variants=(b1 b1-g1)
base=(--b1)
extra=(--g1)
trace=false
while true; do
    case ${1:-} in
        --g2) group=G2; variants=(b1-g1 b1-g1-g2); base=(--b1 --g1); extra=(--g2) ;;
        --steps) group=steps; variants=(b1-g1-4m b1-g1-8m); base=(--b1 --g1); extra=() ;;
        --trace) trace=true ;;
        *) break ;;
    esac
    shift
done
command=${1:?Expected benchmark, pair, local, traces, compare, fs, rl, compare-fs, history or export}
shift
project=newitch123-lab/JaxInforMARL
metrics=(python3 -B scripts/eval_metrics.py --group "$group")
output=output/$group

# Use the same layout count for both checkpoints.
layouts=20
if [[ $command == benchmark || $command == pair || $command == local || $command == --all ]]; then
    args=()
    while (( $# )); do
        if [[ $1 == --layouts ]]; then
            layouts=${2:?Supply a layout count}
            [[ $layouts =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive layout count" >&2; exit 2; }
            shift
        else
            args+=("$1")
        fi
        shift
    done
    set -- "${args[@]}"
fi

# Use identical arena settings for CSVs and optional GIFs.
arena() {
    local name=$1 width=$2 height=$3 steps=$4 cell=$5 radius=$6
    shift 6
    local args=(python3 algorithm/visualize_coverage.py --static-obs "${weights[@]}" --environment "$name"
        --coverage-arena "$width" "$height" --coverage-max-steps "$steps"
        --coverage-cell-resolution "$cell" --coverage-robot-radius "$radius" "$@")
    if [[ $command != traces ]]; then
        "${args[@]}" --benchmark-csv "$output/benchmarks/${label}_$name.csv"
    fi
    if ! "$trace"; then return; fi

    # Publish a log only after the render succeeds.
    local mode suffix temp
    for mode in deterministic stochastic; do
        suffix=-debug-agents
        if [[ $mode == stochastic ]]; then
            args+=(--stochastic)
            suffix+=-stochastic
        fi
        temp=$(mktemp -d "$output/.trace.XXXXXXXX")
        "${args[@]}" --debug-agents --output "$temp/frame.gif" > "$temp/log"
        [[ -s "$temp/frame.gif" ]] && grep -q "agent=0" "$temp/log" || exit 1
        if [[ $command == traces ]]; then
            rm "$temp/frame.gif"
        else
            mv "$temp/frame.gif" "$output/gifs/${label}_coverage-rl-${name}${suffix}.gif"
        fi
        mv "$temp/log" "$output/logs/${label}_log-${name}${suffix}.txt"
        rmdir "$temp"
    done
}

# Accept a local training name or a W&B artifact version.
benchmark() {
    local version=${1#v} label=$2 weights
    shift 2
    if [[ $version == coverage-* ]]; then
        weights=(--checkpoint "saved_actor/$version/PPO_Runner_Checkpoint_final")
    elif [[ $version =~ ^[0-9]+$ ]]; then
        weights=(--wandb-artifact "$project/PPO_RNN_Runner_State:v$version")
        if [[ $command == traces || $command == --all ]]; then
            [[ -d artifacts/newitch123-lab_JaxInforMARL_PPO_RNN_Runner_State_v$version ]] ||
                { echo "Missing cached v$version" >&2; exit 1; }
        fi
    else
        echo "Invalid checkpoint: $version" >&2
        exit 2
    fi
    mkdir -p "$output/benchmarks"
    if "$trace"; then mkdir -p "$output/logs" "$output/gifs"; fi
    arena nano  0.05 0.05 25   0.01 0.001 "$@"
    arena mini  0.25 0.25 100  0.05 0.005 "$@"
    arena small 0.5  0.5  100  0.1  0.01  "$@"
    arena large 5.4  6.0  2000 0.8  0.01  "$@"
}

# Run a single stage or prepare a pair of checkpoints.
case "$command" in
    fs|rl|--fs|--rl)
        module=coverage_fs
        if [[ $command == *rl ]]; then module=coverage_ppo; fi
        exec "${PYTHON:-python3}" -m "algorithm.$module" "$@" ;;
    compare-fs) exec "${metrics[@]}" --fs "$@" ;;
    compare) exec "${metrics[@]}" "$@" ;;
    history) exec "${metrics[@]}" --history "$@" ;;
    export) exec python3 scripts/export_wandb_runs.py "$@" ;;
    benchmark)
        checkpoint=${1:?Supply a version or local run name}
        shift
        label=$checkpoint
        if [[ $checkpoint != coverage-* ]]; then label=v${checkpoint#v}; fi
        benchmark "$checkpoint" "$label" --layouts "$layouts" "$@"
        exit ;;
    --all)
        output=output
        if [[ ${1:-} == --b1 ]]; then output=output/B1; fi
        for version in 208 214 225; do benchmark "$version" "v$version" --layouts "$layouts" "$@"; done
        exit ;;
    local)
        tag=${1:?Supply a shared tag}
        [[ $tag =~ ^[[:alnum:]_.-]+$ && $group != steps ]] || exit 2
        first="coverage-${variants[0]}-$tag"
        second="coverage-${variants[1]}-$tag"
        shift ;;
    pair|traces)
        first=${1#v}
        second=${2#v}
        [[ $first =~ ^[0-9]+$ && $second =~ ^[0-9]+$ && $first != "$second" ]] || exit 2
        tag="v$first-v$second"
        shift 2
        if [[ $command == traces ]]; then trace=true; [[ $# == 0 ]] || exit 2; fi ;;
    *) echo "Unknown command: $command" >&2; exit 2 ;;
esac

# Optional W&B histories follow the checkpoint order.
if [[ $# == 2 ]]; then
    python3 scripts/export_wandb_runs.py "$project/${1##*/}" "$project/${2##*/}"
elif [[ $# != 0 ]]; then
    echo "Supply both run IDs or neither" >&2
    exit 2
fi
benchmark "$first" "coverage-${variants[0]}-$tag" --layouts "$layouts" "${base[@]}"
benchmark "$second" "coverage-${variants[1]}-$tag" --layouts "$layouts" "${base[@]}" "${extra[@]}"
if [[ $command != traces ]]; then "${metrics[@]}" "$tag" "$@"; fi
