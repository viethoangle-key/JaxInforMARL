#!/usr/bin/env bash
# bash scripts/eval.sh benchmark VERSION --exp-name g2 --layouts 20 --trace
# bash scripts/eval.sh holdout VERSION --exp-name g3 --g7 1  # Large 20–69
# bash scripts/eval.sh holdout 306 --exp-name g3 --g4 --eval-a7 1 --layout 70 --layouts 100
# holdout --arena nano|mini|small|large selects a single arena (default large).
# Add one of --eval-a1 (share maps), --eval-a2 (reset GRU), --eval-a3 (repeat 16).
# Or use --eval-a4 8 (reset interval), --eval-a5 0.9 (carry decay), --eval-a6 (scaled repeat).
# --eval-a7 K caps G1 goal distances in cells, optionally with --eval-a1 or --eval-a4 N.
# --eval-a8 allows movement along or away from an obstacle at contact.
# Add one of --eval-a9 (surface), --eval-a10 (waypoint), --eval-a11 (cell nodes).
# bash scripts/eval.sh trace 307 large 14 stochastic --exp-name g3 --g6 4 --eval-a7 1
# bash scripts/eval.sh benchmark fs && bash scripts/eval.sh holdout fs
# --num-agents 4 evaluates RL or FS with four robots in a separate cache.
# --action-seed changes stochastic sampling only. Seed 903 keeps the original cache.
# For holdout seeds 904+, use --stochastic-only to reuse seed 903's deterministic rows.
# --large-radius 0.005 changes the physical radius only in Large.
# --eval-a14 keeps Mini resolution and radius on both Mini and Large.
# bash scripts/eval.sh fs --static-obs
# python3 scripts/compare_versions.py 253 283
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

# Run one stage. FS and the original RL vs FS evaluation also accept --dynamic-obs.
command=${1:?Expected benchmark, trace, fs, rl, compare-fs, history, compare or export}
shift
trace=false
trace_modes=(deterministic stochastic)
trace_layout=0
case "$command" in
    fs) exec python3 -m algorithm.coverage_fs "$@" ;;
    rl) exec python3 -m algorithm.coverage_ppo "$@" ;;
    compare-fs) exec python3 -B scripts/eval_metrics.py --fs "$@" ;;
    history) exec python3 -B scripts/eval_metrics.py --history "$@" ;;
    compare) exec python3 -B scripts/compare_versions.py "$@" ;;
    export) exec python3 scripts/export_wandb_runs.py "$@" ;;
    benchmark|holdout|label) checkpoint=${1:?Supply an artifact version or local run name}; shift ;;
    trace)
        [[ $# -ge 4 && $2 =~ ^(nano|mini|small|large)$ && $3 =~ ^[0-9]+$ && $4 =~ ^(deterministic|stochastic)$ ]] ||
            { echo "Expected trace VERSION ARENA LAYOUT deterministic|stochastic" >&2; exit 2; }
        checkpoint=$1
        trace_arena=$2
        trace_layout=$3
        trace_modes=("$4")
        trace=true
        shift 4 ;;
    *) echo "Unknown command: $command" >&2; exit 2 ;;
esac

# Evaluate one checkpoint. A local run uses its training name until it has a version.
modes=2
if [[ $checkpoint == fs && ( $command == benchmark || $command == holdout ) ]]; then
    label=fs
    weights=(--b1)
    modes=1
elif [[ $checkpoint == coverage-* && $checkpoint =~ ^[[:alnum:]_.-]+$ ]]; then
    label=$checkpoint
    weights=(--checkpoint "saved_actor/$label/PPO_Runner_Checkpoint_final")
elif [[ $checkpoint =~ ^v?[0-9]+$ ]]; then
    label=v${checkpoint#v}
    weights=(--wandb-artifact "newitch123-lab/JaxInforMARL/PPO_RNN_Runner_State:$label")
else
    echo "Invalid checkpoint: $checkpoint" >&2
    exit 2
fi

# Keep training flags independent of the number of evaluation layouts.
ablation=
goal_limit=
a8=false
probe=
fixed_grid=false
large_radius=
parameter=
layouts=20
holdout_arena=large
agents=3
action_seed=903
stochastic_only=false
start=0
if [[ $command == holdout ]]; then start=20; layouts=50; fi
flags=()
extra=()
interval=
g7=
g8=false
g9=
while (( $# )); do
    if [[ $checkpoint == fs && $1 != --layout && $1 != --layouts && $1 != --num-agents && $1 != --arena ]]; then
        echo "FS accepts only layout and team size options" >&2; exit 2
    fi
    case $1 in
        --arena)
            [[ $command == holdout && ${2:-} =~ ^(nano|mini|small|large)$ ]] ||
                { echo "Use holdout --arena nano|mini|small|large" >&2; exit 2; }
            holdout_arena=$2; shift ;;
        --layout) start=$2; shift ;;
        --deterministic-only)
            [[ $command == holdout ]] || { echo "Use --deterministic-only with holdout" >&2; exit 2; }
            modes=1 ;;
        --stochastic-only|--stochastic_only)
            [[ $command == holdout ]] || { echo "Use --stochastic-only with holdout" >&2; exit 2; }
            stochastic_only=true ;;
        --num-agents) agents=${2:?Supply the team size}; shift ;;
        --action-seed) action_seed=${2:?Supply a sampling seed}; shift ;;
        --g7) g7=${2:?Supply a goal limit in cells}; shift ;;
        --g9) g9=${2:?Supply d, e, f, g, h or i}; shift ;;
        --g8) g8=true ;;
        --eval-a8) a8=true ;;
        --eval-a14) fixed_grid=true ;;
        --large-radius) large_radius=${2:?Supply a radius in meters}; shift ;;
        --eval-a9|--eval-a10|--eval-a11)
            [[ -z $probe ]] || { echo "Choose one of A9, A10, A11"; exit 2; }
            probe=$1 ;;
        --eval-a7)
            goal_limit=${2:?Supply a goal limit in cells}
            [[ $goal_limit =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer" >&2; exit 2; }
            shift ;;
        --eval-a[1-6])
            [[ -z $ablation ]] || { echo "Choose one evaluation flag" >&2; exit 2; }
            ablation=$1
            if [[ $1 == --eval-a4 || $1 == --eval-a5 ]]; then
                parameter=${2:?Supply a reset interval or carry factor}
                if [[ $1 == --eval-a4 ]]; then
                    [[ $parameter =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer" >&2; exit 2; }
                else
                    [[ $parameter =~ ^0\.[0-9]*[1-9][0-9]*$ ]] || { echo "Expected a factor such as 0.9" >&2; exit 2; }
                fi
                shift
            fi ;;
        --g6|--actor-reset-interval) interval=${2:?Supply an actor reset interval}; shift ;;
        --trace) trace=true ;;
        --layouts) layouts=$2; shift ;;
        --exp-name)
            case $2 in
                b) flags=() ;;
                b1) flags=(--b1) ;;
                g1) flags=(--b1 --g1) ;;
                g2) flags=(--b1 --g1 --g2) ;;
                g3) flags=(--b1 --g1 --g2 --g3) ;;
                g4) flags=(--b1 --g1 --g2 --g4) ;;
                g5) flags=(--b1 --g1 --g2 --g5) ;;
                g3-g5) flags=(--b1 --g1 --g2 --g3 --g5) ;;
                *) echo "Expected b|b1|g1|g2|g3|g4|g5|g3-g5" >&2; exit 2 ;;
            esac
            shift ;;
        --b1|--g1|--g2|--g3|--g4|--g5) extra+=("$1") ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
flags+=("${extra[@]}")
if [[ -n $interval ]]; then
    [[ $interval =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive reset interval" >&2; exit 2; }
    [[ " ${flags[*]} " != *" --g4 "* ]] || { echo "G6 requires the actor GRU" >&2; exit 2; }
    flags+=(--g6 "$interval")
    label+="-g6-$interval"
fi
if [[ -n $g7 ]]; then
    [[ $g7 =~ ^[1-9][0-9]*$ && -z $goal_limit && " ${flags[*]} " == *" --g1 "* ]] ||
        { echo "G7 requires a positive limit, G1 and no A7" >&2; exit 2; }
    flags+=(--g7 "$g7")
    label+="-g7-$g7"
fi
if "$g8"; then
    flags+=(--g8)
    label+="-g8"
fi
if [[ -n $g9 ]]; then
    [[ $g9 =~ ^[d-i]$ ]] || { echo "Expected --g9 d|e|f|g|h|i" >&2; exit 2; }
    flags+=(--g9 "$g9")
    label+="-g9$g9"
fi
[[ $layouts =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive layout count" >&2; exit 2; }
# Keep each evaluation separate from the original checkpoint cache.
if [[ -n $ablation ]]; then
    label+="-${ablation#--eval-}"
    flags+=("$ablation")
    if [[ -n $parameter ]]; then
        label+="-$parameter"
        flags+=("$parameter")
    fi
fi
if [[ -n $goal_limit ]]; then
    [[ -z $ablation || $ablation == --eval-a1 || $ablation == --eval-a4 ]] ||
        { echo "A7 only combines with A1 or A4" >&2; exit 2; }
    [[ " ${flags[*]} " == *" --g1 "* ]] || { echo "A7 requires G1" >&2; exit 2; }
    label+="-a7-$goal_limit"
    flags+=(--eval-a7 "$goal_limit")
fi
if "$a8"; then
    flags+=(--eval-a8)
    label+="-a8"
fi
if [[ -n $probe ]]; then
    flags+=("$probe")
    label+="-${probe#--eval-}"
fi
if "$fixed_grid"; then
    label+="-a14"
    if [[ $command == trace && $trace_arena != mini && $trace_arena != large ]]; then
        echo "A14 supports Mini and Large" >&2; exit 2
    fi
fi
if [[ -n $large_radius ]]; then
    [[ $large_radius =~ ^0\.[0-9]*[1-9][0-9]*$ ]] || { echo "Expected a radius such as 0.005" >&2; exit 2; }
    label+="-r$large_radius"
fi
root=${COVERAGE_BENCHMARK_ROOT:-output/benchmark}
[[ $action_seed =~ ^(0|[1-9][0-9]{0,9})$ && $action_seed -lt 4294967296 ]] ||
    { echo "Expected an unsigned 32-bit action seed" >&2; exit 2; }
base_label=$label
if [[ $action_seed != 903 ]]; then
    flags+=(--action-seed "$action_seed")
    label+="-action-$action_seed"
fi
[[ $agents =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive team size" >&2; exit 2; }
if [[ $agents != 3 ]]; then
    flags+=(--num-agents "$agents")
    label+="-agents-$agents"
    base_label+="-agents-$agents"
    root+="/agents-$agents"
fi
if [[ $command == label ]]; then echo "$label"; exit 0; fi
if "$fixed_grid"; then
    root+=/a14
    if [[ $command == benchmark && $layouts != 20 ]]; then root+="/layouts-$layouts"; fi
fi
if [[ $command == benchmark ]]; then mkdir -p "$root/$label"; fi
if [[ $command == holdout ]]; then
    [[ $start =~ ^(0|[1-9][0-9]*)$ ]] || { echo "Invalid start layout" >&2; exit 2; }
    # Reuse D for this exact team and range, or isolate S-only data from paired CSVs.
    range="$holdout_arena-$start-$((start + layouts - 1))"
    if "$stochastic_only"; then
        [[ $modes == 2 ]] || { echo "Choose only one benchmark mode" >&2; exit 2; }
        flags+=(--stochastic-only)
        base_csv="$root/$range/${base_label}_$holdout_arena.csv"
        if [[ -f $base_csv ]]; then
            flags+=(--reuse-deterministic "$base_csv")
        else
            modes=1
            root+=/stochastic
        fi
    elif [[ $modes == 1 && $checkpoint != fs ]]; then
        root+=/deterministic
        flags+=(--deterministic-only)
    fi
    holdout="$root/$range"
    mkdir -p "$holdout"
elif [[ $start != 0 ]]; then
    echo "--layout is for holdout only" >&2; exit 2
fi
if "$trace"; then mkdir -p "output/logs/$label" "output/gifs/$label"; fi

# Use identical arena settings for CSVs and optional GIFs.
arena() {
    local name=$1 width=$2 height=$3 steps=$4 cell=$5 radius=$6
    shift 6
    if [[ $name == large && -n $large_radius ]]; then radius=$large_radius; fi
    if [[ $command == trace && $name != "$trace_arena" ]]; then return 0; fi
    if [[ $command == holdout && $name != "$holdout_arena" ]]; then return 0; fi
    local args=(python3 algorithm/visualize_coverage.py --static-obs "${weights[@]}" --environment "$name"
        --coverage-arena "$width" "$height" --coverage-max-steps "$steps"
        --coverage-cell-resolution "$cell" --coverage-robot-radius "$radius" "$@")

    # Reuse migrated CSVs even when the filename contains the original pair.
    local files=("$root/$label"/*_"$name".csv)
    local csv="$root/$label/${label}_$name.csv"
    if [[ $command == holdout ]]; then
        args+=(--layout "$start")
        csv="$holdout/${label}_$name.csv"
        files=("$csv")
    fi
    if [[ $command == trace ]]; then
        # Trace a single case without rerunning or replacing benchmark data.
        args+=(--layout "$trace_layout" --stop-on-coverage)
        name+="-layout-$trace_layout"
    elif [[ -f ${files[0]} ]]; then
        if [[ ${#files[@]} != 1 || $(wc -l < "${files[0]}") != $((modes * layouts + 1)) ]]; then
            echo "Check the layout count in ${files[0]}" >&2
            exit 1
        fi
    else
        echo "[$(date +%T)] Benchmark $label $name"
        "${args[@]}" --layouts "$layouts" --benchmark-csv "$csv.tmp"
        mv "$csv.tmp" "$csv"
    fi
    if ! "$trace"; then return; fi

    # Publish a log only after the render succeeds.
    local mode suffix temp
    for mode in "${trace_modes[@]}"; do
        suffix=-debug-agents
        if [[ $mode == stochastic ]]; then
            args+=(--stochastic)
            suffix+=-stochastic
        fi
        local gif="output/gifs/$label/${label}_coverage-rl-${name}${suffix}.gif"
        local log="output/logs/$label/${label}_log-${name}${suffix}.txt"
        local gifs=(output/gifs/"$label"/*_coverage-rl-"$name$suffix".gif)
        local logs=(output/logs/"$label"/*_log-"$name$suffix".txt)
        if [[ -s ${gifs[0]} && -s ${logs[0]} ]]; then continue; fi
        echo "[$(date +%T)] Trace $label $name $mode"
        temp=$(mktemp -d "output/.trace.XXXXXXXX")
        "${args[@]}" --debug-agents --output "$temp/frame.gif" > "$temp/log"
        [[ -s "$temp/frame.gif" ]] && grep -q "agent=0" "$temp/log" || exit 1
        mv "$temp/frame.gif" "$gif"
        mv "$temp/log" "$log"
        rmdir "$temp"
    done
}

# Scale the Large timeout roughly with the number of cells at fixed resolution.
if "$fixed_grid"; then
    arena mini  0.25 0.25 100   0.05 0.005 "${flags[@]}"
    arena large 5.4  6.0  50000 0.05 0.005 "${flags[@]}"
    exit 0
fi

arena nano  0.05 0.05 25   0.01 0.001 "${flags[@]}"
arena mini  0.25 0.25 100  0.05 0.005 "${flags[@]}"
arena small 0.5  0.5  100  0.1  0.01  "${flags[@]}"
arena large 5.4  6.0  2000 0.8  0.01  "${flags[@]}"
