"""Save one coverage rollout as a GIF using the environment's existing outputs."""
# Run from the repository root.
# FS: python3 algorithm/visualize_coverage.py --static-obs --output output/coverage-fs.gif
# RL: python3 algorithm/visualize_coverage.py --static-obs \
#       --checkpoint saved_actor/<run-name>/PPO_Runner_Checkpoint_final \
#       --output output/coverage-rl.gif
# Replace <run-name> with your run directory name. For a remote W&B run:
#   python3 algorithm/visualize_coverage.py --static-obs \
#       --wandb-artifact ENTITY/PROJECT/PPO_RNN_Runner_State:vN
# Downloads are cached in artifacts/. Pass --checkpoint to use a different
# local directory. An existing checkpoint directory takes precedence.
# Use --dynamic-obs for moving obstacles. For RL, match the checkpoint's
# arena and sensing settings. The GIF shows a fresh rollout of the saved actor.
# Add --debug-agents for per-step RL diagnostics or --stochastic to sample actions.
# Use --benchmark-csv output/eval.csv --layouts 20 to compare both modes without GIFs.

import csv
import sys
from pathlib import Path

# Support running this file directly from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from algorithm.coverage_fs import FrontierSearch
from config.coverage_config import coverage_env_kwargs, coverage_network_config, coverage_parser, positive_int
from envs.coverage_mpe_env import CoverageMPEEnvironment, evaluate_coverage


def physical_observation(env, observation):
    # Restore meters and m/s for the debug log and GIF.
    inputs = np.asarray(observation)
    pos, vel = inputs[:2], inputs[2:4]
    goals = inputs[4:].reshape(-1, 2)
    if env.normalize_observation:
        pos = pos * np.asarray(env.arena)
        vel = vel * float(env.entity_max_speed[0])
        goals = pos + goals * env.cell_resolution
    return pos, vel, goals


def print_agents(env, obs, graph, action, details, state, info, decision_step=None):
    # Pair the actor input with the displacement caused by that action.
    probs, hidden, embedding = map(np.asarray, details)
    decision = f"decision_step={decision_step} " if decision_step is not None else ""
    edges = graph[env.agent_labels[0]]
    senders, receivers = np.asarray(edges.senders), np.asarray(edges.receivers)
    names = ("STAY", "RIGHT", "LEFT", "UP", "DOWN")
    for i, label in enumerate(env.agent_labels):
        pos, vel, goals = physical_observation(env, obs[label])
        delta = goals[0] - pos
        moved = np.asarray(state.entity_positions[i]) - pos
        peers = (receivers == i) & (senders >= 0) & (senders < env.num_agents) & (senders != i)
        with np.printoptions(precision=5, suppress=True):
            print(f"step={int(state.step)} agent={i} action={names[int(action[i])]} {decision}action_probs={probs[i]} "
                  f"position={pos} velocity={vel} displacement={moved} goal_delta={delta} "
                  f"goal_delta_cells={delta / env.cell_resolution} boundary_hits={int(info['boundary_hits'][i])} "
                  f"visible_neighbors={peers.sum()} hidden_state_norm={hidden[i]:.4f} "
                  f"graph_embedding_norm={embedding[i]:.4f}")


def main():
    parser = coverage_parser(__doc__, rl=True)
    parser.add_argument("--num-agents", type=positive_int, default=3, help="team size at evaluation only")
    parser.add_argument("--action-seed", type=int, default=903, help="sampling seed independent of the layout")
    parser.add_argument("--checkpoint", type=Path, help="local checkpoint or download destination")
    parser.add_argument("--wandb-artifact", help="coverage model artifact as ENTITY/PROJECT/ARTIFACT:VERSION")
    parser.add_argument("--layout", type=int, default=0, help="evaluation layout index used to derive the random key")
    parser.add_argument("--debug-agents", action="store_true", help="print RL inputs and outcomes per robot")
    parser.add_argument("--stop-on-coverage", action="store_true", help="end the trace at first coverage like the benchmark")
    parser.add_argument("--stochastic", action="store_true", help="sample actions in the RL GIF")
    parser.add_argument("--benchmark-csv", type=Path, help="compare both RL modes without rendering")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--deterministic-only", action="store_true", help="skip stochastic benchmark rollouts")
    modes.add_argument("--stochastic-only", action="store_true", help="skip deterministic benchmark rollouts")
    parser.add_argument("--reuse-deterministic", type=Path, help="prepend deterministic rows from a matching CSV")
    parser.add_argument("--layouts", type=int, default=20, help="number of benchmark layouts starting at --layout")
    parser.add_argument("--environment", help="environment label in benchmark CSV")
    parser.add_argument("--frame-stride", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("output/gifs/coverage.gif"))
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--eval-a1", action="store_true", help="share maps across the whole team")
    variants.add_argument("--eval-a2", action="store_true", help="reset GRU before each action")
    variants.add_argument("--eval-a3", action="store_true", help="hold each action for 16 physics steps")
    variants.add_argument("--eval-a4", type=int, metavar="N", help="reset GRU every N decisions")
    variants.add_argument("--eval-a5", type=float, metavar="K", help="multiply GRU carry by K before each decision")
    variants.add_argument("--eval-a6", action="store_true", help="scale action repeat relative to Mini cells")
    parser.add_argument("--eval-a7", type=positive_int, metavar="K", help="cap G1 goal vectors at K cells")
    parser.add_argument("--eval-a8", action="store_true", help="allow departure and sliding at obstacle faces")
    probe = parser.add_mutually_exclusive_group()
    probe.add_argument("--eval-a9", action="store_true", help="measure graph offsets to obstacle surfaces")
    probe.add_argument("--eval-a10", action="store_true", help="follow the first waypoint to a local frontier")
    probe.add_argument("--eval-a11", action="store_true", help="add scanned unvisited cells to the graph")
    args = parser.parse_args()
    if not 0 <= args.action_seed < 2**32:
        parser.error("--action-seed must be an unsigned 32-bit integer")
    if args.g7 and (not args.g1 or args.eval_a7):
        parser.error("--g7 requires --g1 and cannot be combined with --eval-a7")
    if args.eval_a7 and (not args.g1 or any((args.eval_a2, args.eval_a3, args.eval_a5, args.eval_a6))):
        parser.error("--eval-a7 requires --g1 and can only be combined with --eval-a1 or --eval-a4")
    if args.eval_a4 is not None and args.eval_a4 < 1:
        parser.error("--eval-a4 requires a positive interval")
    if args.eval_a5 is not None and not 0 < args.eval_a5 < 1:
        parser.error("--eval-a5 requires a factor between 0 and 1")
    if args.frame_stride < 1:
        parser.error("--frame-stride must be positive")

    if args.layouts < 1:
        parser.error("--layouts must be positive")
    if args.benchmark_csv and (args.debug_agents or args.stochastic):
        parser.error("use --stochastic-only for stochastic benchmarks without per-step debug")
    if args.reuse_deterministic and not args.stochastic_only:
        parser.error("--reuse-deterministic requires --stochastic-only")
    if args.stochastic_only and not (args.benchmark_csv and (args.checkpoint or args.wandb_artifact)):
        parser.error("--stochastic-only requires an RL benchmark")
    env_kwargs = coverage_env_kwargs(args)
    env_kwargs["global_map_sharing"] = args.eval_a1
    env_kwargs.update(eval_a9=args.eval_a9, eval_a10=args.eval_a10, eval_a11=args.eval_a11)
    # Match Mini's maximum displacement per decision at the same speed and dt.
    repeat = 16 if args.eval_a3 else 1
    if args.eval_a6:
        repeat = max(1, round(args.coverage_cell_resolution / 0.05))
    # Keep the checkpoint's training team size in MAPPOConfig for the G3 embedding table.
    env = CoverageMPEEnvironment(moving=args.dynamic_obs, debug=args.benchmark_csv is None,
                                 **dict(env_kwargs, num_agents=args.num_agents))
    if args.layout < 0:
        parser.error("--layout must be nonnegative")
    # Use FS when neither a local checkpoint nor an artifact was requested.
    checkpoint = args.checkpoint
    fs = checkpoint is None and not args.wandb_artifact
    if fs:
        ablation = any(value for name, value in vars(args).items() if name.startswith("eval_a"))
        if args.stochastic or args.debug_agents or args.g9 or args.g7 or args.g8 or ablation:
            parser.error("RL evaluation requires --checkpoint or --wandb-artifact")
        def make_fs():
            return FrontierSearch(env).actions
    else:
        from algorithm.coverage_ppo import load_actor_params, make_actor_policy
        from config.mappo_config import EnvConfig, EnvKwArgs, MAPPOConfig

        kwargs = EnvKwArgs(
            **{key: value for key, value in env_kwargs.items() if key in EnvKwArgs._fields},
            add_target_goal_to_nodes=False,
        )
        config = MAPPOConfig.create(EnvConfig("CoverageMPEEnvironment", kwargs),
                                    network_config=coverage_network_config(args))
        try:
            params = load_actor_params(checkpoint, args.wandb_artifact)
        except FileNotFoundError as error:
            parser.error(str(error))

        # Apply the same intervention to the benchmark and rendered rollouts.
        options = dict(action_seed=args.action_seed, reset_interval=1 if args.eval_a2 else args.eval_a4,
                       carry_decay=args.eval_a5 or 1.0, action_repeat=repeat)

    # FS has one deterministic rollout per layout and fresh waypoints at reset.
    if args.benchmark_csv:
        layouts = range(args.layout, args.layout + args.layouts)
        rows = []
        artifact = "fs" if fs else args.wandb_artifact or str(checkpoint)
        environment = args.environment or f"{env.arena[0]}x{env.arena[1]}"
        if args.reuse_deterministic:
            with args.reuse_deterministic.open() as handle:
                rows = [row for row in csv.DictReader(handle) if row["deterministic"] == "True"]
            if (sorted(int(row["layout"]) for row in rows) != list(layouts)
                    or any(row["artifact"] != artifact or row["environment"] != environment
                           or row["scenario"] != ("dynamic" if args.dynamic_obs else "static") for row in rows)):
                parser.error(f"Deterministic rows do not match this benchmark: {args.reuse_deterministic}")

        # Only execute the requested policies, preserving D then S in paired CSVs.
        benchmark_modes = (False, True)
        if fs or args.deterministic_only:
            benchmark_modes = (False,)
        elif args.stochastic_only:
            benchmark_modes = (True,)
        for stochastic in benchmark_modes:
            policy = make_fs if fs else make_actor_policy(config, params, env, stochastic=stochastic, **options)
            for row in evaluate_coverage(env, policy, velocity_control=fs, layouts=layouts):
                row.update(artifact=artifact, environment=environment,
                           deterministic=not stochastic, obstacle_hits=row.pop("collisions"))
                rows.append(row)
        args.benchmark_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.benchmark_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return

    if fs:
        actions = make_fs()
    else:
        policy = make_actor_policy(config, params, env, stochastic=args.stochastic, debug=args.debug_agents, **options)
        actions = policy(args.layout)

    # Use the same policy-specific input path as the benchmark.
    @jax.jit
    def step(key, state, action):
        return env.step_policy(key, state, action, velocity_control=fs)

    # Match the benchmark's layout and motion keys.
    obs, graph, state = jax.jit(env.reset_layout)(jax.random.fold_in(jax.random.PRNGKey(901), args.layout))
    keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(902), args.layout), env.max_steps)
    label = env.agent_labels[0]
    width, height = map(float, env.arena)

    # Display the robot's actual map labels, graph edges, and observation target.
    colors = ListedColormap(["black", "white", "blue", "cyan"])
    fig, arena = plt.subplots(figsize=(6, 6), layout="constrained")
    arena.set(xlabel="X (m)", ylabel="Y (m)", title=f"{label} map and nearest unexplored cell",
              xlim=(0, width), ylim=(0, height), aspect="equal")
    x, y = [np.minimum(np.arange(n + 1) * env.cell_resolution, limit)
            for n, limit in zip(env.grid_shape, (width, height))]
    grid = arena.pcolormesh(x, y, np.zeros(env.grid_shape).T, cmap=colors, vmin=-1, vmax=2,
                           edgecolors="#d1d5db", linewidth=0.4)
    boxes = [arena.add_patch(Rectangle((0, 0), 0, 0, fill=False, edgecolor="#64748b"))
             for _ in range(env.num_landmarks)]
    links = LineCollection([], colors="#64748b", linestyles="dashed", linewidths=1)
    arena.add_collection(links)
    xy = np.asarray(state.entity_positions[:env.num_agents])
    robots = arena.scatter(*xy.T, c=["#1d4ed8"] + ["#f97316"] * (env.num_agents - 1), zorder=4)
    goal = arena.scatter([], [], marker="x", color="#b45309", zorder=5)

    def draw(reward, collisions):
        positions = np.asarray(state.entity_positions)
        robots.set_offsets(positions[:env.num_agents])
        grid.set_array(np.asarray(state.maps[0]).reshape(env.grid_shape).T)
        for artist, (low, high) in zip(boxes, env.obstacle_boxes(state)):
            artist.set_bounds(*map(float, low), *map(float, high - low))

        edges = graph[label]
        senders, receivers = np.asarray(edges.senders), np.asarray(edges.receivers)
        visible = senders[(receivers == 0) & (senders > 0)]
        # Map nodes have no corresponding physical entity in state.
        offsets = np.asarray(edges.equivariant_nodes)[visible, 0, 0, :2]
        endpoints = positions[0] + offsets * (env.cell_resolution if env.normalize_graph else 1)
        links.set_segments(np.stack([np.broadcast_to(positions[0], endpoints.shape), endpoints], axis=1))
        goal.set_offsets(physical_observation(env, obs[label])[2])
        fig.suptitle(f"{float(state.elapsed_seconds):.1f} s  | Step={state.step} | Reward {reward:.3f}  |  Contacts {collisions}")

    # Record the first state, sampled steps, and the terminal state.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    collisions = 0
    writer = PillowWriter(fps=1)
    with writer.saving(fig, str(args.output), dpi=100):
        draw(0, collisions)
        writer.grab_frame()
        for i, key in enumerate(keys, start=1):
            action = actions(state)
            if args.debug_agents:
                action, details = action
            previous_obs, previous_graph = obs, graph
            obs, graph, state, reward, done, info = step(key, state, action)
            if args.debug_agents:
                # A3 probabilities and hidden state belong to the last decision.
                decision_step = i - (i - 1) % repeat if repeat > 1 else None
                print_agents(env, previous_obs, previous_graph, action, details, state, info, decision_step)
            collisions += int(info["collisions"].sum())
            finished = bool(done["__all__"]) or (args.stop_on_coverage and int(state.completion_step) >= 0)
            if i % args.frame_stride == 0 or finished:
                draw(float(reward[label]), collisions)
                writer.grab_frame()
                # plt.savefig(str(args.output).split(".")[-2] + f"_frame_{i:03d}.jpg")
            if finished:
                break
    plt.close(fig)


if __name__ == "__main__":
    main()
