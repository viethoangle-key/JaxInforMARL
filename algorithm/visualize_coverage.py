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
from config.coverage_config import coverage_env_kwargs, coverage_parser
from envs.coverage_mpe_env import CoverageMPEEnvironment


def main():
    parser = coverage_parser(__doc__)
    parser.add_argument("--checkpoint", type=Path, help="local checkpoint or download destination")
    parser.add_argument("--wandb-artifact", help="coverage model artifact as ENTITY/PROJECT/ARTIFACT:VERSION")
    parser.add_argument("--layout", type=int, default=0, help="evaluation layout index used to derive the random key")
    parser.add_argument("--frame-stride", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("output/gifs/coverage.gif"))
    args = parser.parse_args()
    if args.frame_stride < 1:
        parser.error("--frame-stride must be positive")

    env_kwargs = coverage_env_kwargs(args)
    env = CoverageMPEEnvironment(moving=args.dynamic_obs, debug=True, **env_kwargs)
    if args.layout < 0:
        parser.error("--layout must be nonnegative")
    # Use FS when neither a local checkpoint nor an artifact was requested.
    checkpoint = args.checkpoint
    if checkpoint is None and args.wandb_artifact:
        name = args.wandb_artifact.replace("/", "_").replace(":", "_")
        checkpoint = Path("artifacts") / name
    if checkpoint is None:
        actions = FrontierSearch(env).actions
    else:
        # Restore locally when possible, and download only a missing checkpoint.
        if not checkpoint.exists():
            if not args.wandb_artifact:
                parser.error(f"checkpoint not found: {checkpoint}. Supply --wandb-artifact to download it.")
            import wandb

            artifact = wandb.Api().artifact(args.wandb_artifact, type="model")
            checkpoint = Path(artifact.download(root=str(checkpoint.resolve())))
        if not checkpoint.is_dir():
            parser.error(f"checkpoint must be a directory: {checkpoint}")

        from orbax.checkpoint import ArrayRestoreArgs, PyTreeCheckpointer

        from algorithm.coverage_ppo import make_actor_policy
        from config.mappo_config import EnvConfig, EnvKwArgs, MAPPOConfig

        kwargs = EnvKwArgs(
            **{key: value for key, value in env_kwargs.items() if key in EnvKwArgs._fields},
            add_target_goal_to_nodes=False,
        )
        config = MAPPOConfig.create(EnvConfig("CoverageMPEEnvironment", kwargs))
        with PyTreeCheckpointer() as checkpointer:
            # allow running artifacts trained on both jaxCPU and jaxGPU
            path = str(checkpoint.resolve())
            sharding = jax.sharding.SingleDeviceSharding(jax.local_devices()[0])
            restore_args = jax.tree.map(
                lambda _: ArrayRestoreArgs(sharding=sharding), checkpointer.metadata(path).item_metadata.tree
            )
            params = checkpointer.restore(path, restore_args=restore_args)["actor_train_params"]
        actions = make_actor_policy(config, params, env)()

    # Use the same policy-specific input path as the benchmark.
    @jax.jit
    def step(key, state, action):
        return env.step_policy(key, state, action, velocity_control=checkpoint is None)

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
        links.set_segments(positions[np.column_stack((np.zeros(len(visible), dtype=int), visible))])
        goal.set_offsets(np.asarray(obs[label][4:]).reshape(-1, 2))
        fig.suptitle(f"{float(state.elapsed_seconds):.1f} s  | Step={state.step} | Reward {reward:.3f}  |  Contacts {collisions}")

    # Record the first state, sampled steps, and the terminal state.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    collisions = 0
    writer = PillowWriter(fps=1)
    with writer.saving(fig, str(args.output), dpi=100):
        draw(0, collisions)
        writer.grab_frame()
        for i, key in enumerate(keys, start=1):
            obs, graph, state, reward, done, info = step(key, state, actions(state))
            collisions += int(info["collisions"].sum())
            finished = bool(done["__all__"])
            if i % args.frame_stride == 0 or finished:
                draw(float(reward[label]), collisions)
                writer.grab_frame()
                # plt.savefig(str(args.output).split(".")[-2] + f"_frame_{i:03d}.jpg")
            if finished:
                break
    plt.close(fig)


if __name__ == "__main__":
    main()
