"""Train recurrent MAPPO for coverage and evaluate it on held-out layouts."""
# python3 algorithm/coverage_ppo.py --static-obs --train-only --b1 --g1 --g2 --coverage-updates 976
import os
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

if not __package__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import orbax
import wandb
from flax.training import orbax_utils
from jax import block_until_ready

from algorithm.marl_ppo import batchify, batchify_graph, make_train
from config.config_format_conversion import config_to_dict
from config.coverage_config import coverage_env_kwargs, coverage_network_config, coverage_parser, write_results
from config.mappo_config import EnvConfig, EnvKwArgs, MAPPOConfig, TrainingConfig, WandbConfig
from envs.coverage_mpe_env import CoverageMPEEnvironment, evaluate_coverage
from envs.wrapper import LogWrapper, MPEWorldStateWrapper
from model.actor_critic_rnn import GraphAttentionActorRNN, ScannedRNN


def load_actor_params(checkpoint, artifact=None, *, offline=False):
    # Reuse the evaluation cache, including when switching between CPU and GPU.
    if checkpoint is None:
        checkpoint = Path("artifacts") / artifact.replace("/", "_").replace(":", "_")
    if not checkpoint.exists() and artifact and not offline:
        model = wandb.Api().artifact(artifact, type="model")
        checkpoint = Path(model.download(root=str(checkpoint.resolve())))
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Actor checkpoint directory not found: {checkpoint}")

    path = str(checkpoint.resolve())
    sharding = jax.sharding.SingleDeviceSharding(jax.local_devices()[0])
    with orbax.checkpoint.PyTreeCheckpointer() as checkpointer:
        restore_args = jax.tree.map(
            lambda _: orbax.checkpoint.ArrayRestoreArgs(sharding=sharding),
            checkpointer.metadata(path).item_metadata.tree,
        )
        return checkpointer.restore(path, restore_args=restore_args)["actor_train_params"]


def make_actor_policy(config, params, env, *, stochastic=False, debug=False,
                      reset_interval=None, carry_decay=1.0, action_repeat=1, action_seed=903):
    if reset_interval is None:
        reset_interval = config.network_config.actor_reset_interval
    actor = GraphAttentionActorRNN(env.action_space_for_agent(env.agent_labels[0]).n, config)

    @jax.jit
    def actor_actions(state, hidden, key):
        obs = batchify(env.get_observation(state), env.agent_labels, env.num_agents)
        graph = jax.tree.map(lambda x: x[None], env.get_graph(state))
        graph = batchify_graph(graph, env.agent_labels_to_index)
        # Decay only the previous GRU state, before processing the new observation.
        if carry_decay != 1.0:
            hidden = hidden * carry_decay
        hidden, pi, features = actor.apply(params, hidden, (
            obs[None], jax.tree.map(lambda x: x[None], graph),
            jnp.zeros((1, env.num_agents), bool)))
        # Keep policy sampling independent of the layout and motion keys.
        action = pi.sample(seed=jax.random.fold_in(key, state.step)) if stochastic else pi.mode()
        if debug:
            embedding = features[0, :, obs.shape[-1]:]
            details = (pi.probs[0], jnp.linalg.norm(hidden, axis=-1), jnp.linalg.norm(embedding, axis=-1))
            return (action[0], details), hidden
        return action[0], hidden

    def reset(layout=0):
        key = jax.random.fold_in(jax.random.PRNGKey(action_seed), layout)
        hidden = ScannedRNN.initialize_carry(env.num_agents, config.network_config.gru_hidden_dim)

        # Hold the sampled action between decisions. Physics still runs every step.
        initial_hidden = hidden
        decisions = 0
        remaining = 0
        action = None

        def actions(state):
            nonlocal hidden, decisions, remaining, action
            if remaining == 0:
                if reset_interval and decisions % reset_interval == 0:
                    hidden = initial_hidden
                action, hidden = actor_actions(state, hidden, key)
                decisions += 1
                remaining = action_repeat
            remaining -= 1
            return action

        return actions

    return reset


def main():
    parser = coverage_parser(__doc__, rl=True)
    parser.add_argument("--run-name", help="name for W&B, the local checkpoint and evaluation CSV")
    parser.add_argument("--init-actor", help="fine-tune a W&B version or local coverage-* run with a fresh critic")
    parser.add_argument("--wandb-mode", choices=("online", "offline"), default="online",
                        help="use offline to store W&B metrics and artifacts locally without login")
    parser.add_argument("--train-only", action="store_true", help="skip evaluation after saving the checkpoint")
    parser.add_argument("--coverage-updates", type=int, help="override the number of PPO updates")
    parser.add_argument("--seed", type=int, default=TrainingConfig().seed)
    parser.add_argument("--timing", action="store_true", help="time training and evaluation including JIT")
    args = parser.parse_args()
    if args.timing:
        start = perf_counter()
        print(f"JAX {jax.__version__} device={jax.devices()[0]}")
    if args.g7 and not args.g1:
        parser.error("--g7 requires --g1")
    if args.run_name and (os.path.basename(args.run_name) != args.run_name or args.run_name in (".", "..")):
        parser.error("--run-name must be a single directory name")
    if args.coverage_updates is not None and args.coverage_updates <= 0:
        parser.error("--coverage-updates must be positive")

    env_kwargs = coverage_env_kwargs(args)
    ppo_env_kwargs = EnvKwArgs(
        **{name: env_kwargs[name] for name in EnvKwArgs._fields if name in env_kwargs},
        add_target_goal_to_nodes=False,
    )
    training = TrainingConfig(seed=args.seed)
    if args.coverage_updates is not None:
        training = training._replace(total_timesteps=(
            args.coverage_updates * training.num_envs * training.ppo_config.num_steps_per_update))
    config = MAPPOConfig.create(
        EnvConfig("CoverageMPEEnvironment", ppo_env_kwargs),
        training,
        network_config=coverage_network_config(args),
        wandb_config=WandbConfig(name=args.run_name or f"coverage-{uuid4().hex[:8]}", mode=args.wandb_mode),
    )
    static_env = CoverageMPEEnvironment(**env_kwargs)
    env = LogWrapper(MPEWorldStateWrapper(static_env))
    # Match the GAT initialization to the extra vertex or cell-size attributes.
    env.graph_feature_dim = static_env.graph_feature_dim

    dict_config = config_to_dict(config)
    dict_config["coverage_env"] = env_kwargs
    dict_config["evaluation_scenario"] = "dynamic" if args.dynamic_obs else "static"
    # Saved coverage checkpoints contain only the actor. Start the critic and both optimizers fresh.
    initial_actor = None
    fine_tune = {}
    if args.init_actor:
        version = args.init_actor.removeprefix("v")
        if version.isdecimal():
            wb = config.wandb_config
            source = f"{wb.entity}/{wb.project}/PPO_RNN_Runner_State:v{version}"
            initial_actor = load_actor_params(None, source, offline=args.wandb_mode == "offline")
        elif args.init_actor.startswith("coverage-") and Path(args.init_actor).name == args.init_actor:
            source = Path("saved_actor") / args.init_actor / "PPO_Runner_Checkpoint_final"
            initial_actor = load_actor_params(source)
        else:
            parser.error("--init-actor requires a W&B version or local coverage-* run")
        fine_tune = dict(actor_lr_scale=0.1, actor_warmup_updates=min(10, config.derived_values.num_updates - 1))
        dict_config["fine_tune"] = dict(init_actor=str(source), **fine_tune)

    wandb.init(
        entity=config.wandb_config.entity,
        project=config.wandb_config.project,
        mode=config.wandb_config.mode,
        config=dict_config,
        name=config.wandb_config.name,
    )
    rng = jax.random.PRNGKey(config.training_config.seed)
    # Include compilation and wait for training callbacks before stopping the timer.
    if args.timing:
        train_start = perf_counter()
    with jax.disable_jit(False):
        train_jit = jax.jit(make_train(config, env=env, **fine_tune))
        out = train_jit(rng, initial_actor)
        block_until_ready(out)
    if args.timing:
        jax.effects_barrier()
        train_time = perf_counter() - train_start
        print(f"Train + JIT: {train_time:.2f}s")

    runner_state = out["runner_state"]
    actor_params = runner_state.update_step_runner_state.network_train_states.actor_train_state.params
    out = {"actor_train_params": actor_params}

    if config.wandb_config.save_model:
        model_artifact = wandb.Artifact(
            "PPO_RNN_Runner_State", type="model", metadata=dict_config
        )
        running_script_path = os.path.abspath(".")
        checkpoint_dir = os.path.join(
            running_script_path,
            f"saved_actor/{wandb.run.name}/PPO_Runner_Checkpoint_final",
        )
        orbax_checkpointer = orbax.checkpoint.PyTreeCheckpointer()
        save_args = orbax_utils.save_args_from_target(out)
        orbax_checkpointer.save(checkpoint_dir, out, save_args=save_args)
        model_artifact.add_dir(checkpoint_dir)

        wandb.log_artifact(model_artifact)

    wandb.finish()
    if args.train_only:
        return

    evaluation = CoverageMPEEnvironment(moving=True, **env_kwargs) if args.dynamic_obs else static_env
    # Measure policy evaluation separately from checkpoint and CSV writes.
    if args.timing:
        eval_start = perf_counter()
    rows = evaluate_coverage(evaluation, make_actor_policy(config, actor_params, evaluation))
    if args.timing:
        block_until_ready(rows)
        eval_time = perf_counter() - eval_start
        print(f"Eval + JIT: {eval_time:.2f}s ({len(rows)} rows)")
    for row in rows:
        row.update(training_seed=training.seed, ppo_updates=config.derived_values.num_updates)
    write_results(args.run_name or "rl", args, rows)
    if args.timing:
        total = perf_counter() - start
        print(f"Other: {total - train_time - eval_time:.2f}s | Total: {total:.2f}s")


if __name__ == "__main__":
    main()
