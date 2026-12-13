"""Train recurrent MAPPO for coverage and evaluate it on held-out layouts."""
import os
import sys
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
from config.coverage_config import coverage_env_kwargs, coverage_parser, write_results
from config.mappo_config import EnvConfig, EnvKwArgs, MAPPOConfig, TrainingConfig, WandbConfig
from envs.coverage_mpe_env import CoverageMPEEnvironment, evaluate_coverage
from envs.wrapper import LogWrapper, MPEWorldStateWrapper
from model.actor_critic_rnn import GraphAttentionActorRNN, ScannedRNN


def make_actor_policy(config, params, env):
    actor = GraphAttentionActorRNN(env.action_space_for_agent(env.agent_labels[0]).n, config)

    @jax.jit
    def actor_actions(state, hidden):
        obs = batchify(env.get_observation(state), env.agent_labels, env.num_agents)
        graph = jax.tree.map(lambda x: x[None], env.get_graph(state))
        graph = batchify_graph(graph, env.agent_labels_to_index)
        hidden, pi, _ = actor.apply(params, hidden, (
            obs[None], jax.tree.map(lambda x: x[None], graph),
            jnp.zeros((1, env.num_agents), bool)))
        return pi.mode()[0], hidden

    def reset():
        hidden = ScannedRNN.initialize_carry(env.num_agents, config.network_config.gru_hidden_dim)

        def actions(state):
            nonlocal hidden
            action, hidden = actor_actions(state, hidden)
            return action

        return actions

    return reset


def main():
    parser = coverage_parser(__doc__)
    parser.add_argument("--coverage-updates", type=int, help="override the number of PPO updates")
    args = parser.parse_args()
    if args.coverage_updates is not None and args.coverage_updates <= 0:
        parser.error("--coverage-updates must be positive")

    env_kwargs = coverage_env_kwargs(args)
    ppo_env_kwargs = EnvKwArgs(
        **{name: env_kwargs[name] for name in EnvKwArgs._fields if name in env_kwargs},
        add_target_goal_to_nodes=False,
    )
    training = TrainingConfig()
    if args.coverage_updates is not None:
        training = training._replace(total_timesteps=(
            args.coverage_updates * training.num_envs * training.ppo_config.num_steps_per_update))
    config = MAPPOConfig.create(
        EnvConfig("CoverageMPEEnvironment", ppo_env_kwargs),
        training,
        wandb_config=WandbConfig(name=f"coverage-{uuid4().hex[:8]}", mode="offline"),
    )
    static_env = CoverageMPEEnvironment(**env_kwargs)
    env = LogWrapper(MPEWorldStateWrapper(static_env))

    dict_config = config_to_dict(config)
    dict_config["coverage_env"] = env_kwargs
    dict_config["evaluation_scenario"] = "dynamic" if args.dynamic_obs else "static"
    wandb.init(
        entity=config.wandb_config.entity,
        project=config.wandb_config.project,
        mode=config.wandb_config.mode,
        config=dict_config,
        name=config.wandb_config.name,
    )
    rng = jax.random.PRNGKey(config.training_config.seed)
    with jax.disable_jit(False):
        train_jit = jax.jit(make_train(config, env=env))
        out = train_jit(rng)
        block_until_ready(out)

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

    evaluation = CoverageMPEEnvironment(moving=True, **env_kwargs) if args.dynamic_obs else static_env
    rows = evaluate_coverage(evaluation, make_actor_policy(config, actor_params, evaluation))
    for row in rows:
        row.update(training_seed=training.seed, ppo_updates=config.derived_values.num_updates)
    write_results("rl", args, rows)


if __name__ == "__main__":
    main()
