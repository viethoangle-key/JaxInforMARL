"""Shared command-line options and results format for the coverage experiments."""
import argparse
import csv
import json
from pathlib import Path

from config.mappo_config import NetworkConfig


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def coverage_parser(description, *, rl=False):
    parser = argparse.ArgumentParser(description=description)
    scenario = parser.add_mutually_exclusive_group(required=True)
    scenario.add_argument("--static-obs", action="store_true", help="evaluate on static obstacles")
    scenario.add_argument("--dynamic-obs", action="store_true", help="evaluate with a scripted moving obstacle")
    parser.add_argument("--coverage-max-steps", type=int, default=2000)
    parser.add_argument("--coverage-speed", type=float, default=0.15)
    parser.add_argument("--b1", action="store_true", help="stop outward velocity at arena boundaries")
    parser.add_argument("--g1", action="store_true", help="normalize XY and velocity, express relative goals in cells")
    parser.add_argument("--g2", action="store_true", help="normalize graph positions, velocities and edge distances")
    if rl:
        parser.add_argument("--nearest-unexplored", type=positive_int, metavar="K",
                            help="number of nearest unvisited cells in each observation (default 1)")
        parser.add_argument("--g3", action="store_true", help="embed entity types in graph attention")
        memory = parser.add_mutually_exclusive_group()
        memory.add_argument("--g4", action="store_true", help="skip only the actor GRU")
        memory.add_argument("--g6", "--actor-reset-interval", dest="actor_reset_interval",
                            type=positive_int, metavar="N", default=0, help="reset actor GRU every N decisions")
        parser.add_argument("--g7", type=positive_int, default=0, metavar="K",
                            help="cap the actor's G1 goal vectors at K cells during training and evaluation")
        parser.add_argument("--g9", choices=list("defghi"),
                            help="cell nodes: d scanned, e known, f corners, g shared corners, h center and size, i obstacle clearance")
        parser.add_argument("--g8", action="store_true", help="allow departure and sliding at obstacle contact during training and evaluation")
        parser.add_argument("--g5", action="store_true", help="pool local agent embeddings for the critic")
    parser.add_argument("--coverage-robot-radius", type=float, default=0.01)
    parser.add_argument("--coverage-arena", type=float, nargs=2, default=(5.4, 6.0),
                        metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--coverage-cell-resolution", type=float, default=0.8)
    parser.add_argument("--coverage-sensing-radius", type=float, default=2.0)
    parser.add_argument("--wall-penalty", type=float, default=0.0,
                        help="reward deducted per robot hitting the arena boundary until coverage completes")
    parser.add_argument("--collision-penalty", type=positive_int, default=5,
                        help="reward deducted per obstacle hit")
    parser.add_argument("--coverage-obstacle-density", type=float, default=0.10)
    parser.add_argument("--coverage-min-obstacle-shapes", type=int, default=2)
    return parser


def coverage_network_config(args):
    return NetworkConfig(gat_entity_type=args.g3, critic_x_agg=args.g5,
                         use_actor_rnn=not args.g4, actor_reset_interval=args.actor_reset_interval,
                         actor_goal_limit=args.g7 or getattr(args, "eval_a7", None) or 0)


def coverage_env_kwargs(args):
    if getattr(args, "g9", None) and not args.g3:
        raise ValueError("--g9 requires --g3 for cell type embeddings")
    return dict(
        num_agents=3, max_steps=args.coverage_max_steps, agent_max_speed=args.coverage_speed,
        robot_radius=args.coverage_robot_radius, stop_at_boundary=args.b1,
        allow_departure=getattr(args, "g8", False) or getattr(args, "eval_a8", False),
        **({"nearest_unexplored": args.nearest_unexplored} if getattr(args, "nearest_unexplored", None) else {}),
        **({"g9": args.g9} if getattr(args, "g9", None) else {}),
        normalize_observation=args.g1, normalize_graph=args.g2,
        agent_visibility_radius=[args.coverage_sensing_radius], entity_acceleration=5,
        collision_reward_coefficient=-float(args.collision_penalty),
        **({"wall_penalty": args.wall_penalty} if args.wall_penalty else {}),
        arena_width=args.coverage_arena[0], arena_height=args.coverage_arena[1],
        cell_resolution=args.coverage_cell_resolution, sensing_radius=args.coverage_sensing_radius,
        obstacle_density=args.coverage_obstacle_density, min_obstacle_shapes=args.coverage_min_obstacle_shapes,
    )


def write_results(policy, args, rows):
    settings = json.dumps(coverage_env_kwargs(args), sort_keys=True)
    for row in rows:
        row["settings"] = settings
    output = Path("output") / ("dynamic-obs" if args.dynamic_obs else "static-obs")
    output.mkdir(parents=True, exist_ok=True)
    results = output / f"{policy}.csv"
    with results.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Results written to {results}")
