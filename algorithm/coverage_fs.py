"""Evaluate classical frontier search on held-out coverage layouts."""
# python3 -m algorithm.coverage_fs --static-obs
import numpy as np

from config.coverage_config import coverage_env_kwargs, coverage_parser, write_results
from envs.coverage_mpe_env import CoverageMPEEnvironment, evaluate_coverage, neighbors


class FrontierSearch:
    # Hardware-experiment weights and radii from the paper.
    GOAL_WEIGHT = 2.0
    COHESION_WEIGHT = 0.3
    ALIGNMENT_WEIGHT = 0.3
    SEPARATION_WEIGHT = 1.2
    WALL_WEIGHT = 1.0
    ALIGNMENT_RADIUS = 2.0
    SEPARATION_RADIUS = 1.0
    OBSTACLE_RADIUS = 0.58

    def __init__(self, env):
        self.env = env
        self.centers = np.asarray(env.centers)
        self.adjacent = [{cell: tuple(neighbors(cell, env.grid_shape, diagonal))
                          for cell in np.ndindex(env.grid_shape)} for diagonal in (False, True)]
        self.waypoints = [None] * env.num_agents
        self.age = np.zeros(env.num_agents, int)
        self.speed = np.asarray(env.entity_max_speed[:env.num_agents])
        self.cell_resolution = env.cell_resolution
        self.arena = np.asarray(env.arena)
        self.radius = env.ROBOT_RADIUS
        self.box_low = np.asarray(env.cell_low) - self.radius
        self.box_high = np.asarray(env.cell_high) + self.radius

        # Try the requested heading first, then angular offsets in closeness order.
        angles = np.deg2rad(np.arange(-170, 181, 10))
        angles = angles[np.argsort(np.abs(angles), kind="stable")]
        self.heading_cos = np.cos(angles)
        self.heading_sin = np.sin(angles)

    def waypoint(self, start, position, known, blocked):
        adjacent, diagonal = self.adjacent
        # Section 3.3, Algorithm 1: search through locally known traversable cells.
        queue = [start]
        first = {start: start}
        unvisited = set()
        for cell in queue:
            if known[cell] == self.env.SCANNED and cell not in blocked and cell != start:
                unvisited.add(cell)
            for other in adjacent[cell]:
                if other not in first and other not in blocked and known[other] in (self.env.SCANNED, self.env.VISITED):
                    first[other] = other if cell == start else first[cell]
                    queue.append(other)

        # Algorithm 2 and Eq. 38: eight-connected regions, distance minus region size.
        # Use cell units for distance and fixed weights across all layouts.
        best = None
        while unvisited:
            seed = min(unvisited)
            unvisited.remove(seed)
            region = [seed]
            for cell in region:
                for other in diagonal[cell]:
                    if other in unvisited:
                        unvisited.remove(other)
                        region.append(other)
            frontier = [cell for cell in region if any(known[n] == self.env.UNSCANNED for n in adjacent[cell])]
            for cell in frontier or region:
                distance = np.linalg.norm((self.centers[cell] - position) / self.cell_resolution)
                candidate = (not frontier, distance - 0.1 * len(region), cell)
                if best is None or candidate < best:
                    best = candidate
        return first[best[-1]] if best else None

    def flock_velocity(self, agent, waypoint, positions, velocities, distance, radius):
        # Steer toward the frontier waypoint and account for nearby robots.
        position = positions[agent]
        offsets = positions - position
        speed = self.speed[agent]
        force = velocities[agent] / speed
        if waypoint is not None:
            goal = self.centers[waypoint] - position
            force += self.GOAL_WEIGHT * goal / max(np.linalg.norm(goal), speed * self.env.dt)

        peers = np.arange(self.env.num_agents) != agent
        cohesion = peers & (distance <= radius)
        alignment = peers & (distance <= min(radius, self.ALIGNMENT_RADIUS))
        separation = peers & (distance < min(radius, self.SEPARATION_RADIUS)) & (distance > 0)
        if cohesion.any():
            force += self.COHESION_WEIGHT * offsets[cohesion].mean(0) / radius
        if alignment.any():
            force += self.ALIGNMENT_WEIGHT * (velocities[alignment].mean(0) - velocities[agent]) / speed
        if separation.any():
            close = distance[separation]
            away = -offsets[separation] / close[:, None]
            force += self.SEPARATION_WEIGHT * (away * (1 - close / self.SEPARATION_RADIUS)[:, None]).sum(0)

        # Keep the wall steering inside the physical boundary so it can act before contact.
        margin = 2 * self.radius
        force += self.WALL_WEIGHT * ((position < margin).astype(float) - (position > self.arena - margin))
        return speed * force / max(1, np.linalg.norm(force))

    def safe_velocity(self, position, desired, known, peer_offsets):
        # Apply the paper's safe-heading rule at the requested speed.
        x, y = desired
        candidates = np.column_stack((self.heading_cos * x - self.heading_sin * y,
                                      self.heading_sin * x + self.heading_cos * y))
        travel = candidates * self.env.dt
        endpoints = position + travel
        blocked = ((endpoints < self.radius) | (endpoints > self.arena - self.radius)).any(-1)

        # Reject trajectories through nearby known obstacle cells, using swept segments.
        offsets = np.maximum(self.box_low - position, position - self.box_high)
        near_box = (known.ravel() == self.env.OBSTACLE) & (
            np.linalg.norm(np.maximum(offsets, 0), axis=1) <= self.OBSTACLE_RADIUS)
        if near_box.any():
            delta = travel[:, None, :]
            parallel = delta == 0
            low = self.box_low[near_box] - position
            high = self.box_high[near_box] - position
            inverse = 1 / np.where(parallel, 1, delta)
            first, last = low * inverse, high * inverse
            entry = np.where(parallel, -np.inf, np.minimum(first, last)).max(-1)
            exit = np.where(parallel, np.inf, np.maximum(first, last)).min(-1)
            outside = (parallel & ((low > 0) | (high < 0))).any(-1)
            blocked |= (~outside & (exit >= np.maximum(entry, 0)) & (entry <= 1)).any(-1)

        # Exclude headings that would approach a peer within one robot diameter.
        length_squared = (travel ** 2).sum(-1, keepdims=True)
        closest = np.clip((travel @ peer_offsets.T) / np.maximum(length_squared, 1e-12), 0, 1)
        clearance = np.linalg.norm(closest[..., None] * travel[:, None] - peer_offsets, axis=-1)
        blocked |= ((clearance < 2 * self.radius)
                    & (clearance < np.linalg.norm(peer_offsets, axis=-1))).any(-1)
        safe = np.flatnonzero(~blocked)
        return candidates[safe[0]] if safe.size else np.zeros(2)

    def actions(self, state):
        positions = np.asarray(state.entity_positions[:self.env.num_agents])
        velocities = np.asarray(state.entity_velocities[:self.env.num_agents])
        maps = np.asarray(state.maps).reshape(self.env.num_agents, *self.env.grid_shape)
        peer_ranges = np.minimum(self.env.sensing_radius, np.asarray(state.agent_visibility_radius))
        cells = [tuple(cell) for cell in np.asarray(self.env.cells(positions))]
        actions = np.zeros((self.env.num_agents, 2), np.float32)
        for i, cell in enumerate(cells):
            distance = np.linalg.norm(positions - positions[i], axis=1)
            nearby = (distance <= peer_ranges[i]) & (np.arange(self.env.num_agents) != i)
            blocked = {cells[j] for j in np.flatnonzero(nearby)}

            # Replan when the next cell is reached, blocked, or taking too long.
            waypoint = self.waypoints[i]
            if (waypoint is None or waypoint in blocked or maps[i][waypoint] == self.env.OBSTACLE
                    or self.age[i] > 2 * self.cell_resolution / (self.speed[i] * self.env.dt)
                    or np.linalg.norm(self.centers[waypoint] - positions[i]) <= self.speed[i] * self.env.dt):
                waypoint = self.waypoint(cell, positions[i], maps[i], blocked)
                self.waypoints[i], self.age[i] = waypoint, 0
            self.age[i] += 1

            # Send the flocking velocity directly, adjusting its heading only for safety.
            desired = self.flock_velocity(i, waypoint, positions, velocities, distance, peer_ranges[i])
            actions[i] = self.safe_velocity(positions[i], desired, maps[i], positions[nearby] - positions[i])
        return actions


def main():
    args = coverage_parser(__doc__).parse_args()
    env = CoverageMPEEnvironment(moving=args.dynamic_obs, **coverage_env_kwargs(args))

    def make_policy():
        return FrontierSearch(env).actions

    write_results("fs", args, evaluate_coverage(env, make_policy, velocity_control=True))


if __name__ == "__main__":
    main()
