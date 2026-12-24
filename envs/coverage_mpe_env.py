"""
TODO:
1. Uses human readable language to implement obstacle cell values (Line 108-148)
2. Make sure entity type (`0` agent, `1` goal, `2` obstacle) (do we need obstacle = 2, and/or a goal for each N_NEAREST_UNEXPLORED?)


SUMMARY:
- Init looks fine, except these todos number 1 and 2
- Could test scaling from small to large environments:
Nano: python3 algorithm/visualize_coverage.py --coverage-arena 0.05 0.05 --coverage-max-steps 25 --coverage-cell-resolution 0.01 --coverage-robot-radius 0.001 --static-obs
Reached episode reward > 0, step reward > 0 at step 8, 8 respectively
Mini: python3 algorithm/visualize_coverage.py --coverage-arena 0.25 0.25 --coverage-max-steps 100 --coverage-cell-resolution 0.05 --coverage-robot-radius 0.005 --static-obs
Reached episode reward > 0, step reward > 0 at step 40, 36 respectively
Small: python3 algorithm/visualize_coverage.py --coverage-arena 0.5 0.5 --coverage-max-steps 100 --coverage-cell-resolution 0.1 --coverage-robot-radius 0.01 --static-obs
Reached episode reward > 0, step reward > 0 at step 99, 91 respectively
Large: ROBOT_RADIUS = 0.05, python3 algorithm/visualize_coverage.py --coverage-arena 5.4 6.0 --coverage-max-steps 2000 --coverage-cell-resolution 0.8 --static-obs
Reached episode reward > 0, step reward > 0 at step 1479, 1318 respectively
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .spaces import Box
from .target_mpe_env import GraphsTupleWithAgentIndex, TargetMPEEnvironment


class CoverageState(NamedTuple):
    entity_positions: jax.Array
    entity_velocities: jax.Array
    agent_communication_message: jax.Array
    agent_visibility_radius: jax.Array
    step: jax.Array
    obstacle_cells: jax.Array
    reachable: jax.Array
    maps: jax.Array
    covered: jax.Array
    elapsed_seconds: jax.Array
    completion_step: jax.Array
    episode_collisions: jax.Array
    episode_boundary_hits: jax.Array


def neighbors(cell, shape, diagonal=False):
    x, y = cell
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if (dx or dy) and (diagonal or abs(dx) + abs(dy) == 1):
                i, j = x + dx, y + dy
                if 0 <= i < shape[0] and 0 <= j < shape[1]:
                    yield i, j


def segment_boxes(start, end, low, high, *, include_touches=True, allow_departure=False):
    """Return entry fractions for every box intersected by each segment."""
    delta = (end - start)[:, None]
    parallel = delta == 0
    inverse = 1 / jnp.where(parallel, 1, delta)
    a, b = (low - start[:, None]) * inverse, (high - start[:, None]) * inverse
    entry = jnp.where(parallel, -jnp.inf, jnp.minimum(a, b)).max(-1)
    exit = jnp.where(parallel, jnp.inf, jnp.maximum(a, b)).min(-1)
    # Collisions include contact. Coverage requires a segment inside the cell.
    entry = jnp.maximum(entry, 0)
    if include_touches:
        outside = (parallel & ((start[:, None] < low) | (start[:, None] > high))).any(-1)
        intersects = (exit >= entry) & (entry <= 1)
        if allow_departure:
            # A8: keep first hits, including arrivals along the extension of a face.
            touching = ((start[:, None] >= low) & (start[:, None] <= high)).all(-1)
            on_low = (start[:, None] == low) & (delta <= 0)
            on_high = (start[:, None] == high) & (delta >= 0)
            intersects &= ~(touching & (on_low | on_high).any(-1))
    else:
        outside = (parallel & ((start[:, None] < low) | (start[:, None] >= high))).any(-1)
        intersects = jnp.minimum(exit, 1) > entry
    return jnp.where(~outside & intersects, entry, jnp.inf)


class CoverageMPEEnvironment(TargetMPEEnvironment):
    OBSTACLE, UNSCANNED, VISITED, SCANNED = -1, 0, 1, 2
    N_NEAREST_UNEXPLORED = 1
    ONE_TIME_DEATH_REWARD = 5.0
    REMAINING_CELL_PENALTY = 5.0 #0.1 for cell_penalty * remaining, try 5.0 for cell_penalty * remaining / total. It reaches positive at late episodes for both small and large env, makes it more scalable

    def __init__(self, arena_width=5.4, arena_height=6.0, cell_resolution=0.8,
                 sensing_radius=2.0, obstacle_density=0.10, min_obstacle_shapes=2,
                 moving=False, agent_previous_obs_stack_size=1, debug=False, robot_radius=0.001,
                 stop_at_boundary=False, normalize_observation=False, normalize_graph=False,
                 global_map_sharing=False, allow_departure=False, eval_a9=False,
                 eval_a10=False, eval_a11=False, g9=None, wall_penalty=0.0, nearest_unexplored=None, **kwargs):
        if not np.isfinite(wall_penalty) or wall_penalty < 0:
            raise ValueError("Wall penalty must be finite and nonnegative")
        self.wall_penalty = wall_penalty
        if g9 not in (None, "d", "e", "f", "g", "h", "i"):
            raise ValueError("Expected G9 variant d, e, f, g, h or i")
        self.g9 = g9
        self.graph_feature_dim = 2 + {"g": 4 * 5, "h": 2, "i": 3}.get(g9, 0)
        if g9 and (eval_a9 or eval_a11):
            raise ValueError("G9 cannot be combined with A9 or A11")
        self.eval_a9, self.eval_a10, self.eval_a11 = eval_a9, eval_a10, eval_a11
        self.allow_departure = allow_departure
        self.debug = debug
        self.stop_at_boundary = stop_at_boundary
        self.normalize_observation = normalize_observation
        self.normalize_graph = normalize_graph
        self.global_map_sharing = global_map_sharing
        if robot_radius <= 0:
            raise ValueError("Robot radius must be positive")
        self.ROBOT_RADIUS = robot_radius
        if min(arena_width, arena_height, cell_resolution, sensing_radius) <= 0:
            raise ValueError("Arena dimensions, cell resolution and sensing radius must be positive")
        if agent_previous_obs_stack_size != 1:
            raise ValueError("Coverage uses one observation frame")
        kwargs.setdefault("agent_max_speed", 0.15)
        kwargs.setdefault("agent_visibility_radius", [2.0])
        kwargs.setdefault("add_self_edges_to_nodes", True)
        kwargs.setdefault("collision_reward_coefficient", -5.0)
        kwargs.setdefault("max_steps", 400)
        kwargs["add_target_goal_to_nodes"] = False
        super().__init__(**kwargs, one_time_death_reward=self.ONE_TIME_DEATH_REWARD)
        if self.entity_max_speed[0] <= 0 or self.max_steps <= 0:
            raise ValueError("Coverage requires a positive speed cap and step limit")

        # Pre-computes variables of cell coordinates and whether cells are neighbors
        arena = np.array([arena_width, arena_height])
        shape = tuple(np.ceil(arena / cell_resolution - 1e-8).astype(int))      # nx, ny = number of cells per dimensions
        ny = shape[1]
        self.arena = jnp.asarray(arena)
        self.grid_shape = shape
        self.num_cells = shape[0] * shape[1]
        self.num_goals = self.N_NEAREST_UNEXPLORED if nearest_unexplored is None else nearest_unexplored
        if not 1 <= self.num_goals <= self.num_cells:
            raise ValueError("Goal count must be between 1 and the number of cells")
        if eval_a10 and self.num_goals != 1:
            raise ValueError("A10 provides only one waypoint")
        self.cell_resolution = cell_resolution
        self.sensing_radius = sensing_radius
        self.moving = moving
        indices = np.stack(np.indices(shape), axis=-1).reshape(-1, 2)   # indices = set of (x, y) cell positions
        low = indices * cell_resolution
        high = np.minimum(low + cell_resolution, arena)
        # Choose start cells with room to separate the robots along the longer axis.
        span = high - low
        diameter = 2 * self.ROBOT_RADIUS
        start_cells = np.flatnonzero((span.max(axis=1) >= self.num_agents * diameter)
                                     & (span.min(axis=1) >= diameter))
        if not start_cells.size:
            raise ValueError("No cell can fit all robot starts without overlap")
        self.start_cells = jnp.asarray(start_cells)
        self.cell_low, self.cell_high = jnp.asarray(low), jnp.asarray(high)     # cell_low, cell_high = (x_bottom, y_left); (x_top, y_right) in meters of all cells
        self.centers = ((self.cell_low + self.cell_high) / 2).reshape(*shape, 2)    # centers = (x_center, y_center) in meters of all cells
        self.cell_indices = jnp.asarray(indices)
        # Store four neighbor indices per cell. At the boundary a missing neighbor is self.
        around = indices[:, None] + np.array([[-1, 0], [0, -1], [0, 1], [1, 0]])
        around = np.clip(around, 0, np.array(shape) - 1)
        adjacent = around[..., 0] * ny + around[..., 1]
        self.adjacent = jnp.asarray(adjacent)
        # Cache small scan masks, but avoid a cells-by-cells matrix on fine grids.
        self.scan_neighbors = None
        if self.num_cells <= 400:
            centers = np.asarray(self.centers).reshape(-1, 2)
            self.scan_neighbors = jnp.asarray(np.linalg.norm(centers[:, None] - centers, axis=-1) <= sensing_radius)

        # Precompute possible placements for each shape size. Each reset samples placements afresh.
        obstacle_count = round(len(indices) * obstacle_density)
        if not 0 < obstacle_density < 1 or min_obstacle_shapes < 1 or obstacle_count < min_obstacle_shapes:
            raise ValueError("Obstacle density must provide at least one cell per requested shape")
        self.shape_sizes = [len(group) for group in np.array_split(np.arange(obstacle_count), min_obstacle_shapes)]
        self.shape_groups = jnp.repeat(jnp.arange(min_obstacle_shapes), jnp.array(self.shape_sizes))
        self.placements = []
        fallback_cells = []
        # Find one valid packing to bound retries for crowded configurations.
        reserved = np.zeros(len(indices), bool)
        reserved[start_cells[0]] = True
        for size in self.shape_sizes:
            # Build patterns of rectangles x*y = size, or L-shapes with only two edges and 1 shared corner (x+y-1=size)
            patterns = []
            for x in range(1, size + 1):        # rectangle
                if size % x == 0 and x <= shape[0] and size // x <= ny:
                    patterns.append(np.array(list(np.ndindex(x, size // x))))
            for x in range(2, size):            # L-shape
                y = size - x + 1
                if x > shape[0] or y > ny:
                    continue
                corner = np.array([(i, 0) for i in range(x)] + [(0, j) for j in range(1, y)])
                patterns.extend(corner * flip - (corner * flip).min(0)
                                for flip in [(1, 1), (-1, 1), (1, -1), (-1, -1)])
            # Store each pattern once and enumerate only its valid origins.
            offsets, origins, ids = [], [], []
            for pattern in patterns:
                fits = np.array(shape) - pattern.max(0)
                if np.any(fits <= 0):
                    continue
                origin = np.flatnonzero((indices < fits).all(axis=1))
                origins.append(origin)
                ids.append(np.full(len(origin), len(offsets)))
                offsets.append(pattern[:, 0] * ny + pattern[:, 1])
            if not offsets:
                raise ValueError("An obstacle shape cannot fit in the arena")
            offsets = np.asarray(offsets)
            origins, ids = np.concatenate(origins), np.concatenate(ids)
            for origin, pattern_id in zip(origins, ids):
                cells = origin + offsets[pattern_id]
                if not reserved[cells].any():
                    reserved[cells] = True
                    reserved[adjacent[cells]] = True
                    fallback_cells.extend(cells)
                    break
            else:
                raise ValueError("Cannot fit the requested separated obstacle shapes with room for robots")
            self.placements.append((jnp.asarray(offsets), jnp.asarray(origins), jnp.asarray(ids)))
        self.fallback_cells = jnp.asarray(fallback_cells)

        # Initialise agents, and other entities as all obstacle cells
        self.num_landmarks = obstacle_count
        self.num_entities = self.num_agents + obstacle_count
        self.landmark_indices = jnp.arange(self.num_agents, self.num_entities)
        self.entity_indices = jnp.arange(self.num_entities)
        self.landmark_entity_type = jnp.ones(obstacle_count)
        self.entity_mass = jnp.ones(self.num_entities)
        self.entity_radius = jnp.where(self.entity_indices < self.num_agents, self.ROBOT_RADIUS, 0.0)
        self.entity_max_speed = jnp.concatenate([self.entity_max_speed[:self.num_agents], jnp.zeros(obstacle_count)])
        self.is_moveable = self.can_entity_collide = self.entity_indices < self.num_agents
        self.observation_spaces = {label: Box(-jnp.inf, jnp.inf, (4 + 2 * self.num_goals,))
                                   for label in self.agent_labels}

        # Debug
        print("self.one_time_death_reward, self.grid_shape, self.num_cells",
                self.one_time_death_reward, self.grid_shape, self.num_cells)

    def cells(self, positions):
        return jnp.clip((positions / self.cell_resolution).astype(int), 0, jnp.array(self.grid_shape) - 1)

    def flat_cells(self, positions):
        cells = self.cells(positions)
        return cells[..., 0] * self.grid_shape[1] + cells[..., 1]

    def obstacle_boxes(self, state):
        return jnp.stack([self.cell_low[state.obstacle_cells], self.cell_high[state.obstacle_cells]], axis=1)

    def move_obstacles(self, state):
        # Translate the final shape by one cell periodically, only into unoccupied space.
        if not self.moving:
            return state.obstacle_cells
        size = self.shape_sizes[-1]
        cells = self.cell_indices[state.obstacle_cells[-size:]]
        direction = jnp.where(((state.step + 1) // 50) % 4 < 2, 1, -1)
        moved = cells + jnp.array([direction, 0])
        valid = ((moved >= 0) & (moved < jnp.array(self.grid_shape))).all()
        moved = jnp.clip(moved, 0, jnp.array(self.grid_shape) - 1)
        flat = moved[:, 0] * self.grid_shape[1] + moved[:, 1]
        static = state.obstacle_cells[:-size]
        robots = state.entity_positions[:self.num_agents, None]
        distance = jnp.maximum(self.cell_low[flat] - robots, robots - self.cell_high[flat])
        clear = (distance.max(-1) > self.ROBOT_RADIUS).all()
        valid &= clear & ~(flat[:, None] == static).any() & ((state.step + 1) % 50 == 0)
        return state.obstacle_cells.at[-size:].set(jnp.where(valid, flat, state.obstacle_cells[-size:]))
    # CHECKPOINT: Read update_maps next
    def update_maps(self, state, previous_positions):
        # Visit each cell on the actual path and scan around every such cell center.
        positions = state.entity_positions[:self.num_agents]
        occupied = jnp.zeros(self.cell_low.shape[0], bool).at[state.obstacle_cells].set(True)
        visited = jnp.isfinite(segment_boxes(previous_positions, positions, self.cell_low, self.cell_high,
                                            include_touches=False))
        visited = visited.at[self.agent_indices, self.flat_cells(previous_positions)].set(True)
        visited = visited.at[self.agent_indices, self.flat_cells(positions)].set(True)
        visited &= ~occupied
        if self.scan_neighbors is not None:
            scanned = (visited.astype(jnp.int32) @ self.scan_neighbors.astype(jnp.int32)) > 0
        else:
            # Scan from each traversed cell, including both endpoints.
            centers = self.centers.reshape(-1, 2)

            def scan(carry):
                pending, scanned = carry
                index = pending.argmax(axis=1)
                distance = jnp.linalg.norm(centers[None] - centers[index, None], axis=-1)
                scanned |= pending.any(axis=1, keepdims=True) & (distance <= self.sensing_radius)
                return pending.at[self.agent_indices, index].set(False), scanned

            _, scanned = jax.lax.while_loop(lambda carry: carry[0].any(), scan,
                                             (visited, jnp.zeros_like(visited)))
        maps = jnp.where(scanned & (state.maps != self.VISITED), self.SCANNED, state.maps)
        maps = jnp.where(scanned & occupied, self.OBSTACLE, maps)
        maps = jnp.where(visited, self.VISITED, maps)
        maps = self.exchange_maps(positions, state.agent_visibility_radius, maps)
        maps = jnp.where(scanned & occupied, self.OBSTACLE, maps)
        return state._replace(maps=maps, covered=state.covered | (visited.any(0) & state.reachable))

    def exchange_maps(self, positions, radii, maps):
        # Apply Eq. 37 to each direct peer's pre-exchange map.
        if self.global_map_sharing:
            in_range = jnp.ones((self.num_agents, self.num_agents), dtype=bool)
        else:
            in_range = jnp.linalg.norm(positions[:, None] - positions, axis=-1) < radii[:, None]

        def merge(peer, local):
            incoming = maps[peer]
            adopt = (((incoming != self.UNSCANNED) & (local == self.UNSCANNED))
                     | ((incoming > 0) & ((local == self.OBSTACLE) | (local == self.SCANNED))))
            return jnp.where(adopt & in_range[:, peer, None], incoming, local)

        return jax.lax.fori_loop(0, self.num_agents, merge, maps)

    def frontier_waypoint(self, state, candidates, distance):
        # A10: expand through visited cells until the first unvisited layer.
        start = self.flat_cells(state.entity_positions[:self.num_agents])
        cells = jnp.arange(self.num_cells)
        seen = cells == start[:, None]
        first = jnp.broadcast_to(cells, seen.shape)

        def expand(carry):
            seen, layer, first = carry
            active = ~(seen & candidates).any(axis=1, keepdims=True)
            links = (layer & (state.maps == self.VISITED))[:, self.adjacent]
            new = links.any(axis=-1) & ~seen & active
            # Neighbors are ordered by flat index, matching the original BFS tie break.
            parent = jnp.take_along_axis(self.adjacent[None], links.argmax(-1)[..., None], axis=-1)[..., 0]
            hop = jnp.take_along_axis(first, parent, axis=1)
            first = jnp.where(new & (parent != start[:, None]), hop, first)
            return seen | new, new, first

        seen, _, first = jax.lax.while_loop(lambda carry: carry[1].any(), expand, (seen, seen, first))
        # Break ties by Euclidean distance and steer toward the first cell on the path.
        targets = seen & candidates
        goal = jnp.argmin(jnp.where(targets, distance, jnp.inf), axis=1, keepdims=True)
        return jnp.take_along_axis(first, goal, axis=1), targets.any(axis=1, keepdims=True)

    def nearest_unexplored(self, state):
        # Use the same target selection for observations and rewards.
        positions = state.entity_positions[:self.num_agents]
        centers = self.centers.reshape(-1, 2)
        candidates = (state.maps == self.UNSCANNED) | (state.maps == self.SCANNED)
        distance = jnp.linalg.norm(positions[:, None] - centers, axis=-1)
        if self.eval_a10:
            return self.frontier_waypoint(state, candidates, distance)
        scores, indices = jax.lax.top_k(jnp.where(candidates, -distance, -jnp.inf), self.num_goals)
        return indices, jnp.isfinite(scores)

    def get_observation(self, state):
        # Use absolute XY and velocity, with the nearest unvisited cell centers.
        positions = state.entity_positions[:self.num_agents]
        indices, valid = self.nearest_unexplored(state)
        goals = jnp.where(valid[..., None], self.centers.reshape(-1, 2)[indices], positions[:, None])
        velocities = state.entity_velocities[:self.num_agents]

        # G1 changes only the observation. Physics and graph features stay in SI units.
        if self.normalize_observation:
            goals = (goals - positions[:, None]) / self.cell_resolution
            positions = positions / self.arena
            velocities = velocities / self.entity_max_speed[:self.num_agents, None]
        obs = jnp.concatenate([positions, velocities, goals.reshape(self.num_agents, -1)], axis=-1)
        return {label: obs[i] for i, label in enumerate(self.agent_labels)}

    def cell_nodes(self, state):
        # Use the same visible cell centers for every geometry, including clipped border cells.
        centers = self.centers.reshape(-1, 2)
        offsets = centers[None] - state.entity_positions[:self.num_agents, None]
        visible = jnp.linalg.norm(offsets, axis=-1) <= self.sensing_radius
        known = visible & (state.maps != self.UNSCANNED)
        types = jnp.where(state.maps == self.OBSTACLE, 1,
                          jnp.where(state.maps == self.SCANNED, 2, 3))
        types = jnp.where(known, types, 0)
        size = self.cell_high - self.cell_low
        if self.g9 == "f":
            # Keep shared coordinates separate when they belong to different cells.
            corners = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]])
            xy = self.cell_low[:, None] + size[:, None] * corners
            return xy.reshape(-1, 2), types.repeat(4, axis=1), known.repeat(4, axis=1), None

        if self.g9 == "g":
            # One vertex per grid intersection. Encode its four incident cells in fixed order.
            nx, ny = self.grid_shape
            x = jnp.arange(nx + 1) * self.cell_resolution
            y = jnp.arange(ny + 1) * self.cell_resolution
            xy = jnp.stack(jnp.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
            cells = types.reshape(self.num_agents, nx, ny)
            padded = jnp.pad(cells, ((0, 0), (1, 1), (1, 1)), constant_values=4)
            adjacent = jnp.stack([padded[:, i:i+nx+1, j:j+ny+1] for i in (0, 1) for j in (0, 1)], axis=-1)
            adjacent = adjacent.reshape(self.num_agents, -1, 4)
            mask = ((adjacent > 0) & (adjacent < 4)).any(axis=-1)
            features = jax.nn.one_hot(adjacent, 5).reshape(*mask.shape, 20)
            return jnp.minimum(xy, self.arena), jnp.full(mask.shape, 4), mask, features

        # G9e uses only centers. G9h also supplies the actual half-width and half-height.
        features = None
        if self.g9 == "h":
            features = jnp.broadcast_to(size / (2 * self.cell_resolution), (*known.shape, 2))
        elif self.g9 == "i":
            # Keep the center and add the nearest surface vector and clearance to the collision box.
            robots = state.entity_positions[:self.num_agents, None]
            surface = jnp.clip(robots, self.cell_low, self.cell_high) - robots
            gap = jnp.maximum(jnp.abs(surface) - self.ROBOT_RADIUS, 0)
            clearance = jnp.linalg.norm(gap, axis=-1, keepdims=True)
            features = jnp.concatenate([surface, clearance], axis=-1) / self.cell_resolution
            features = jnp.where((types == 1)[..., None], features, 0)
        return centers, types, known, features

    def get_graph(self, state):
        # Connect in-range robot and obstacle-cell nodes to each receiving robot.
        positions, velocities = state.entity_positions, state.entity_velocities
        entity_type = jnp.concatenate([self.agent_entity_type, self.landmark_entity_type])
        features = None
        cell_start = None
        if self.g9 in ("e", "f", "g", "h", "i"):
            cell_start = self.num_agents
            # Replace physical obstacle landmarks with local map geometry.
            xy, types, known, features = self.cell_nodes(state)
            positions = jnp.concatenate([positions[:self.num_agents], xy])
            velocities = jnp.concatenate([velocities[:self.num_agents], jnp.zeros_like(xy)])
            robots = jnp.broadcast_to(self.agent_entity_type, (self.num_agents, self.num_agents))
            entity_type = jnp.concatenate([robots, types], axis=1)
        elif self.eval_a11 or self.g9 == "d":
            # G9d keeps the physical landmarks and adds only locally scanned cells.
            if self.g9 == "d":
                cell_start = self.num_entities
            centers = self.centers.reshape(-1, 2)
            positions = jnp.concatenate([positions, centers])
            velocities = jnp.concatenate([velocities, jnp.zeros_like(centers)])
            entity_type = jnp.concatenate([entity_type, jnp.full((self.num_cells,), 2)])
        node_count = positions.shape[0]
        relative_xy = positions[None] - positions[:self.num_agents, None]
        relative_velocity = velocities[None] - velocities[:self.num_agents, None]
        distances = jnp.linalg.norm(relative_xy, axis=-1)
        visible = distances <= state.agent_visibility_radius[:, None]
        if self.g9 == "d":
            known = (distances[:, cell_start:] <= self.sensing_radius) & (state.maps == self.SCANNED)
        elif self.eval_a11:
            visible = visible.at[:, self.num_entities:].set(
                visible[:, self.num_entities:] & (state.maps == self.SCANNED))
        # A9: preserve center-based visibility, measure features to the physical surface.
        if self.eval_a9:
            boxes = self.obstacle_boxes(state)
            robots = positions[:self.num_agents, None]
            offsets = jnp.clip(robots, boxes[:, 0], boxes[:, 1]) - robots
            relative_xy = relative_xy.at[:, self.landmark_indices].set(offsets)
            distances = jnp.linalg.norm(relative_xy, axis=-1)
        if not self.add_self_edges_to_nodes:
            visible = visible.at[self.agent_indices, self.agent_indices].set(False)
        # Only physical entities share one edge list. Each robot adds its own map below.
        visible = visible[:, :cell_start]
        receivers, senders = jnp.nonzero(visible, size=visible.size, fill_value=-1)
        edges = jnp.where(receivers >= 0, distances[receivers, senders], 0.0)
        if self.add_self_edges_to_nodes:
            static_nodes = jnp.arange(self.num_agents, node_count)
            receivers = jnp.concatenate([static_nodes, receivers])
            senders = jnp.concatenate([static_nodes, senders])
            edges = jnp.concatenate([jnp.zeros_like(static_nodes), edges])

        # Keep unknown cells out of both message passing and the critic's node sum.
        entity_type = jnp.broadcast_to(entity_type, (self.num_agents, node_count))
        if cell_start is not None:
            cell_ids = jnp.arange(cell_start, node_count)
            entity_type = entity_type.at[:, cell_start:].set(
                jnp.where(known, entity_type[:, cell_start:], -1))

        # G2 scales graph inputs after visibility has been computed in meters.
        if self.normalize_graph:
            relative_xy = relative_xy / self.cell_resolution
            relative_velocity = relative_velocity / self.entity_max_speed[0]
            edges = edges / self.cell_resolution
            distances = distances / self.cell_resolution
        vectors = jnp.stack([relative_xy, relative_velocity], axis=-2)
        if features is not None:
            # Attach cell attributes to both vector channels, leaving robot attributes zero.
            features = jnp.pad(features, ((0, 0), (self.num_agents, 0), (0, 0)))
            attributes = jnp.broadcast_to(features[:, :, None], (*vectors.shape[:-1], features.shape[-1]))
            vectors = jnp.concatenate([vectors, attributes], axis=-1)
        graphs = {}
        for i, label in enumerate(self.agent_labels):
            src, dst, lengths = senders, receivers, edges
            if cell_start is not None:
                src = jnp.concatenate([src, jnp.where(known[i], cell_ids, -1)])
                dst = jnp.concatenate([dst, jnp.where(known[i], i, -1)])
                lengths = jnp.concatenate([lengths, jnp.where(known[i], distances[i, cell_start:], 0)])
            graphs[label] = GraphsTupleWithAgentIndex(
                equivariant_nodes=vectors[i, :, None], non_equivariant_nodes=entity_type[i, :, None, None],
                edges=lengths[:, None], receivers=dst, senders=src, globals=None,
                n_node=jnp.array([node_count]), n_edge=jnp.array([len(lengths)]),
                agent_indices=jnp.asarray(i),
            )
        return graphs

    @partial(jax.jit, static_argnums=0)
    def reset(self, key, initial_agent_communication_message, initial_entity_position):
        return self.reset_layout(key)

    def reset_layout(self, key):
        # Sample one shared start cell, then place shapes outside it.
        def sample(result):
            key, starts, obstacles, packed = result
            key, start_key, shape_key = jax.random.split(key, 3)
            candidate_starts = jax.random.choice(start_key, self.start_cells)
            reserved = jnp.zeros(self.cell_low.shape[0], bool).at[candidate_starts].set(True)
            chosen = []
            valid = jnp.bool_(True)
            for (offsets, origins, ids), draw in zip(self.placements, jax.random.split(shape_key, len(self.placements))):
                available = ~reserved[origins[:, None] + offsets[ids]].any(-1)
                index = jnp.argmax(jnp.where(available, jax.random.uniform(draw, available.shape), -1))
                cells = origins[index] + offsets[ids[index]]
                chosen.append(cells)
                reserved = reserved.at[cells].set(True).at[self.adjacent[cells]].set(True)
                valid &= available.any()
            return (key, jnp.where(packed, starts, candidate_starts),
                    jnp.where(packed, obstacles, jnp.concatenate(chosen)), packed | valid)

        # Stop as soon as a random packing succeeds. The fallback reserves the first start cell.
        fallback_starts = self.start_cells[0]
        def retry(result):
            attempt, carry = result
            return attempt + 1, sample(carry)

        _, (position_key, starts, obstacles, packed) = jax.lax.while_loop(
            lambda result: (result[0] < 64) & ~result[1][-1], retry,
            (0, (key, fallback_starts, self.fallback_cells, jnp.bool_(False))),
        )
        starts = jnp.where(packed, starts, fallback_starts)
        obstacles = jnp.where(packed, obstacles, self.fallback_cells)

        # The moving shape does not remove cells from the reachable coverage target.
        static = obstacles[:-self.shape_sizes[-1]] if self.moving else obstacles
        free = jnp.ones(self.cell_low.shape[0], bool).at[static].set(False)
        reachable = jnp.zeros_like(free).at[starts].set(True)
        def expand(reached):
            return reached | (free & reached[self.adjacent].any(-1))

        reachable = jax.lax.while_loop(lambda reached: (expand(reached) != reached).any(), expand, reachable)
        centers = self.centers.reshape(-1, 2)

        # Randomize positions within the shared cell while keeping a full diameter between robots.
        radius = self.ROBOT_RADIUS
        low = self.cell_low[starts] + radius
        span = self.cell_high[starts] - self.cell_low[starts] - 2 * radius
        axis = jnp.argmax(span)
        spacing = 2 * radius * self.agent_indices
        offsets = jax.random.uniform(position_key, (self.num_agents, 2))
        longitudinal = spacing + jnp.sort(offsets[:, axis]) * jnp.maximum(span[axis] - spacing[-1], 0)
        robot_positions = low + (offsets * span).at[:, axis].set(longitudinal)
        positions = jnp.concatenate([robot_positions, centers[obstacles]])
        state = CoverageState(
            positions, jnp.zeros_like(positions), jnp.array([]),
            jnp.broadcast_to(self.agent_visibility_radius, (self.num_agents,)),
            jnp.int32(0), obstacles, reachable,
            jnp.zeros((self.num_agents, len(free)), jnp.int32), jnp.zeros_like(free), jnp.float32(0),
            jnp.int32(-1), jnp.int32(0), jnp.int32(0),
        )
        state = self.update_maps(state, positions[:self.num_agents])
        return self.get_observation(state), self.get_graph(state), state

    def _add_environment_force(self, all_forces, state):
        if self.num_landmarks <= self.num_agents * 2:
            return super()._add_environment_force(all_forces, state)

        # Fine grids have many static obstacle cells. Only robot pairs exert forces.
        def force_on_robot(i):
            forces = jax.vmap(lambda j: self._get_collision_force(i, j, state)[0])(self.agent_indices)
            return forces.at[i].set(0).sum(axis=0)

        return all_forces.at[:self.num_agents].add(jax.vmap(force_on_robot)(self.agent_indices))

    def _get_collision_force(self, entity_a, entity_b, state):
        # Only robots use contact forces. Obstacles are handled by segment intersections.
        robots = (entity_a < self.num_agents) & (entity_b < self.num_agents)
        delta = state.entity_positions[entity_a] - state.entity_positions[entity_b]
        distance = jnp.linalg.norm(delta)
        overlap = self.entity_radius[entity_a] + self.entity_radius[entity_b] - distance
        penetration = self.contact_margin * jnp.logaddexp(0, overlap / self.contact_margin)

        # Coincident robots have no defined contact direction.
        direction = delta / jnp.where(distance > 0, distance, 1.0)
        force = jnp.where(robots, self.contact_force * direction * penetration, 0.0)
        return jnp.stack([force, -force])

    def _step(self, key, state, actions):
        # RL converts its discrete action into a velocity with the inherited integrator.
        # Agents remain active after reaching their goals.
        controls = self._discrete_action_by_label_to_control_input(actions)
        _, velocities = self._double_integrator_dynamics(
            key, state, controls, jnp.zeros(self.num_agents, bool))
        return self._advance(state, velocities[:self.num_agents])

    def step_policy(self, key, state, action, *, velocity_control=False):
        # FS commands velocity directly. RL still provides one action ID per robot.
        if velocity_control:
            speed = jnp.linalg.norm(action, axis=-1, keepdims=True)
            speed_cap = self.entity_max_speed[:self.num_agents, None]
            return self._advance(state, action / jnp.maximum(1, speed / speed_cap))
        return self._step(key, state, {
            label: action[i:i + 1] for i, label in enumerate(self.agent_labels)
        })

    def _advance(self, state, velocity):
        # Move obstacles before applying either policy's velocity.
        obstacle_cells = self.move_obstacles(state)
        landmarks = self.centers.reshape(-1, 2)[obstacle_cells]
        old = state.entity_positions[:self.num_agents]
        requested = velocity * self.dt
        displacement = jnp.clip(requested, self.ROBOT_RADIUS - old,
                                self.arena - self.ROBOT_RADIUS - old)
        proposed = old + displacement

        # Count every obstacle shape intersected by the proposal, and stop before the first hit.
        radius = self.ROBOT_RADIUS
        hits = segment_boxes(old, proposed, self.cell_low[obstacle_cells] - radius,
                             self.cell_high[obstacle_cells] + radius, allow_departure=self.allow_departure)
        shape_hits = (jnp.isfinite(hits)[..., None] &
                      (self.shape_groups[:, None] == jnp.arange(len(self.shape_sizes)))).any(1)
        obstacle_hits = shape_hits.sum(-1)
        fraction = jnp.clip(hits.min(-1) - 1e-4, 0, 1)
        # Count a clipped move once per robot if it reached the boundary.
        boundary_hits = (requested != displacement).any(axis=1) & (fraction == 1)
        traveled = displacement * fraction[:, None]
        positions = old + traveled
        # Measure the clipped displacement before adding it to absolute XY.
        distances = jnp.linalg.norm(jnp.where(positions != old, traveled, 0), axis=-1)
        speed = jnp.linalg.norm(velocity, axis=-1)
        elapsed = jnp.max(distances / jnp.where(speed > 0, speed, 1))
        actual_velocity = jnp.where((fraction < 1)[:, None], 0, velocity)
        if self.stop_at_boundary:
            # B1: cancel only the outward component, keeping motion along the wall.
            outward = ((positions <= radius) & (actual_velocity < 0)) | (
                (positions >= self.arena - radius) & (actual_velocity > 0))
            actual_velocity = jnp.where(outward | (requested != displacement), 0, actual_velocity)

        # Update coverage from executed paths.
        state_next = state._replace(
            entity_positions=jnp.concatenate([positions, landmarks]),
            entity_velocities=jnp.concatenate([actual_velocity, jnp.zeros_like(landmarks)]),
            obstacle_cells=obstacle_cells, step=state.step + 1,
            elapsed_seconds=state.elapsed_seconds + elapsed,
        )
        state_next = self.update_maps(state_next, old)
        # Penalize unfinished coverage and award the shared completion reward once complete.
        remaining = (state_next.reachable & ~state_next.covered).sum()
        coverage_reward = jnp.where(remaining == 0, self.one_time_death_reward.sum(),
                                    -self.REMAINING_CELL_PENALTY * remaining / self.num_cells)
        rewards = coverage_reward + self.collision_reward_coefficient * obstacle_hits
        # Include the completion move, ignoring any later motion in the fixed training horizon.
        if self.wall_penalty:
            rewards -= self.wall_penalty * (boundary_hits & (state.completion_step < 0))

        if self.debug:
            # Keep goal diagnostics separate from the reward.
            goals, valid = self.nearest_unexplored(state)
            reached = (valid & (goals == self.flat_cells(positions)[:, None])).any(axis=-1)
            goal_centers = self.centers.reshape(-1, 2)[goals]
            distances = jnp.linalg.norm(positions[:, None] - goal_centers, axis=-1)
            has_goal = valid.any(axis=-1)
            distance = jnp.where(has_goal, jnp.where(valid, distances, jnp.inf).min(axis=-1), 0)

            def print_goal_debug(step, reached, distance, coverage_reward, remaining, obstacle_hits, total_reward):
                distances = " ".join(f"{value:.3f}" for value in distance)
                total_rewards = " ".join(f"{value:.3f}" for value in total_reward)
                print(f"step={step} reached={reached} distance=[{distances}] coverage_reward={coverage_reward:.3f} "
                      f"remaining={remaining} obstacle_hits={obstacle_hits} | total_rewards=[{total_rewards}]")

            jax.debug.callback(print_goal_debug, state_next.step, reached, distance, coverage_reward,
                               remaining, obstacle_hits, rewards)

        # Preserve first completion and team obstacle hits across PPO rollouts.
        first = (remaining == 0) & (state.completion_step < 0)
        state_next = state_next._replace(
            completion_step=jnp.where(first, state_next.step, state.completion_step),
            episode_collisions=state.episode_collisions + obstacle_hits.sum(dtype=jnp.int32),
            episode_boundary_hits=state.episode_boundary_hits + boundary_hits.sum(dtype=jnp.int32),
        )

        # PPO expects one entry per robot, including for shared team metrics.
        distances = jnp.linalg.norm(positions[:, None] - positions, axis=-1)
        nearest = jnp.where(jnp.eye(self.num_agents, dtype=bool), jnp.inf, distances).min(axis=1)
        info = dict(
            collisions=obstacle_hits,
            boundary_hits=boundary_hits,
            episode_boundary_hits=jnp.full_like(obstacle_hits, state_next.episode_boundary_hits),
            reachable_cells=jnp.full_like(obstacle_hits, state.reachable.sum()),
            new_cells=jnp.full_like(obstacle_hits, (state_next.covered & ~state.covered).sum()),
            min_robot_distance=nearest,
            remaining_cells=jnp.full_like(obstacle_hits, remaining),
            coverage_fraction=jnp.full((self.num_agents,), 1 - remaining / state.reachable.sum()),
            completion_step=jnp.full_like(obstacle_hits, state_next.completion_step),
            episode_collisions=jnp.full_like(obstacle_hits, state_next.episode_collisions),
        )

        # Keep robots active after full coverage until the episode times out.
        done = state_next.step >= self.max_steps
        return (self.get_observation(state_next), self.get_graph(state_next), state_next,
                {label: rewards[i] for i, label in enumerate(self.agent_labels)},
                dict.fromkeys([*self.agent_labels, "__all__"], done), info)


def evaluate_coverage(env, make_policy, *, velocity_control=False, layouts=None):
    """Evaluate on reproducible random layouts drawn independently of training."""
    @jax.jit
    def step(key, state, action):
        _, _, state, _, done, info = env.step_policy(
            key, state, action, velocity_control=velocity_control)
        complete = jnp.all(state.covered | ~state.reachable)
        return state, done["__all__"] | complete, info["new_cells"][0]

    # Share evaluation keys between policies so the comparison uses the same worlds.
    scenario = "dynamic" if env.moving else "static"
    reset = jax.jit(env.reset_layout)
    rows = []
    if layouts is None:
        layouts = range(1 if env.moving else 4)
    for layout in layouts:
        _, _, state = reset(jax.random.fold_in(jax.random.PRNGKey(901), layout))
        keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(902), layout), env.max_steps)
        reachable = int(state.reachable.sum())
        actions = make_policy() if velocity_control else make_policy(layout)
        stalled = longest = 0

        # Measure stalls and contacts only up to first completion or timeout.
        if int(state.covered.sum()) == reachable:
            keys = keys[:0]
        for key in keys:
            state, done, new_cells = step(key, state, actions(state))
            stalled = 0 if new_cells else stalled + 1
            longest = max(longest, stalled)
            if done:
                break
        covered = int(state.covered.sum())
        elapsed = round(float(state.elapsed_seconds), 6)
        complete = covered == reachable
        rows.append(dict(scenario=scenario, layout=layout, completed=complete,
                         seconds_to_full=elapsed if complete else None, elapsed_seconds=elapsed,
                         collisions=int(state.episode_collisions), covered=covered, reachable=reachable,
                         coverage_fraction=covered / reachable,
                         steps_to_completion=int(state.step) if complete else None,
                         boundary_hits=int(state.episode_boundary_hits),
                         max_steps_without_progress=longest))
    return rows
