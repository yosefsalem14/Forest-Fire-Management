import math
import random
import dataclasses
from collections import deque
from dataclasses import dataclass

import config


FOREST = "FOREST"
WATER = "WATER"
BRIDGE = "BRIDGE"
BURNING = "BURNING"
BURNT = "BURNT"
EXTINGUISHED = "EXTINGUISHED"


@dataclass
class FireTile:
    health: float = config.INITIAL_FOREST_HEALTH
    burning_age: int = 0
    hit: bool = False


class ForestFireEnv:
    """Small grid environment for the forest-fire final project."""

    def __init__(self, seed=None, fixed_layout=True, fixed_fire=False, size=None):
        self.size = config.GRID_SIZE if size is None else size
        if not isinstance(self.size, int) or self.size < 6:
            raise ValueError("Grid size must be an integer of at least 6")
        self.fixed_layout = fixed_layout
        self.fixed_fire = fixed_fire
        self.map_seed = config.DEFAULT_MAP_SEED if seed is None else seed
        self.rng = random.Random(seed)
        self.fire_rng = random.Random(seed)
        self.episode = 0
        self.actions_taken = 0
        self.starting_forest_health = 0
        self.fire_tiles = set()
        self.water_sources = {}
        self._terrain = {}
        self.agent_pos = config.FIXED_AGENT_POSITION
        self.bucket_units = 0
        self._fire_tick_remainder = 0
        self.done = True
        self._viewed_tiles = set()
        self._remembered_terrain = {}
        self._remembered_source_units = {}

    def reset(self, seed=None, fire_seed=None, agent_start=None):
        if seed is not None:
            self.map_seed = seed
            if fire_seed is None:
                fire_seed = seed
            self.rng.seed(seed)
        if fire_seed is not None:
            self.fire_rng.seed(fire_seed)
            self.rng.seed(fire_seed)
        self.episode += 1
        self.actions_taken = 0
        self.bucket_units = 0
        self._fire_tick_remainder = 0
        self.done = False
        self._build_layout(self.map_seed)
        self._reset_local_memory()
        self.agent_pos = (
            config.FIXED_AGENT_POSITION if agent_start is None else agent_start
        )
        if (
            not self._in_bounds(self.agent_pos)
            or self._terrain_at(self.agent_pos) != FOREST
        ):
            raise ValueError("Agent start must be a forest tile")

        forest_cells = [
            pos
            for pos, terrain in self._terrain.items()
            if terrain == FOREST or terrain == BURNT
        ]
        if self.fixed_fire:
            fire_pos = config.FIXED_FIRE_POSITION
            if fire_pos == self.agent_pos:
                raise ValueError("Fixed fire position cannot equal agent start")
        else:
            candidates = [
                pos
                for pos in forest_cells
                if pos != self.agent_pos
            ]
            fire_pos = self.fire_rng.choice(candidates)

        self.fire_tiles = {fire_pos}
        self._terrain[fire_pos] = BURNING
        self._fire_data = {fire_pos: FireTile()}
        self.starting_forest_health = sum(
            config.INITIAL_FOREST_HEALTH
            for terrain in self._terrain.values()
            if terrain in (FOREST, BURNING, BURNT, EXTINGUISHED)
        )
        self._validate_map()
        return self.get_state()

    def snapshot(self):
        return {
            "terrain": dict(self._terrain),
            "water": dict(self.water_sources),
            "fire_tiles": set(self.fire_tiles),
            "fire_data": {
                pos: dataclasses.replace(fire)
                for pos, fire in self._fire_data.items()
            },
            "agent": self.agent_pos,
            "bucket": self.bucket_units,
            "actions": self.actions_taken,
            "done": self.done,
            "remainder": self._fire_tick_remainder,
            "start_health": self.starting_forest_health,
            "map_seed": self.map_seed,
            "episode": self.episode,
            "rng": self.rng.getstate(),
            "fire_rng": self.fire_rng.getstate(),
            "viewed_tiles": set(self._viewed_tiles),
            "remembered_terrain": dict(self._remembered_terrain),
            "remembered_sources": dict(self._remembered_source_units),
        }

    def restore(self, snapshot):
        self._terrain = dict(snapshot["terrain"])
        self.water_sources = dict(snapshot["water"])
        self.fire_tiles = set(snapshot["fire_tiles"])
        self._fire_data = {
            pos: dataclasses.replace(fire)
            for pos, fire in snapshot["fire_data"].items()
        }
        self.agent_pos = snapshot["agent"]
        self.bucket_units = snapshot["bucket"]
        self.actions_taken = snapshot["actions"]
        self.done = snapshot["done"]
        self._fire_tick_remainder = snapshot["remainder"]
        self.starting_forest_health = snapshot["start_health"]
        self.map_seed = snapshot["map_seed"]
        self.episode = snapshot["episode"]
        self.rng.setstate(snapshot["rng"])
        self.fire_rng.setstate(snapshot["fire_rng"])
        self._viewed_tiles = set(snapshot.get("viewed_tiles", set()))
        self._remembered_terrain = dict(
            snapshot.get("remembered_terrain", {})
        )
        self._remembered_source_units = dict(
            snapshot.get("remembered_sources", {})
        )

    def _build_layout(self, map_seed):
        if (
            self.fixed_layout
            and self.size == config.GRID_SIZE
            and map_seed == config.DEFAULT_MAP_SEED
        ):
            self._set_terrain_layout(
                ((2, 1), (2, 3), (2, 4), (0, 4), (5, 1)),
                (2, 2),
            )
            return

        map_rng = random.Random(map_seed)
        source_count = map_rng.randint(*self._water_source_count_range())
        use_bridge = map_rng.choice((True, False))
        for _ in range(100):
            bridge_pos = None
            if use_bridge:
                crossing_options = []
                for crossing in self._crossing_segments():
                    line_direction = (
                        crossing[1][0] - crossing[0][0],
                        crossing[1][1] - crossing[0][1],
                    )
                    for bridge_index in (1, 2):
                        bridge_pos = crossing[bridge_index]
                        approaches = self._bridge_approach_tiles(
                            bridge_pos, line_direction
                        )
                        if all(self._in_bounds(pos) for pos in approaches):
                            crossing_options.append(
                                (crossing, bridge_index, approaches)
                            )
                crossing, bridge_index, approaches = map_rng.choice(
                    crossing_options
                )
                bridge_pos = crossing[bridge_index]
                water_tiles = [
                    pos for pos in crossing if pos != bridge_pos
                ]
                candidates = [
                    pos for pos in self._source_candidates()
                    if pos not in crossing and pos not in approaches
                ]
                water_tiles.extend(
                    map_rng.sample(candidates, source_count - 3)
                )
            else:
                candidates = self._source_candidates()
                water_tiles = map_rng.sample(candidates, source_count)
                if self._has_three_connected_water_tiles(water_tiles):
                    continue

            self._set_terrain_layout(water_tiles, bridge_pos)
            if self._layout_is_valid() and all(
                self._bridge_approaches_are_clear(pos)
                for pos, terrain in self._terrain.items()
                if terrain == BRIDGE
            ):
                return

        raise ValueError("Could not generate a connected forest map")

    def _water_source_count_range(self):
        configured_range = config.RANDOM_WATER_SOURCE_COUNT_RANGES.get(
            self.size
        )
        if configured_range is not None:
            return configured_range
        area_scale = (self.size / config.GRID_SIZE) ** 2
        minimum = max(3, int(math.floor(3 * area_scale + 0.5)))
        maximum = max(
            minimum,
            int(math.floor(6 * area_scale + 0.5)),
        )
        return minimum, maximum

    def _set_terrain_layout(self, water_tiles, bridge_pos):
        self._terrain = {
            (row, col): FOREST
            for row in range(self.size)
            for col in range(self.size)
        }
        self.water_sources = {}
        for pos in water_tiles:
            self._terrain[pos] = WATER
            self.water_sources[pos] = config.WATER_SOURCE_INITIAL_UNITS
        if bridge_pos is not None:
            self._terrain[bridge_pos] = BRIDGE
        self._fire_data = {}

    def _source_candidates(self):
        return [
            (row, col)
            for row in range(self.size)
            for col in range(self.size)
            if (row, col) not in (
                config.FIXED_AGENT_POSITION,
                config.FIXED_FIRE_POSITION,
            )
        ]

    def _crossing_segments(self):
        segments = []
        directions = ((0, 1), (1, 0), (1, 1), (1, -1))
        for row in range(self.size):
            for col in range(self.size):
                for row_step, col_step in directions:
                    segment = tuple(
                        (row + index * row_step, col + index * col_step)
                        for index in range(4)
                    )
                    if not all(self._in_bounds(pos) for pos in segment):
                        continue
                    if any(
                        pos in (
                            config.FIXED_AGENT_POSITION,
                            config.FIXED_FIRE_POSITION,
                        )
                        for pos in segment
                    ):
                        continue
                    segments.append(segment)
        return segments

    def _has_three_connected_water_tiles(self, positions):
        water_tiles = set(positions)
        for row, col in water_tiles:
            for row_step, col_step in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if all(
                    (row + index * row_step, col + index * col_step)
                    in water_tiles
                    for index in range(3)
                ):
                    return True
        return False

    def _forest_is_connected(self):
        forest = {
            pos for pos, terrain in self._terrain.items() if terrain == FOREST
        }
        if not forest:
            return False
        reachable = {next(iter(forest))}
        queue = deque(reachable)
        while queue:
            pos = queue.popleft()
            for neighbor in self._neighbors(pos):
                if neighbor in reachable or self._terrain_at(neighbor) != FOREST:
                    continue
                reachable.add(neighbor)
                queue.append(neighbor)
        return reachable == forest

    def _layout_is_valid(self):
        if not self._forest_is_connected():
            return False
        reachable = self._reachable_cells_from(config.FIXED_AGENT_POSITION)
        forest_cells = {
            pos for pos, terrain in self._terrain.items() if terrain == FOREST
        }
        return all(pos in reachable for pos in forest_cells) and all(
            any(neighbor in reachable for neighbor in self._neighbors(pos))
            for pos in self.water_sources
        )

    def _bridge_has_three_water_sources(self, bridge_pos):
        return self._bridge_water_line_direction(bridge_pos) is not None

    def _bridge_water_line_direction(self, bridge_pos):
        directions = ((0, 1), (1, 0), (1, 1), (1, -1))
        for row_step, col_step in directions:
            water_count = 0
            for sign in (-1, 1):
                row = bridge_pos[0] + sign * row_step
                col = bridge_pos[1] + sign * col_step
                while self._in_bounds((row, col)):
                    terrain = self._terrain_at((row, col))
                    if terrain == WATER:
                        water_count += 1
                    elif terrain != BRIDGE:
                        break
                    row += sign * row_step
                    col += sign * col_step
            if water_count >= 3:
                return row_step, col_step
        return None

    def _bridge_approach_tiles(self, bridge_pos, line_direction):
        if line_direction[0] == 0:
            offsets = ((-1, 0), (1, 0))
        elif line_direction[1] == 0:
            offsets = ((0, -1), (0, 1))
        else:
            offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
        return tuple(
            (bridge_pos[0] + row_offset, bridge_pos[1] + col_offset)
            for row_offset, col_offset in offsets
        )

    def _bridge_approaches_are_clear(self, bridge_pos):
        line_direction = self._bridge_water_line_direction(bridge_pos)
        if line_direction is None:
            return False
        approaches = self._bridge_approach_tiles(bridge_pos, line_direction)
        return all(
            self._in_bounds(pos) and self._terrain_at(pos) != WATER
            for pos in approaches
        )

    def _validate_map(self):
        reachable = {self.agent_pos}
        queue = deque([self.agent_pos])
        while queue:
            pos = queue.popleft()
            for neighbor in self._neighbors(pos):
                if neighbor in reachable or not self._in_bounds(neighbor):
                    continue
                if self._terrain_at(neighbor) == WATER:
                    continue
                reachable.add(neighbor)
                queue.append(neighbor)
        forest_cells = [
            pos
            for pos, terrain in self._terrain.items()
            if terrain in (FOREST, BURNT, EXTINGUISHED)
        ]
        if not forest_cells:
            raise ValueError("Map has no forest cells")
        if not all(pos in reachable for pos in forest_cells):
            raise ValueError("Unreachable forest cell for firefighter")
        for pos in self.water_sources:
            adjacent = any(
                neighbor in reachable
                for neighbor in self._neighbors(pos)
            )
            if not adjacent:
                raise ValueError("Water source is unreachable")

        water_cells = {
            pos for pos, terrain in self._terrain.items() if terrain == WATER
        }
        if water_cells != set(self.water_sources):
            raise ValueError("Every water tile must be a refill source")
        for pos, terrain in self._terrain.items():
            if terrain == BRIDGE:
                if not self._bridge_has_three_water_sources(pos):
                    raise ValueError(
                        "Bridge requires three connected water sources in a straight line"
                    )
                if not self._bridge_approaches_are_clear(pos):
                    raise ValueError("Bridge approaches cannot be water")

        fire_roots = [
            pos for pos, terrain in self._terrain.items() if terrain == BURNING
        ]
        fire_reachable = set(fire_roots)
        queue = deque(fire_roots)
        while queue:
            pos = queue.popleft()
            for neighbor in self._neighbors(pos):
                if neighbor in fire_reachable or not self._in_bounds(neighbor):
                    continue
                if self._terrain_at(neighbor) not in (FOREST, BURNING):
                    continue
                fire_reachable.add(neighbor)
                queue.append(neighbor)
        spreadable_cells = [
            pos
            for pos, terrain in self._terrain.items()
            if terrain in (FOREST, BURNING)
        ]
        if not all(pos in fire_reachable for pos in spreadable_cells):
            raise ValueError("Fire cannot reach every forest area")

    def _in_bounds(self, pos):
        row, col = pos
        return 0 <= row < self.size and 0 <= col < self.size

    def in_bounds(self, pos):
        return self._in_bounds(pos)

    def _neighbors(self, pos):
        row, col = pos
        return (
            (row - 1, col),
            (row, col + 1),
            (row + 1, col),
            (row, col - 1),
        )

    def _terrain_at(self, pos):
        if not self._in_bounds(pos):
            return None
        return self._terrain.get(pos)

    def terrain_at(self, pos):
        return self._terrain_at(pos)

    def get_valid_agent_starts(self):
        return tuple(
            pos
            for pos, terrain in self._terrain.items()
            if terrain in (FOREST, BURNING)
        )

    def _reachable_cells_from(self, start):
        reachable = {start}
        queue = deque([start])
        while queue:
            pos = queue.popleft()
            for neighbor in self._neighbors(pos):
                if neighbor in reachable or not self._in_bounds(neighbor):
                    continue
                terrain = self._terrain_at(neighbor)
                if terrain in (WATER, BURNING, BURNT):
                    continue
                reachable.add(neighbor)
                queue.append(neighbor)
        return reachable

    def get_valid_actions(self):
        valid = set()

        for name, (row_delta, col_delta) in config.MOVE_DELTAS.items():
            row, col = self.agent_pos
            target = (row + row_delta, col + col_delta)
            if not self._in_bounds(target):
                continue
            if self._terrain_at(target) not in (FOREST, BRIDGE, BURNT, EXTINGUISHED):
                continue
            if target in self.fire_tiles:
                continue
            valid.add(config.ACTION_TO_ID[name])

        row, col = self.agent_pos
        if self.bucket_units < config.BUCKET_CAPACITY_UNITS:
            for source_pos, level in self.water_sources.items():
                source_row, source_col = source_pos
                if abs(source_row - row) + abs(source_col - col) == 1 and level > 0:
                    valid.add(config.ACTION_TO_ID["FILL"])
                    break

        for name, (row_delta, col_delta) in config.DROP_DELTAS.items():
            target = (row + row_delta, col + col_delta)
            if (
                target in self.fire_tiles
                and self.bucket_units > 0
                and self._fire_data[target].health > 0
            ):
                valid.add(config.ACTION_TO_ID[name])

        if not valid:
            valid.add(config.ACTION_TO_ID["WAIT"])
        return sorted(valid)

    def action_mask(self):
        mask = [0] * len(config.ACTIONS)
        for action_id in self.get_valid_actions():
            mask[action_id] = 1
        return tuple(mask)

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode is already done; call reset().")
        action_name = self._validate_action(action)

        carrying_before_move = self.bucket_units > 0
        reward = config.STEP_COST_REWARD
        info = {"action": action_name}

        if action_name in config.MOVE_DELTAS:
            row_delta, col_delta = config.MOVE_DELTAS[action_name]
            row, col = self.agent_pos
            self.agent_pos = (row + row_delta, col + col_delta)
            self._terrain[self.agent_pos] = (
                EXTINGUISHED
                if self._terrain[self.agent_pos] == EXTINGUISHED
                else self._terrain[self.agent_pos]
            )
        elif action_name == "FILL":
            adjacent_sources = []
            row, col = self.agent_pos
            for source_pos, level in self.water_sources.items():
                source_row, source_col = source_pos
                if abs(source_row - row) + abs(source_col - col) == 1:
                    adjacent_sources.append(source_pos)
            if adjacent_sources:
                source_pos = max(
                    adjacent_sources,
                    key=lambda pos: self.water_sources[pos],
                )
                units_needed = config.BUCKET_CAPACITY_UNITS - self.bucket_units
                units_taken = min(units_needed, self.water_sources[source_pos])
                self.bucket_units += units_taken
                self.water_sources[source_pos] -= units_taken
        elif action_name.startswith("DROP_"):
            row, col = self.agent_pos
            row_delta, col_delta = config.DROP_DELTAS[action_name]
            target = (row + row_delta, col + col_delta)
            if target not in self.fire_tiles:
                raise ValueError("DROP target is not a burning tile")
            if self.bucket_units <= 0:
                raise ValueError("Cannot DROP with an empty bucket")

            fire = self._fire_data[target]
            self.bucket_units -= 1

            damage = config.INITIAL_FOREST_HEALTH - fire.health
            if fire.hit or damage < 50:
                self._extinguish(target)
            else:
                fire.hit = True

        elif action_name != "WAIT":
            raise ValueError("Unknown action")

        tick_cost = (
            config.CARRYING_MOVE_TICK_COST
            if action_name in config.MOVE_DELTAS and carrying_before_move
            else 1
        )
        subticks = round(tick_cost * config.FIRE_TICK_SUBDIVISIONS)
        for _ in range(subticks):
            reward += self._advance_fire_subtick()
            self._fire_tick_remainder += 1
            if self._fire_tick_remainder == config.FIRE_TICK_SUBDIVISIONS:
                self._fire_tick_remainder = 0
                self._advance_fire_spread_one_tick()

        if not self.fire_tiles:
            self.done = True

        self.actions_taken += 1
        if not self.done and self.actions_taken > config.MAX_EPISODE_ACTIONS_MULTIPLIER * sum(
            terrain in (FOREST, BURNING, BURNT, EXTINGUISHED)
            for terrain in self._terrain.values()
        ):
            raise RuntimeError("Episode exceeded 10 times the number of forest actions")

        if self.done:
            health_left = self._health_left()
            reward += config.EXTINGUISH_END_BONUS * (
                health_left / self.starting_forest_health
            )
            info["health_saved_fraction"] = health_left / self.starting_forest_health

        info["actions_taken"] = self.actions_taken
        info["bucket_units"] = self.bucket_units
        info["burning_count"] = len(self.fire_tiles)
        return self.get_state(), reward, self.done, info

    def _validate_action(self, action):
        if isinstance(action, str):
            if action not in config.ACTION_TO_ID:
                raise ValueError("Unknown action")
            action_id = config.ACTION_TO_ID[action]
            action_name = action
        else:
            action_id = int(action)
            if action_id < 0 or action_id >= len(config.ACTIONS):
                raise ValueError("Action index is out of range")
            action_name = config.ACTIONS[action_id]

        if action_id not in self.get_valid_actions():
            raise ValueError(
                "Action is masked/invalid: {}. Valid actions: {}".format(
                    action_name,
                    [config.ACTIONS[index] for index in self.get_valid_actions()],
                )
            )
        return action_name

    def _advance_fire_subtick(self):
        health_loss_reward = 0.0
        fire_snapshot = list(self.fire_tiles)
        damage_per_subtick = (
            config.FIRE_DAMAGE_PER_TICK / config.FIRE_TICK_SUBDIVISIONS
        )

        for pos in fire_snapshot:
            if pos not in self.fire_tiles:
                continue
            fire = self._fire_data[pos]
            if fire.health <= 0:
                continue

            damage = min(damage_per_subtick, fire.health)
            fire.health -= damage
            health_loss_reward += damage * config.FOREST_HEALTH_LOSS_REWARD
            if fire.health <= 0:
                fire.health = 0

        return health_loss_reward

    def _advance_fire_spread_one_tick(self):
        # Fixed per-tile draws prevent skipped targets from shifting later rolls.
        spread_rolls = {}
        for row in range(self.size):
            for col in range(self.size):
                source = (row, col)
                for neighbor in self._neighbors(source):
                    spread_rolls[(source, neighbor)] = self.rng.random()

        fire_snapshot = list(self.fire_tiles)
        for pos in fire_snapshot:
            if pos not in self.fire_tiles:
                continue
            fire = self._fire_data[pos]
            if fire.burning_age >= config.FIRE_NEW_TICK_GRACE:
                damage = config.INITIAL_FOREST_HEALTH - fire.health
                if damage >= 50:
                    spread_probability = (
                        config.FIRE_PEAK_PROBABILITY
                        * math.exp(
                            -((damage - 75) ** 2)
                            / (2 * config.FIRE_PROBABILITY_SIGMA ** 2)
                        )
                    )
                    for neighbor in self._neighbors(pos):
                        if neighbor in self.fire_tiles:
                            continue
                        if neighbor == self.agent_pos:
                            continue
                        terrain = self._terrain_at(neighbor)
                        if terrain not in (FOREST, EXTINGUISHED):
                            continue
                        if spread_rolls[(pos, neighbor)] < spread_probability:
                            health = (
                                self._fire_data[neighbor].health
                                if terrain == EXTINGUISHED
                                else config.INITIAL_FOREST_HEALTH
                            )
                            self.fire_tiles.add(neighbor)
                            self._terrain[neighbor] = BURNING
                            self._fire_data[neighbor] = FireTile(health=health)

            fire.burning_age += 1
            if fire.health <= 0:
                self._burnt(pos)

    def _extinguish(self, pos):
        fire = self._fire_data[pos]
        self._terrain[pos] = EXTINGUISHED
        self.fire_tiles.remove(pos)

    def _burnt(self, pos):
        self._terrain[pos] = BURNT
        self.fire_tiles.remove(pos)
        del self._fire_data[pos]

    def _health_left(self):
        total = 0
        for pos, terrain in self._terrain.items():
            if terrain == FOREST:
                total += config.INITIAL_FOREST_HEALTH
            elif terrain in (BURNING, EXTINGUISHED):
                total += self._fire_data[pos].health if pos in self._fire_data else config.INITIAL_FOREST_HEALTH
            elif terrain == BURNING:
                total += self._fire_data[pos].health
        return total

    def health_left(self):
        return self._health_left()

    def fire_info(self, pos):
        """Return (health, burning_age, hit) for a fire tile, else None."""
        fire = self._fire_data.get(pos)
        if fire is None:
            return None
        return fire.health, fire.burning_age, fire.hit

    def _distance_bucket(self, distance):
        if distance is None:
            return 5
        if distance == 0:
            return 0
        if distance == 1:
            return 1
        if distance <= 3:
            return 2
        if distance <= 6:
            return 3
        return 4

    def _nearest_fire(self):
        if not self.fire_tiles:
            return None
        return min(
            self.fire_tiles,
            key=lambda pos: (
                self._shortest_distance(self.agent_pos, pos)
                if self._shortest_distance(self.agent_pos, pos) is not None
                else 1000
            ),
        )

    def _shortest_distance(self, start, target):
        if start == target:
            return 0
        queue = deque([(start, 0)])
        visited = {start}
        while queue:
            pos, distance = queue.popleft()
            for neighbor in self._neighbors(pos):
                if neighbor in visited or not self._in_bounds(neighbor):
                    continue
                if neighbor == target:
                    return distance + 1
                terrain = self._terrain_at(neighbor)
                if terrain in (WATER, BURNING):
                    continue
                visited.add(neighbor)
                queue.append((neighbor, distance + 1))
        return None

    def _direction_to(self, target):
        if target is None:
            return 4
        queue = deque(
            (pos, direction)
            for direction, pos in enumerate(self._neighbors(self.agent_pos))
        )
        visited = {self.agent_pos}
        while queue:
            pos, first_move = queue.popleft()
            if pos == target:
                return first_move
            if (
                pos in visited
                or not self._in_bounds(pos)
                or self._terrain_at(pos) in (WATER, BURNING)
            ):
                continue
            visited.add(pos)
            queue.extend((neighbor, first_move) for neighbor in self._neighbors(pos))
        return 4

    def _bfs_info(self):
        """One breadth-first search from the agent.

        Returns {cell: (walking distance, first move)}. Water and burning cells
        are reached but not walked through, exactly like the older helpers.
        """
        agent = self.agent_pos
        info = {}
        queue = deque(
            (pos, direction, 1)
            for direction, pos in enumerate(self._neighbors(agent))
        )
        while queue:
            pos, first_move, distance = queue.popleft()
            if pos == agent or pos in info or not self._in_bounds(pos):
                continue
            info[pos] = (distance, first_move)
            if self._terrain_at(pos) in (WATER, BURNING):
                continue
            for neighbor in self._neighbors(pos):
                queue.append((neighbor, first_move, distance + 1))
        return info

    def get_state(self):
        if config.VIEW_MODE in ("local", "local_no_window"):
            return self._get_local_state()
        if config.VIEW_MODE not in ("full", "full_window"):
            raise ValueError("Unknown VIEW_MODE: {}".format(config.VIEW_MODE))
        return self._get_full_state()

    def _get_full_state(self):
        info = self._bfs_info()
        agent = self.agent_pos

        def dist(pos):
            if pos == agent:
                return 0
            entry = info.get(pos)
            return None if entry is None else entry[0]

        def direction(pos):
            if pos is None:
                return 4
            entry = info.get(pos)
            return 4 if entry is None else entry[1]

        if config.FIRE_HIDDEN:
            radius = config.FIRE_HIDDEN_RADIUS
            nearest_fire = None
            fire_distance = None
            for pos in self.fire_tiles:
                if (
                    abs(pos[0] - agent[0]) <= radius
                    and abs(pos[1] - agent[1]) <= radius
                ):
                    distance = dist(pos)
                    if distance is not None and (
                        fire_distance is None or distance < fire_distance
                    ):
                        nearest_fire = pos
                        fire_distance = distance
        else:
            nearest_fire = None
            if self.fire_tiles:
                nearest_fire = min(
                    self.fire_tiles,
                    key=lambda pos: (
                        dist(pos) if dist(pos) is not None else 1000
                    ),
                )
            fire_distance = (
                dist(nearest_fire) if nearest_fire is not None else None
            )

        nearest_source = None
        source_distance = None
        known_sources = [
            pos
            for pos, units in self.water_sources.items()
            if units > 0
        ]
        if known_sources:
            known_sources.sort(
                key=lambda pos: (
                    dist(pos) if dist(pos) is not None else 1000
                )
            )
            for source_pos in known_sources:
                distance = dist(source_pos)
                if distance is not None:
                    nearest_source = source_pos
                    source_distance = distance
                    break

        source_level = 0
        if nearest_source is not None:
            units = self.water_sources[nearest_source]
            if units > 0:
                source_level = min(3, units // 3 + 1)
        fire_need = 0
        if nearest_fire is not None:
            fire = self._fire_data[nearest_fire]
            fire_need = (
                config.YOUNG_FIRE_WATER_UNITS
                if fire.hit or fire.health > config.INITIAL_FOREST_HEALTH - 50
                else config.MATURE_FIRE_WATER_UNITS
            )

        window = []
        radius = config.FULL_STATE_WINDOW_RADIUS
        for row_offset in range(-radius, radius + 1):
            for col_offset in range(-radius, radius + 1):
                window.append(
                    self._view_symbol(
                        (
                            self.agent_pos[0] + row_offset,
                            self.agent_pos[1] + col_offset,
                        )
                    )
                )

        return (
            self.bucket_units,
            direction(nearest_fire),
            self._distance_bucket(fire_distance),
            direction(nearest_source),
            self._distance_bucket(source_distance),
            source_level,
            fire_need,
            tuple(window),
            self._fire_tick_remainder,
        )

    def _reset_local_memory(self):
        self._viewed_tiles = set()
        self._remembered_terrain = {}
        self._remembered_source_units = {}

    def _update_local_memory(self):
        radius = config.LOCAL_VIEW_RADIUS
        row, col = self.agent_pos
        for row_offset in range(-radius, radius + 1):
            for col_offset in range(-radius, radius + 1):
                pos = (row + row_offset, col + col_offset)
                if not self._in_bounds(pos):
                    continue
                self._viewed_tiles.add(pos)
                terrain = self._terrain_at(pos)
                self._remembered_terrain[pos] = terrain
                if terrain == WATER:
                    self._remembered_source_units[pos] = self.water_sources[pos]

    def _remembered_bfs_info(self):
        agent = self.agent_pos
        info = {}
        queue = deque(
            (pos, direction, 1)
            for direction, pos in enumerate(self._neighbors(agent))
        )
        while queue:
            pos, first_move, distance = queue.popleft()
            if pos == agent or pos in info or not self._in_bounds(pos):
                continue
            info[pos] = (distance, first_move)
            terrain = self._remembered_terrain.get(pos)
            if terrain in (WATER, BURNING):
                continue
            for neighbor in self._neighbors(pos):
                queue.append((neighbor, first_move, distance + 1))
        return info

    def _nearest_unviewed_direction(self, info):
        unviewed = [
            (row, col)
            for row in range(self.size)
            for col in range(self.size)
            if (row, col) not in self._viewed_tiles
        ]
        if not unviewed:
            return 4
        candidate = min(
            unviewed,
            key=lambda pos: (
                info[pos][0] if pos in info else 1000,
                pos,
            ),
        )
        return info[candidate][1] if candidate in info else 4

    def _get_local_state(self):
        self._update_local_memory()
        info = self._remembered_bfs_info()
        agent = self.agent_pos

        def dist(pos):
            if pos == agent:
                return 0
            entry = info.get(pos)
            return None if entry is None else entry[0]

        def direction(pos):
            if pos is None:
                return 4
            entry = info.get(pos)
            return 4 if entry is None else entry[1]

        nearest_fire = None
        if self.fire_tiles:
            nearest_fire = min(
                self.fire_tiles,
                key=lambda pos: (
                    dist(pos) if dist(pos) is not None else 1000
                ),
            )
        fire_distance = (
            dist(nearest_fire) if nearest_fire is not None else None
        )

        known_sources = [
            pos
            for pos, units in self._remembered_source_units.items()
            if units > 0
        ]
        known_sources.sort(
            key=lambda pos: (
                dist(pos) if dist(pos) is not None else 1000
            )
        )
        nearest_source = next(
            (
                pos
                for pos in known_sources
                if dist(pos) is not None
            ),
            None,
        )
        source_distance = (
            dist(nearest_source) if nearest_source is not None else None
        )
        source_level = 0
        if nearest_source is not None:
            units = self._remembered_source_units[nearest_source]
            source_level = min(3, units // 3 + 1)

        fire_need = 0
        if nearest_fire is not None:
            fire = self._fire_data[nearest_fire]
            fire_need = (
                config.YOUNG_FIRE_WATER_UNITS
                if fire.hit or fire.health > config.INITIAL_FOREST_HEALTH - 50
                else config.MATURE_FIRE_WATER_UNITS
            )

        window = []
        radius = config.LOCAL_VIEW_RADIUS
        for row_offset in range(-radius, radius + 1):
            for col_offset in range(-radius, radius + 1):
                window.append(
                    self._view_symbol(
                        (
                            self.agent_pos[0] + row_offset,
                            self.agent_pos[1] + col_offset,
                        )
                    )
                )

        return (
            self.bucket_units,
            direction(nearest_fire),
            self._distance_bucket(fire_distance),
            direction(nearest_source),
            self._distance_bucket(source_distance),
            source_level,
            fire_need,
            tuple(window),
            self._fire_tick_remainder,
            self._nearest_unviewed_direction(info),
        )

    def _get_state_reference(self):
        if config.FIRE_HIDDEN:
            radius = config.FIRE_HIDDEN_RADIUS
            observed_fires = [
                pos
                for pos in self.fire_tiles
                if abs(pos[0] - self.agent_pos[0]) <= radius
                and abs(pos[1] - self.agent_pos[1]) <= radius
            ]
            nearest_fire = None
            fire_distance = None
            for pos in observed_fires:
                distance = self._shortest_distance(self.agent_pos, pos)
                if distance is not None and (
                    fire_distance is None or distance < fire_distance
                ):
                    nearest_fire = pos
                    fire_distance = distance
        else:
            nearest_fire = self._nearest_fire()
            fire_distance = (
                self._shortest_distance(self.agent_pos, nearest_fire)
                if nearest_fire is not None
                else None
            )

        known_sources = [
            pos
            for pos, units in self.water_sources.items()
            if units > 0
        ]
        nearest_source = None
        source_distance = None
        if known_sources:
            known_sources.sort(
                key=lambda pos: (
                    self._shortest_distance(self.agent_pos, pos)
                    if self._shortest_distance(self.agent_pos, pos) is not None
                    else 1000
                )
            )
            for source_pos in known_sources:
                distance = self._shortest_distance(self.agent_pos, source_pos)
                if distance is not None:
                    nearest_source = source_pos
                    source_distance = distance
                    break

        source_level = 0
        if nearest_source is not None:
            units = self.water_sources[nearest_source]
            if units > 0:
                source_level = min(3, units // 3 + 1)
        fire_need = 0
        if nearest_fire is not None:
            fire = self._fire_data[nearest_fire]
            fire_need = (
                config.YOUNG_FIRE_WATER_UNITS
                if fire.hit or fire.health > config.INITIAL_FOREST_HEALTH - 50
                else config.MATURE_FIRE_WATER_UNITS
            )

        window = []
        radius = config.FULL_STATE_WINDOW_RADIUS
        for row_offset in range(-radius, radius + 1):
            for col_offset in range(-radius, radius + 1):
                window.append(
                    self._view_symbol(
                        (
                            self.agent_pos[0] + row_offset,
                            self.agent_pos[1] + col_offset,
                        )
                    )
                )

        return (
            self.bucket_units,
            self._direction_to(nearest_fire),
            self._distance_bucket(fire_distance),
            self._direction_to(nearest_source),
            self._distance_bucket(source_distance),
            source_level,
            fire_need,
            tuple(window),
            self._fire_tick_remainder,
        )

    def _view_symbol(self, pos):
        if not self._in_bounds(pos):
            return -1
        terrain = self._terrain_at(pos)
        symbols = {
            FOREST: 0,
            WATER: 1,
            BRIDGE: 2,
            BURNING: 3,
            BURNT: 4,
            EXTINGUISHED: 5,
        }
        return symbols.get(terrain, 0)

    def render(self, mode="text"):
        symbols = {
            FOREST: ".",
            WATER: "~",
            BRIDGE: "=",
            BURNING: "*",
            BURNT: "#",
            EXTINGUISHED: "x",
        }
        lines = []
        for row in range(self.size):
            cells = []
            for col in range(self.size):
                pos = (row, col)
                if pos == self.agent_pos:
                    cells.append("A")
                else:
                    cells.append(symbols[self._terrain_at(pos)])
            lines.append(" ".join(cells))
        lines.append(
            "bucket={}/{} fire={} actions={}".format(
                self.bucket_units,
                config.BUCKET_CAPACITY_UNITS,
                len(self.fire_tiles),
                self.actions_taken,
            )
        )
        return "\n".join(lines)
