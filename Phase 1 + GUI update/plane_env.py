import math

import config
from env import (
    BURNING,
    BRIDGE,
    BURNT,
    EXTINGUISHED,
    FOREST,
    WATER,
    FireTile,
    ForestFireEnv,
)


PLANE_ACTIONS = (
    "MOVE_N",
    "MOVE_E",
    "MOVE_S",
    "MOVE_W",
    "FILL",
    "DROP",
    "WAIT",
)
PLANE_ACTION_TO_ID = {
    name: action_id
    for action_id, name in enumerate(PLANE_ACTIONS)
}
PLANE_MOVE_DELTAS = (
    (-1, 0),
    (0, 1),
    (1, 0),
    (0, -1),
)

NORTH, EAST, SOUTH, WEST, HERE, NO_TARGET = range(6)


class PlaneFireEnv(ForestFireEnv):
    """Airborne variant that reuses the project fire and reward model."""

    bucket_capacity_units = 6
    drop_action_units = 3

    def __init__(
        self,
        seed=None,
        fixed_layout=True,
        fixed_fire=False,
        size=None,
        movement_tick_cost=0.5,
    ):
        scaled_tick_cost = movement_tick_cost * config.FIRE_TICK_SUBDIVISIONS
        if (
            movement_tick_cost <= 0
            or not math.isclose(scaled_tick_cost, round(scaled_tick_cost))
        ):
            raise ValueError(
                "Movement tick cost must be a positive multiple of a half tick"
            )
        super().__init__(
            seed=seed,
            fixed_layout=fixed_layout,
            fixed_fire=fixed_fire,
            size=size,
        )
        self.movement_tick_cost = movement_tick_cost
        self.ticks_elapsed = 0.0
        self.water_used = 0
        self.action_counts = {}

    def reset(self, seed=None, fire_seed=None):
        state = super().reset(
            seed=seed,
            fire_seed=fire_seed,
            agent_start=config.FIXED_AGENT_POSITION,
        )
        self.ticks_elapsed = 0.0
        self.water_used = 0
        self.action_counts = {
            action: 0
            for action in PLANE_ACTIONS
        }
        return state

    def snapshot(self):
        state = super().snapshot()
        state.update({
            "plane_ticks_elapsed": self.ticks_elapsed,
            "plane_water_used": self.water_used,
            "plane_action_counts": dict(self.action_counts),
            "plane_movement_tick_cost": self.movement_tick_cost,
        })
        return state

    def restore(self, snapshot):
        super().restore(snapshot)
        self.ticks_elapsed = snapshot["plane_ticks_elapsed"]
        self.water_used = snapshot["plane_water_used"]
        self.action_counts = dict(snapshot["plane_action_counts"])
        self.movement_tick_cost = snapshot["plane_movement_tick_cost"]

    def get_valid_actions(self):
        valid = []
        row, col = self.agent_pos

        for action_id, (row_delta, col_delta) in enumerate(PLANE_MOVE_DELTAS):
            target = (row + row_delta, col + col_delta)
            if self._in_bounds(target):
                valid.append(action_id)

        if (
            self.bucket_units < self.bucket_capacity_units
            and self._terrain_at(self.agent_pos) == WATER
            and self.water_sources.get(self.agent_pos, 0) > 0
        ):
            valid.append(PLANE_ACTION_TO_ID["FILL"])

        if (
            self.bucket_units >= self.drop_action_units
            and self._burning_plus_targets()
        ):
            valid.append(PLANE_ACTION_TO_ID["DROP"])

        if not valid:
            valid.append(PLANE_ACTION_TO_ID["WAIT"])
        return valid

    def action_mask(self):
        mask = [0] * len(PLANE_ACTIONS)
        for action_id in self.get_valid_actions():
            mask[action_id] = 1
        return tuple(mask)

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode is already done; call reset().")
        action_name = self._validate_plane_action(action)
        self.action_counts[action_name] += 1
        reward = config.STEP_COST_REWARD
        info = {"action": action_name}

        if action_name.startswith("MOVE_"):
            direction = PLANE_ACTION_TO_ID[action_name]
            row_delta, col_delta = PLANE_MOVE_DELTAS[direction]
            self.agent_pos = (
                self.agent_pos[0] + row_delta,
                self.agent_pos[1] + col_delta,
            )
            subticks = round(
                self.movement_tick_cost * config.FIRE_TICK_SUBDIVISIONS
            )
            time_cost = self.movement_tick_cost
        elif action_name == "FILL":
            available = self.water_sources[self.agent_pos]
            units_taken = min(
                self.bucket_capacity_units - self.bucket_units,
                available,
            )
            self.bucket_units += units_taken
            self.water_sources[self.agent_pos] -= units_taken
            subticks = config.FIRE_TICK_SUBDIVISIONS
            time_cost = 1.0
        elif action_name == "DROP":
            for target in self._burning_plus_targets()[:self.drop_action_units]:
                self.bucket_units -= 1
                self.water_used += 1
                fire = self._fire_data[target]
                damage = config.INITIAL_FOREST_HEALTH - fire.health
                if fire.hit or damage < 50:
                    self._extinguish(target)
                else:
                    fire.hit = True
            subticks = config.FIRE_TICK_SUBDIVISIONS
            time_cost = 1.0
        else:
            subticks = config.FIRE_TICK_SUBDIVISIONS
            time_cost = 1.0

        for _ in range(subticks):
            reward += self._advance_fire_subtick()
            self._fire_tick_remainder += 1
            if self._fire_tick_remainder == config.FIRE_TICK_SUBDIVISIONS:
                self._fire_tick_remainder = 0
                self._advance_fire_spread_one_tick()

        self.ticks_elapsed += time_cost
        if not self.fire_tiles:
            self.done = True

        self.actions_taken += 1
        forest_actions = sum(
            terrain in (FOREST, BURNING, BURNT, EXTINGUISHED)
            for terrain in self._terrain.values()
        )
        if (
            not self.done
            and self.ticks_elapsed
            > config.MAX_EPISODE_ACTIONS_MULTIPLIER * forest_actions
        ):
            raise RuntimeError(
                "Episode exceeded 10 times the number of forest ticks"
            )

        if self.done:
            health_left = self._health_left()
            reward += config.EXTINGUISH_END_BONUS * (
                health_left / self.starting_forest_health
            )
            info["health_saved_fraction"] = (
                health_left / self.starting_forest_health
            )

        info["actions_taken"] = self.actions_taken
        info["ticks_elapsed"] = self.ticks_elapsed
        info["water_used"] = self.water_used
        info["action_counts"] = dict(self.action_counts)
        info["bucket_units"] = self.bucket_units
        info["burning_count"] = len(self.fire_tiles)
        return self.get_state(), reward, self.done, info

    def get_state(self):
        nearest_fire = self._nearest_by_distance(self.fire_tiles)
        active_sources = tuple(
            pos
            for pos, units in self.water_sources.items()
            if units > 0
        )
        nearest_source = self._nearest_by_distance(active_sources)
        plus_fires = self._burning_plus_targets()
        mature_fires = sum(
            config.INITIAL_FOREST_HEALTH - self._fire_data[pos].health >= 50
            and not self._fire_data[pos].hit
            for pos in plus_fires
        )

        return (
            self.bucket_units,
            self._direction_to(nearest_fire),
            self._distance_bucket(nearest_fire),
            self._direction_to(nearest_source),
            self._distance_bucket(nearest_source),
            self.water_sources.get(nearest_source, 0),
            min(len(plus_fires), 3),
            min(mature_fires, 2),
            self._fire_count_bucket(len(self.fire_tiles)),
            self._direction_to_fire_center(),
            self._fire_spread_bucket(),
            self._fire_tick_remainder,
        )

    def get_full_state(self):
        terrain_codes = {
            FOREST: 0,
            WATER: 1,
            BRIDGE: 2,
            BURNING: 3,
            BURNT: 4,
            EXTINGUISHED: 5,
        }
        map_code = 0
        cell_width = 24
        for index, pos in enumerate(
            (row, col)
            for row in range(self.size)
            for col in range(self.size)
        ):
            fire = self._fire_data.get(pos)
            fire_health = 0 if fire is None else int(round(fire.health))
            burning_age = 0 if fire is None else fire.burning_age
            fire_hit = 0 if fire is None else int(fire.hit)
            if not 0 <= fire_health <= 127 or not 0 <= burning_age <= 255:
                raise ValueError("Fire state is outside the full-map encoding")
            cell_code = (
                terrain_codes[self._terrain_at(pos)]
                | (self.water_sources.get(pos, 0) << 3)
                | (fire_health << 5)
                | (burning_age << 12)
                | (fire_hit << 20)
            )
            map_code |= cell_code << (index * cell_width)

        return (
            self.size,
            self.agent_pos[0],
            self.agent_pos[1],
            self.bucket_units,
            round(self.ticks_elapsed * config.FIRE_TICK_SUBDIVISIONS),
            self._fire_tick_remainder,
            map_code,
        )

    def _validate_plane_action(self, action):
        if isinstance(action, str):
            if action not in PLANE_ACTION_TO_ID:
                raise ValueError("Unknown plane action: {}".format(action))
            action_id = PLANE_ACTION_TO_ID[action]
            action_name = action
        else:
            action_id = int(action)
            if action_id < 0 or action_id >= len(PLANE_ACTIONS):
                raise ValueError("Plane action index is out of range")
            action_name = PLANE_ACTIONS[action_id]

        if action_id not in self.get_valid_actions():
            valid_names = [
                PLANE_ACTIONS[index]
                for index in self.get_valid_actions()
            ]
            raise ValueError(
                "Action is masked/invalid: {}. Valid actions: {}".format(
                    action_name,
                    valid_names,
                )
            )
        return action_name

    def _plus_positions(self):
        row, col = self.agent_pos
        return (
            (row, col),
            (row - 1, col),
            (row, col + 1),
            (row + 1, col),
            (row, col - 1),
        )

    def _burning_plus_targets(self):
        return tuple(
            pos
            for pos in self._plus_positions()
            if (
                pos in self.fire_tiles
                and self._fire_data[pos].health > 0
            )
        )

    def _nearest_by_distance(self, positions):
        if not positions:
            return None
        return min(
            positions,
            key=lambda pos: (
                abs(pos[0] - self.agent_pos[0])
                + abs(pos[1] - self.agent_pos[1]),
                pos[0],
                pos[1],
            ),
        )

    def _direction_to(self, target):
        if target is None:
            return NO_TARGET
        target_row, target_col = target
        if target_row == self.agent_pos[0] and target_col == self.agent_pos[1]:
            return HERE
        current_distance = (
            abs(target_row - self.agent_pos[0])
            + abs(target_col - self.agent_pos[1])
        )
        for direction, (row_delta, col_delta) in enumerate(
            PLANE_MOVE_DELTAS
        ):
            next_pos = (
                self.agent_pos[0] + row_delta,
                self.agent_pos[1] + col_delta,
            )
            next_distance = (
                abs(target_row - next_pos[0])
                + abs(target_col - next_pos[1])
            )
            if next_distance < current_distance:
                return direction
        return NO_TARGET

    def _distance_bucket(self, target):
        if target is None:
            return 4
        distance = (
            abs(target[0] - self.agent_pos[0])
            + abs(target[1] - self.agent_pos[1])
        )
        return min(distance, 3)

    @staticmethod
    def _fire_count_bucket(fire_count):
        if fire_count == 0:
            return 0
        if fire_count == 1:
            return 1
        if fire_count <= 3:
            return 2
        if fire_count <= 6:
            return 3
        return 4

    def _fire_center(self):
        if not self.fire_tiles:
            return None
        return (
            sum(pos[0] for pos in self.fire_tiles) / len(self.fire_tiles),
            sum(pos[1] for pos in self.fire_tiles) / len(self.fire_tiles),
        )

    def _direction_to_fire_center(self):
        return self._direction_to(self._fire_center())

    def _fire_spread_bucket(self):
        center = self._fire_center()
        if center is None:
            return 0
        spread = max(
            abs(row - center[0]) + abs(col - center[1])
            for row, col in self.fire_tiles
        )
        return min(int(math.ceil(spread)), 3)

    def _advance_fire_spread_one_tick(self):
        spread_rolls = {}
        for row in range(self.size):
            for col in range(self.size):
                source = (row, col)
                for neighbor in self._neighbors(source):
                    spread_rolls[(source, neighbor)] = self.rng.random()

        fire_snapshot = sorted(self.fire_tiles)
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
