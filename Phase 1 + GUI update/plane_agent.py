import json
import math

from agents import TabularAgent
from plane_env import PLANE_ACTIONS


class PlaneTabularAgent(TabularAgent):
    def __init__(
        self,
        *args,
        grid_size=None,
        movement_tick_cost=None,
        observation_mode="summary",
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        if observation_mode not in ("summary", "full_map"):
            raise ValueError("Unknown plane observation mode: {}".format(
                observation_mode
            ))
        self.grid_size = grid_size
        self.movement_tick_cost = movement_tick_cost
        self.observation_mode = observation_mode

    def values(self, state):
        self.states_seen.add(state)
        if state not in self.q:
            self.q[state] = [0.0] * len(PLANE_ACTIONS)
        return self.q[state]

    def state_for(self, env):
        if self.observation_mode == "full_map":
            return env.get_full_state()
        return env.get_state()

    def save(self, path):
        super().save(path)
        with open(path, "r", encoding="utf-8") as source:
            payload = json.load(source)
        payload["plane_grid_size"] = self.grid_size
        payload["plane_movement_tick_cost"] = self.movement_tick_cost
        payload["plane_observation_mode"] = self.observation_mode
        with open(path, "w", encoding="utf-8") as output:
            json.dump(payload, output, sort_keys=True)

    def load(
        self,
        path,
        expected_grid_size=None,
        expected_movement_tick_cost=None,
        expected_observation_mode=None,
    ):
        payload = super().load(path)
        saved_grid_size = payload.get("plane_grid_size")
        saved_movement_tick_cost = payload.get(
            "plane_movement_tick_cost"
        )
        saved_observation_mode = payload.get(
            "plane_observation_mode",
            "summary",
        )
        if (
            expected_grid_size is not None
            and saved_grid_size != expected_grid_size
        ):
            raise ValueError(
                "Plane Q-table grid size {} does not match {}".format(
                    saved_grid_size,
                    expected_grid_size,
                )
            )
        if (
            expected_movement_tick_cost is not None
            and saved_movement_tick_cost is not None
            and not math.isclose(
                saved_movement_tick_cost,
                expected_movement_tick_cost,
            )
        ):
            raise ValueError(
                "Plane Q-table movement cost {} does not match {}".format(
                    saved_movement_tick_cost,
                    expected_movement_tick_cost,
                )
            )
        if (
            expected_observation_mode is not None
            and saved_observation_mode != expected_observation_mode
        ):
            raise ValueError(
                "Plane observation mode {} does not match {}".format(
                    saved_observation_mode,
                    expected_observation_mode,
                )
            )
        self.grid_size = saved_grid_size
        self.movement_tick_cost = saved_movement_tick_cost
        self.observation_mode = saved_observation_mode
        return payload
