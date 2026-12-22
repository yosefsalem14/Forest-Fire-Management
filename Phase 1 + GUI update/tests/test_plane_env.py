import unittest
from unittest.mock import patch

import config
from env import BURNING, BRIDGE, BURNT, EXTINGUISHED, FOREST, WATER, FireTile
from plane_env import (
    HERE,
    PLANE_ACTIONS,
    PLANE_ACTION_TO_ID,
    PlaneFireEnv,
)


class PlaneFireEnvTests(unittest.TestCase):
    def setUp(self):
        self.env = PlaneFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=True,
            fixed_fire=True,
        )
        self.env.reset(seed=config.DEFAULT_MAP_SEED)

    def clear_fires(self):
        for pos in tuple(self.env.fire_tiles):
            self.env._terrain[pos] = FOREST
            del self.env._fire_data[pos]
        self.env.fire_tiles.clear()

    def add_fire(self, pos, health=100, burning_age=0, hit=False):
        self.env.fire_tiles.add(pos)
        self.env._terrain[pos] = BURNING
        self.env._fire_data[pos] = FireTile(
            health=health,
            burning_age=burning_age,
            hit=hit,
        )

    def test_plane_starts_at_fixed_origin_and_has_seven_actions(self):
        self.assertEqual(self.env.agent_pos, (0, 0))
        self.assertEqual(len(PLANE_ACTIONS), 7)
        self.assertEqual(len(self.env.action_mask()), 7)
        self.assertNotIn(PLANE_ACTION_TO_ID["WAIT"], self.env.get_valid_actions())

    def test_flying_can_enter_water_bridge_burning_and_burnt_tiles(self):
        cases = (
            ((2, 0), "MOVE_E", WATER),
            ((2, 1), "MOVE_E", BRIDGE),
            ((5, 4), "MOVE_E", BURNING),
            ((0, 0), "MOVE_E", BURNT),
        )
        for start, action, terrain in cases:
            with self.subTest(terrain=terrain):
                self.env.reset(seed=config.DEFAULT_MAP_SEED)
                self.env.agent_pos = start
                if terrain == BURNT:
                    self.env._terrain[(0, 1)] = BURNT
                self.assertIn(
                    PLANE_ACTION_TO_ID[action],
                    self.env.get_valid_actions(),
                )
                self.env.step(action)
                self.assertEqual(self.env.agent_pos, {
                    "MOVE_N": (start[0] - 1, start[1]),
                    "MOVE_E": (start[0], start[1] + 1),
                    "MOVE_S": (start[0] + 1, start[1]),
                    "MOVE_W": (start[0], start[1] - 1),
                }[action])

    def test_fill_requires_water_under_plane_and_obeys_capacity(self):
        self.env.agent_pos = (2, 1)
        self.assertIn(
            PLANE_ACTION_TO_ID["FILL"],
            self.env.get_valid_actions(),
        )
        self.env.step("FILL")
        self.assertEqual(self.env.bucket_units, 3)
        self.assertEqual(self.env.water_sources[(2, 1)], 0)
        self.assertNotIn(
            PLANE_ACTION_TO_ID["FILL"],
            self.env.get_valid_actions(),
        )

        self.env.agent_pos = (2, 2)
        self.assertEqual(self.env._terrain_at(self.env.agent_pos), BRIDGE)
        self.assertNotIn(
            PLANE_ACTION_TO_ID["FILL"],
            self.env.get_valid_actions(),
        )

        self.env.agent_pos = (2, 3)
        self.env.water_sources[(2, 3)] = 3
        self.env.bucket_units = 4
        self.env.step("FILL")
        self.assertEqual(self.env.bucket_units, 6)
        self.assertEqual(self.env.water_sources[(2, 3)], 1)

    def test_drop_masks_below_three_units_and_hits_plus_targets_at_edge(self):
        self.clear_fires()
        self.env.agent_pos = (0, 0)
        self.env.bucket_units = 2
        self.add_fire((0, 0), health=90)
        self.add_fire((0, 1), health=90)
        self.add_fire((1, 0), health=90)
        self.assertNotIn(
            PLANE_ACTION_TO_ID["DROP"],
            self.env.get_valid_actions(),
        )

        self.env.bucket_units = 6
        self.assertIn(
            PLANE_ACTION_TO_ID["DROP"],
            self.env.get_valid_actions(),
        )
        _, _, done, info = self.env.step("DROP")

        self.assertTrue(done)
        self.assertEqual(self.env.fire_tiles, set())
        self.assertEqual(self.env.bucket_units, 3)
        self.assertEqual(info["water_used"], 3)
        self.assertEqual(info["action_counts"]["DROP"], 1)

    def test_one_mature_fire_needs_two_plane_drops(self):
        self.clear_fires()
        self.env.agent_pos = (2, 2)
        self.env.bucket_units = 6
        fire_pos = (2, 3)
        self.add_fire(fire_pos, health=50)

        self.env.step("DROP")
        self.assertIn(fire_pos, self.env.fire_tiles)
        self.assertTrue(self.env._fire_data[fire_pos].hit)
        self.assertEqual(self.env.bucket_units, 5)

        _, _, done, info = self.env.step("DROP")
        self.assertTrue(done)
        self.assertNotIn(fire_pos, self.env.fire_tiles)
        self.assertEqual(self.env.bucket_units, 4)
        self.assertEqual(info["water_used"], 2)

    def test_move_costs_half_tick_and_every_second_move_advances_fire(self):
        fire = self.env._fire_data[(5, 5)]
        fire.health = 70

        state, _, _, info = self.env.step("MOVE_E")
        self.assertEqual(fire.health, 65)
        self.assertEqual(state[-1], 1)
        self.assertEqual(info["ticks_elapsed"], 0.5)

        state, _, _, info = self.env.step("MOVE_S")
        self.assertEqual(fire.health, 60)
        self.assertEqual(fire.burning_age, 1)
        self.assertEqual(state[-1], 0)
        self.assertEqual(info["ticks_elapsed"], 1.0)

    def test_slower_plane_configuration_advances_one_tick_per_move(self):
        env = PlaneFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=True,
            fixed_fire=True,
            movement_tick_cost=1.0,
        )
        env.reset(seed=config.DEFAULT_MAP_SEED)
        fire = env._fire_data[(5, 5)]

        state, _, _, info = env.step("MOVE_E")

        self.assertEqual(fire.health, 90)
        self.assertEqual(fire.burning_age, 1)
        self.assertEqual(state[-1], 0)
        self.assertEqual(info["ticks_elapsed"], 1.0)

    def test_half_tick_moves_use_elapsed_tick_episode_limit(self):
        forest_actions = sum(
            terrain in (FOREST, BURNING, BURNT, EXTINGUISHED)
            for terrain in self.env._terrain.values()
        )
        action_limit = (
            config.MAX_EPISODE_ACTIONS_MULTIPLIER * forest_actions
        )
        self.env.actions_taken = action_limit
        self.env.ticks_elapsed = action_limit - 1

        _, _, _, info = self.env.step("MOVE_E")

        self.assertEqual(self.env.actions_taken, action_limit + 1)
        self.assertEqual(info["ticks_elapsed"], action_limit - 0.5)

    def test_snapshot_restore_replays_plane_metrics_and_fire_timing(self):
        self.env.step("MOVE_E")
        snapshot = self.env.snapshot()
        self.env.step("MOVE_S")
        self.assertEqual(self.env.ticks_elapsed, 1.0)
        self.assertEqual(self.env.action_counts["MOVE_E"], 1)
        self.assertEqual(self.env.action_counts["MOVE_S"], 1)

        self.env.restore(snapshot)

        self.assertEqual(self.env.ticks_elapsed, 0.5)
        self.assertEqual(self.env.water_used, 0)
        self.assertEqual(self.env.action_counts["MOVE_E"], 1)
        self.assertEqual(self.env.action_counts["MOVE_S"], 0)
        self.assertEqual(self.env._fire_tick_remainder, 1)
        self.assertEqual(self.env.agent_pos, (0, 1))

    def test_fill_and_wait_each_cost_one_tick(self):
        self.env.agent_pos = (2, 1)
        _, _, _, info = self.env.step("FILL")
        self.assertEqual(info["ticks_elapsed"], 1.0)

        with patch.object(self.env, "get_valid_actions", return_value=[
            PLANE_ACTION_TO_ID["WAIT"]
        ]):
            _, _, _, info = self.env.step("WAIT")
        self.assertEqual(info["ticks_elapsed"], 2.0)

    def test_fire_can_spread_onto_plane_tile(self):
        self.clear_fires()
        plane_pos = (3, 3)
        self.env.agent_pos = plane_pos
        self.add_fire(
            (3, 2),
            health=25,
            burning_age=config.FIRE_NEW_TICK_GRACE,
        )

        with patch.object(self.env.rng, "random", return_value=0.0):
            self.env.step("MOVE_E")
            self.env.step("MOVE_W")

        self.assertIn(plane_pos, self.env.fire_tiles)
        self.assertEqual(self.env._terrain_at(plane_pos), BURNING)

    def test_tied_nearest_fire_and_water_use_fixed_position_order(self):
        self.clear_fires()
        self.env.agent_pos = (2, 2)
        self.add_fire((1, 2))
        self.add_fire((3, 2))
        self.env.water_sources = {
            (2, 1): 3,
            (2, 3): 3,
        }

        state = self.env.get_state()
        self.assertEqual(state[1], 0)
        self.assertEqual(state[3], 3)

    def test_state_uses_here_and_records_state_features(self):
        self.clear_fires()
        self.env.agent_pos = (2, 2)
        self.add_fire((2, 2), health=100)
        self.env.water_sources = {(2, 2): 3}

        state = self.env.get_state()
        self.assertEqual(len(state), 12)
        self.assertEqual(state[1], HERE)
        self.assertEqual(state[3], HERE)
        self.assertEqual(state[2], 0)
        self.assertEqual(state[4], 0)

    def test_full_state_encodes_distant_fires_and_water_sources(self):
        self.clear_fires()
        self.add_fire((0, 5), health=70, burning_age=6, hit=True)
        self.env.water_sources = {
            (5, 0): 2,
            (5, 5): 1,
        }
        state = self.env.get_full_state()
        self.assertEqual(len(state), 7)
        self.assertIsInstance(state[-1], int)

        self.env._fire_data[(0, 5)].health = 60
        self.assertNotEqual(state, self.env.get_full_state())
        state = self.env.get_full_state()

        self.env.water_sources[(5, 5)] = 0
        self.assertNotEqual(state, self.env.get_full_state())


if __name__ == "__main__":
    unittest.main()
