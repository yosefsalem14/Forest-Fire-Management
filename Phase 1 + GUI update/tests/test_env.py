from collections import deque
import random
import unittest
from unittest.mock import patch

import config
from calibrate import fire_only_calibration
from env import (
    BRIDGE,
    BURNING,
    BURNT,
    EXTINGUISHED,
    FOREST,
    WATER,
    FireTile,
    ForestFireEnv,
)


class ForestFireEnvTests(unittest.TestCase):
    def setUp(self):
        seed = config.DEFAULT_MAP_SEED
        self.env = ForestFireEnv(seed=seed, fixed_layout=True, fixed_fire=True)
        self.env.reset(seed=seed)

    def test_reset_is_hashable_and_has_valid_mask(self):
        state = self.env.get_state()
        hash(state)
        mask = self.env.action_mask()
        self.assertEqual(len(mask), len(config.ACTIONS))
        self.assertTrue(any(mask))
        self.assertEqual(sum(mask), len(self.env.get_valid_actions()))

    def test_fire_never_enters_water_or_bridge(self):
        for pos in self.env.fire_tiles:
            self.assertNotIn(self.env._terrain[pos], (WATER, BRIDGE))

    def test_forest_is_one_fire_reachable_area_and_all_water_is_refillable(self):
        spreadable = {
            pos
            for pos, terrain in self.env._terrain.items()
            if terrain in (FOREST, BURNING)
        }
        reachable = {next(iter(self.env.fire_tiles))}
        queue = deque(reachable)
        while queue:
            pos = queue.popleft()
            for neighbor in self.env._neighbors(pos):
                if neighbor in reachable or self.env._terrain_at(neighbor) not in (
                    FOREST,
                    BURNING,
                ):
                    continue
                reachable.add(neighbor)
                queue.append(neighbor)

        water_tiles = {
            pos
            for pos, terrain in self.env._terrain.items()
            if terrain == WATER
        }
        self.assertEqual(reachable, spreadable)
        self.assertEqual(water_tiles, set(self.env.water_sources))
        self.assertGreater(len(self.env.water_sources), 2)
        self.assertEqual(self.env._terrain_at((2, 2)), BRIDGE)
        self.assertTrue(self.env._bridge_has_three_water_sources((2, 2)))
        self.assertTrue(self.env._bridge_approaches_are_clear((2, 2)))

    def test_bridge_is_enterable_from_both_approaches(self):
        for approach, action in (
            ((1, 2), "MOVE_S"),
            ((3, 2), "MOVE_N"),
        ):
            self.env.agent_pos = approach
            self.assertIn(
                config.ACTION_TO_ID[action],
                self.env.get_valid_actions(),
            )

    def test_map_seed_changes_crossing_and_default_seed_keeps_current_map(self):
        default_layout = (
            tuple(sorted(self.env.water_sources)),
            tuple(
                sorted(
                    pos for pos, terrain in self.env._terrain.items()
                    if terrain == BRIDGE
                )
            ),
        )
        self.env.reset(seed=config.DEFAULT_MAP_SEED + 1)
        changed_layout = (
            tuple(sorted(self.env.water_sources)),
            tuple(
                sorted(
                    pos for pos, terrain in self.env._terrain.items()
                    if terrain == BRIDGE
                )
            ),
        )
        self.assertNotEqual(changed_layout, default_layout)

        self.env.reset(seed=config.DEFAULT_MAP_SEED)
        self.assertEqual(
            tuple(sorted(self.env.water_sources)),
            ((0, 4), (2, 1), (2, 3), (2, 4), (5, 1)),
        )
        self.assertEqual(self.env._terrain_at((2, 2)), BRIDGE)

    def test_reset_supports_a_randomized_forest_start(self):
        start = (4, 4)
        self.env.reset(
            seed=config.DEFAULT_MAP_SEED,
            fire_seed=123,
            agent_start=start,
        )

        self.assertEqual(self.env.agent_pos, start)
        self.assertNotEqual(next(iter(self.env.fire_tiles)), start)
        self.assertEqual(self.env._terrain_at(start), FOREST)
        self.assertTrue(self.env.get_valid_actions())

    def test_reset_rejects_non_forest_agent_start(self):
        with self.assertRaisesRegex(ValueError, "Agent start must be a forest tile"):
            self.env.reset(
                seed=config.DEFAULT_MAP_SEED,
                fire_seed=123,
                agent_start=(2, 2),
            )

    def test_reset_rejects_agent_start_at_fixed_fire(self):
        fixed_fire_env = ForestFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=True,
            fixed_fire=True,
        )
        with self.assertRaisesRegex(
            ValueError,
            "Fixed fire position cannot equal agent start",
        ):
            fixed_fire_env.reset(
                seed=config.DEFAULT_MAP_SEED,
                agent_start=config.FIXED_FIRE_POSITION,
            )

    def test_seeded_maps_have_more_than_two_sources_and_valid_bridges(self):
        for seed in range(100, 120):
            env = ForestFireEnv(seed=seed, fixed_fire=True)
            env.reset(seed=seed)
            self.assertGreaterEqual(len(env.water_sources), 3)
            self.assertLessEqual(len(env.water_sources), 6)

            bridges = [
                pos
                for pos, terrain in env._terrain.items()
                if terrain == BRIDGE
            ]
            self.assertLessEqual(len(bridges), 1)
            if bridges:
                self.assertTrue(env._bridge_has_three_water_sources(bridges[0]))
                self.assertTrue(env._bridge_approaches_are_clear(bridges[0]))
            else:
                self.assertFalse(
                    env._has_three_connected_water_tiles(env.water_sources)
                )

    def test_eight_by_eight_randomized_map_and_start(self):
        env = ForestFireEnv(seed=5000, fixed_layout=False, size=8)
        env.reset(seed=5000, fire_seed=1500)
        start = env.get_valid_agent_starts()[0]
        env.reset(seed=5000, fire_seed=1500, agent_start=start)

        self.assertEqual(env.size, 8)
        self.assertEqual(len(env._terrain), 64)
        self.assertEqual(env.agent_pos, start)
        self.assertIn(len(env.water_sources), range(8, 13))
        bridges = [
            pos
            for pos, terrain in env._terrain.items()
            if terrain == BRIDGE
        ]
        self.assertLessEqual(len(bridges), 1)
        if bridges:
            self.assertTrue(env._bridge_has_three_water_sources(bridges[0]))
            self.assertTrue(env._bridge_approaches_are_clear(bridges[0]))
        fire_pos = next(iter(env.fire_tiles))
        self.assertNotEqual(fire_pos, env.agent_pos)
        self.assertNotIn(fire_pos, env.water_sources)
        self.assertEqual(env._terrain_at(fire_pos), BURNING)
        self.assertTrue(env.get_valid_actions())

    def test_eight_by_eight_random_seed_does_not_use_fixed_six_by_six_map(self):
        env = ForestFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=False,
            size=8,
        )
        env.reset(seed=config.DEFAULT_MAP_SEED, fire_seed=1500)

        self.assertIn(len(env.water_sources), range(8, 13))
        self.assertNotEqual(
            set(env.water_sources),
            {(2, 1), (2, 3), (2, 4), (0, 4), (5, 1)},
        )

    def test_eight_by_eight_seed_pool_has_valid_random_water_bridges_and_fires(self):
        layouts = set()
        bridge_count = 0
        fire_positions = set()
        for map_seed in range(5000, 5020):
            env = ForestFireEnv(
                seed=map_seed,
                fixed_layout=False,
                size=8,
            )
            env.reset(seed=map_seed, fire_seed=1500)
            bridge_positions = tuple(
                sorted(
                    pos
                    for pos, terrain in env._terrain.items()
                    if terrain == BRIDGE
                )
            )
            layouts.add(
                (tuple(sorted(env.water_sources)), bridge_positions)
            )
            self.assertIn(len(env.water_sources), range(8, 13))
            self.assertLessEqual(len(bridge_positions), 1)
            if bridge_positions:
                bridge_count += 1
                self.assertTrue(
                    env._bridge_has_three_water_sources(bridge_positions[0])
                )
                self.assertTrue(
                    env._bridge_approaches_are_clear(bridge_positions[0])
                )

            for fire_seed in (1500, 1501):
                env.reset(seed=map_seed, fire_seed=fire_seed)
                fire_pos = next(iter(env.fire_tiles))
                self.assertNotEqual(fire_pos, env.agent_pos)
                self.assertNotIn(fire_pos, env.water_sources)
                self.assertNotIn(fire_pos, bridge_positions)
                self.assertTrue(env.in_bounds(fire_pos))
                fire_positions.add((map_seed, fire_pos))

        self.assertEqual(len(layouts), 20)
        self.assertGreater(bridge_count, 0)
        self.assertLess(bridge_count, 20)
        self.assertGreater(len(fire_positions), 20)

    def test_grid_size_must_be_at_least_six(self):
        with self.assertRaisesRegex(ValueError, "at least 6"):
            ForestFireEnv(size=5)

    def test_agent_cannot_enter_fire_or_water(self):
        valid = set(self.env.get_valid_actions())
        for action_id in valid:
            name = config.ACTIONS[action_id]
            if name not in config.MOVE_DELTAS:
                continue
            row_delta, col_delta = config.MOVE_DELTAS[name]
            target = (
                self.env.agent_pos[0] + row_delta,
                self.env.agent_pos[1] + col_delta,
            )
            self.assertNotIn(self.env._terrain.get(target), (WATER, BURNING))

    def test_tile_under_agent_cannot_ignite(self):
        for _ in range(20):
            if self.env.done:
                break
            valid = self.env.get_valid_actions()
            action = valid[0]
            if config.ACTIONS[action].startswith("MOVE_"):
                carrying = self.env.bucket_units > 0
                name = config.ACTIONS[action]
            _, _, done, _ = self.env.step(action)
            self.assertNotIn(self.env.agent_pos, self.env.fire_tiles)

    def test_bucket_capacity_and_empty_source(self):
        self.env.agent_pos = (2, 0)
        self.env.bucket_units = config.BUCKET_CAPACITY_UNITS
        mask = self.env.action_mask()
        self.assertEqual(mask[config.ACTION_TO_ID["FILL"]], 0)
        self.env.bucket_units = 0
        for pos in self.env.water_sources:
            self.env.water_sources[pos] = 0
        mask = self.env.action_mask()
        self.assertEqual(mask[config.ACTION_TO_ID["FILL"]], 0)

    def test_fill_works_when_adjacent_to_available_source(self):
        self.env.agent_pos = (2, 0)
        source_pos = (2, 1)

        self.assertIn(config.ACTION_TO_ID["FILL"], self.env.get_valid_actions())
        self.env.step("FILL")

        self.assertEqual(self.env.bucket_units, config.BUCKET_CAPACITY_UNITS)
        self.assertEqual(
            self.env.water_sources[source_pos],
            config.WATER_SOURCE_INITIAL_UNITS - config.BUCKET_CAPACITY_UNITS,
        )

    def test_young_fire_is_extinguished_with_one_water_unit(self):
        fire_pos = (5, 5)
        self.env.agent_pos = (4, 5)
        self.env.bucket_units = 1
        self.env._fire_data[fire_pos].health = 90

        self.env.step("DROP_S")

        self.assertNotIn(fire_pos, self.env.fire_tiles)
        self.assertEqual(self.env._terrain[fire_pos], EXTINGUISHED)
        self.assertEqual(self.env._fire_data[fire_pos].health, 90)
        self.assertEqual(self.env.bucket_units, 0)

    def test_mature_fire_needs_two_water_units_to_extinguish(self):
        fire_pos = (5, 5)
        self.env.agent_pos = (4, 5)
        self.env.bucket_units = 2
        self.env._fire_data[fire_pos].health = 50

        self.env.step("DROP_S")

        self.assertIn(fire_pos, self.env.fire_tiles)
        self.assertTrue(self.env._fire_data[fire_pos].hit)
        self.assertEqual(self.env.get_state()[6], config.YOUNG_FIRE_WATER_UNITS)
        self.assertEqual(self.env._fire_data[fire_pos].health, 40)

        self.env.step("DROP_S")

        self.assertNotIn(fire_pos, self.env.fire_tiles)
        self.assertEqual(self.env._terrain[fire_pos], EXTINGUISHED)
        self.assertEqual(self.env._fire_data[fire_pos].health, 40)
        self.assertEqual(self.env.bucket_units, 0)

    def test_carrying_moves_advance_one_and_a_half_fire_ticks(self):
        fire = self.env._fire_data[(5, 5)]
        fire.health = 70
        self.env.bucket_units = 1

        first_state, _, _, _ = self.env.step("MOVE_E")
        self.assertEqual(fire.health, 55)
        self.assertEqual(first_state[-1], 1)

        second_state, _, _, _ = self.env.step("MOVE_S")
        self.assertEqual(fire.health, 40)
        self.assertEqual(second_state[-1], 0)
        self.assertEqual(fire.burning_age, 3)

    def test_two_carrying_moves_run_three_spread_attempts(self):
        fire = self.env._fire_data[(5, 5)]
        fire.health = 70
        fire.burning_age = config.FIRE_NEW_TICK_GRACE
        self.env.bucket_units = 1

        with patch.object(
            self.env,
            "_advance_fire_spread_one_tick",
            wraps=self.env._advance_fire_spread_one_tick,
        ) as spread_tick:
            with patch.object(self.env.rng, "random", return_value=0.0):
                self.env.step("MOVE_E")
                self.env.step("MOVE_S")

        self.assertEqual(spread_tick.call_count, 3)
        self.assertGreater(len(self.env.fire_tiles), 1)
        self.assertEqual(fire.burning_age, 7)

    def test_fire_spawns_again_on_reset_while_seeded_map_stays_fixed(self):
        env = ForestFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=True,
            fixed_fire=False,
        )
        env.fire_rng = random.Random(config.DEFAULT_MAP_SEED)
        env.reset(seed=config.DEFAULT_MAP_SEED)
        first_map = tuple(sorted(env.water_sources))
        first_fire = next(iter(env.fire_tiles))

        env.reset()

        self.assertEqual(tuple(sorted(env.water_sources)), first_map)
        self.assertNotEqual(next(iter(env.fire_tiles)), first_fire)

    def test_seed_reset_reproduces_fire_and_rewards(self):
        env = ForestFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=True,
            fixed_fire=False,
        )
        first_state = env.reset(seed=7)
        first_fire = next(iter(env.fire_tiles))
        actions = []
        first_rewards = []
        for _ in range(5):
            action = env.get_valid_actions()[0]
            actions.append(action)
            _, reward, done, _ = env.step(action)
            first_rewards.append(reward)
            if done:
                break

        second_state = env.reset(seed=7)
        self.assertEqual(next(iter(env.fire_tiles)), first_fire)
        self.assertEqual(second_state, first_state)

        second_rewards = []
        for action in actions:
            _, reward, _, _ = env.step(action)
            second_rewards.append(reward)

        self.assertEqual(second_rewards, first_rewards)

    def test_snapshot_restore_replays_next_reward(self):
        env = ForestFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=True,
            fixed_fire=False,
        )
        env.reset(seed=7)
        snapshot = env.snapshot()
        state_before = env.get_state()
        action = env.get_valid_actions()[0]

        for _ in range(3):
            env.step(env.get_valid_actions()[0])
        env.restore(snapshot)

        self.assertEqual(env.get_state(), state_before)
        _, restored_reward, _, _ = env.step(action)

        env.reset(seed=7)
        _, expected_reward, _, _ = env.step(action)
        self.assertEqual(restored_reward, expected_reward)

    def test_fire_seed_reproduces_fire_start_and_spread_rng(self):
        env = ForestFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=True,
            fixed_fire=False,
        )
        first_state = env.reset(
            seed=config.DEFAULT_MAP_SEED,
            fire_seed=31415,
        )
        first_fire = next(iter(env.fire_tiles))
        first_spread_value = env.rng.random()

        second_state = env.reset(
            seed=config.DEFAULT_MAP_SEED,
            fire_seed=31415,
        )

        self.assertEqual(next(iter(env.fire_tiles)), first_fire)
        self.assertEqual(second_state, first_state)
        self.assertEqual(env.rng.random(), first_spread_value)

    def test_spread_draws_are_independent_of_agent_position(self):
        environments = []
        for agent_pos in ((3, 4), (0, 0)):
            env = ForestFireEnv(
                seed=config.DEFAULT_MAP_SEED,
                fixed_layout=True,
                fixed_fire=True,
            )
            env.reset(seed=config.DEFAULT_MAP_SEED, fire_seed=77)
            old_fire = config.FIXED_FIRE_POSITION
            env._terrain[old_fire] = FOREST
            del env._fire_data[old_fire]
            source = (3, 3)
            env.fire_tiles = {source}
            env._terrain[source] = BURNING
            env._fire_data[source] = FireTile(
                health=25,
                burning_age=config.FIRE_NEW_TICK_GRACE,
            )
            env.agent_pos = agent_pos
            environments.append(env)

        for env in environments:
            env._advance_fire_spread_one_tick()

        self.assertEqual(
            environments[0].rng.getstate(),
            environments[1].rng.getstate(),
        )
        for pos in ((4, 3), (3, 2)):
            self.assertEqual(
                pos in environments[0].fire_tiles,
                pos in environments[1].fire_tiles,
            )

    def test_movement_only_actions_never_extinguish_fire(self):
        env = ForestFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=True,
            fixed_fire=False,
        )
        env.reset(seed=config.DEFAULT_MAP_SEED, fire_seed=123)
        rng = random.Random(123)

        for _ in range(100):
            if env.done:
                break
            movement_actions = [
                action
                for action in env.get_valid_actions()
                if config.ACTIONS[action].startswith("MOVE_")
            ]
            if not movement_actions:
                break

            previous_fires = set(env.fire_tiles)
            env.step(rng.choice(movement_actions))

            for pos in previous_fires - env.fire_tiles:
                self.assertEqual(env._terrain_at(pos), BURNT)
            self.assertNotIn(EXTINGUISHED, env._terrain.values())

    def test_full_fire_observation_is_default(self):
        self.assertFalse(config.FIRE_HIDDEN)
        state = self.env.get_state()
        nearest_fire = self.env._nearest_fire()
        self.assertEqual(state[1], self.env._direction_to(nearest_fire))
        self.assertEqual(
            state[2],
            self.env._distance_bucket(
                self.env._shortest_distance(self.env.agent_pos, nearest_fire)
            ),
        )
        self.assertGreater(state[6], 0)

    def test_direction_uses_first_move_of_shortest_walkable_path(self):
        self.env.agent_pos = (1, 1)
        target = (1, 3)
        self.env._terrain[(0, 1)] = WATER
        self.env._terrain[(1, 0)] = WATER
        self.env._terrain[(1, 2)] = WATER
        self.env._terrain[(2, 1)] = FOREST
        self.env._terrain[(2, 2)] = FOREST
        self.env._terrain[(2, 3)] = FOREST
        self.env._terrain[target] = FOREST

        self.assertEqual(self.env._direction_to(target), 2)

    def test_source_level_gives_empty_its_own_level(self):
        source = (0, 0)
        self.env.agent_pos = (0, 1)
        self.env.water_sources = {source: 0}
        self.env._terrain[source] = WATER

        expected_levels = ((0, 0), (1, 1), (3, 2), (6, 3), (9, 3))
        for units, level in expected_levels:
            self.env.water_sources[source] = units
            self.assertEqual(self.env.get_state()[5], level)

    def test_settled_water_supply_is_one_bucket_per_source(self):
        self.assertEqual(config.WATER_SOURCE_INITIAL_UNITS, 3)
        self.assertEqual(config.BUCKET_CAPACITY_UNITS, 3)
        self.assertEqual(
            len(self.env.water_sources)
            * config.WATER_SOURCE_INITIAL_UNITS,
            15,
        )

    def test_nearest_source_ignores_empty_sources(self):
        empty_source = (1, 1)
        full_source = (5, 5)
        self.env.agent_pos = (3, 3)
        self.env.water_sources = {
            empty_source: 0,
            full_source: 3,
        }
        state = self.env.get_state()
        self.assertEqual(state[3], self.env._direction_to(full_source))
        self.assertEqual(
            state[4],
            self.env._distance_bucket(
                self.env._shortest_distance(self.env.agent_pos, full_source)
            ),
        )

    def test_hidden_fire_state_only_reports_fires_in_local_view(self):
        with patch.object(config, "FIRE_HIDDEN", True):
            state = self.env.get_state()
            self.assertEqual(state[1:3], (4, 5))
            self.assertEqual(state[6], 0)

            self.env.agent_pos = (4, 5)
            visible_state = self.env.get_state()
            self.assertIn(3, visible_state[7])
            self.assertEqual(visible_state[1], 2)
            self.assertEqual(visible_state[2], 1)

    def test_hidden_fire_state_ignores_unreachable_visible_fire(self):
        reachable_fire = (5, 5)
        unreachable_fire = (3, 3)
        self.env.agent_pos = (4, 4)
        self.env.fire_tiles.add(unreachable_fire)
        self.env._terrain[unreachable_fire] = BURNING
        self.env._fire_data[unreachable_fire] = self.env._fire_data[reachable_fire]

        real_bfs_info = self.env._bfs_info

        def bfs_without_unreachable_fire():
            info = real_bfs_info()
            info.pop(unreachable_fire, None)
            return info

        with patch.object(config, "FIRE_HIDDEN", True):
            with patch.object(
                self.env,
                "_bfs_info",
                side_effect=bfs_without_unreachable_fire,
            ):
                state = self.env.get_state()

        self.assertIn(3, state[7])
        # the reachable fire is 2 steps away (distance bucket 2), first move east
        self.assertEqual(state[1:3], (1, 2))

    def test_fire_only_episode_ends(self):
        self.env = ForestFireEnv(seed=123, fixed_layout=True, fixed_fire=True)
        self.env.reset(seed=123)
        actions = 0
        while not self.env.done:
            valid = self.env.get_valid_actions()
            wait_id = config.ACTION_TO_ID["WAIT"]
            action = wait_id if wait_id in valid else valid[0]
            _, _, done, _ = self.env.step(action)
            actions += 1
            self.assertLessEqual(actions, 10 * sum(
                terrain in (FOREST, BURNING, BURNT, EXTINGUISHED)
                for terrain in self.env._terrain.values()
            ))

    def test_fire_only_calibration_does_not_take_agent_actions(self):
        with patch.object(
            ForestFireEnv,
            "step",
            side_effect=AssertionError("fire-only calibration called step"),
        ):
            result = fire_only_calibration(episodes=3)

        self.assertEqual(result["episodes"], 3)
        self.assertGreaterEqual(result["mean_forest_burned_fraction"], 0)
        self.assertLessEqual(result["mean_forest_burned_fraction"], 1)

    def test_fire_gets_final_spread_attempt_before_burning_out(self):
        burning_pos = (5, 5)
        neighbor_pos = (4, 5)
        fire = self.env._fire_data[burning_pos]
        fire.health = 5
        fire.burning_age = config.FIRE_NEW_TICK_GRACE

        with patch.object(self.env.rng, "random", return_value=0.0):
            self.env._advance_fire_subtick()
            self.env._advance_fire_subtick()
            self.assertEqual(fire.health, 0)
            self.assertIn(burning_pos, self.env.fire_tiles)

            self.env._advance_fire_spread_one_tick()

        self.assertNotIn(burning_pos, self.env.fire_tiles)
        self.assertEqual(self.env._terrain_at(burning_pos), BURNT)
        self.assertIn(neighbor_pos, self.env.fire_tiles)
        self.assertEqual(self.env._terrain_at(neighbor_pos), BURNING)

    def test_zero_health_fire_cannot_be_a_drop_target_during_half_tick(self):
        burning_pos = (5, 5)
        fire = self.env._fire_data[burning_pos]
        fire.health = 15
        self.env.agent_pos = (4, 4)
        self.env.bucket_units = 1

        self.env.step("MOVE_S")

        self.assertEqual(fire.health, 0)
        self.assertIn(burning_pos, self.env.fire_tiles)
        self.assertEqual(self.env._fire_tick_remainder, 1)
        self.assertNotIn(
            config.ACTION_TO_ID["DROP_E"],
            self.env.get_valid_actions(),
        )
        with self.assertRaises(ValueError):
            self.env.step("DROP_E")
        self.assertEqual(self.env.bucket_units, 1)

    def test_low_health_extinguished_tile_can_reignite_with_remaining_health(self):
        burning_pos = (5, 5)
        extinguished_pos = (4, 5)
        parent_fire = self.env._fire_data[burning_pos]
        parent_fire.health = 25
        parent_fire.burning_age = config.FIRE_NEW_TICK_GRACE

        extinguished_fire = FireTile(health=35, burning_age=2, hit=True)
        self.env._fire_data[extinguished_pos] = extinguished_fire
        self.env._terrain[extinguished_pos] = BURNING
        self.env.fire_tiles.add(extinguished_pos)
        self.env._extinguish(extinguished_pos)
        with patch.object(self.env.rng, "random", return_value=0.0):
            self.env._advance_fire_spread_one_tick()

        self.assertIn(extinguished_pos, self.env.fire_tiles)
        self.assertEqual(self.env._terrain[extinguished_pos], BURNING)
        self.assertEqual(self.env._fire_data[extinguished_pos].health, 35)
        self.assertEqual(self.env._fire_data[extinguished_pos].burning_age, 0)
        self.assertFalse(self.env._fire_data[extinguished_pos].hit)
        healthy_pos = (5, 4)
        self.assertIn(healthy_pos, self.env.fire_tiles)
        self.assertEqual(
            self.env._fire_data[healthy_pos].health,
            config.INITIAL_FOREST_HEALTH,
        )


if __name__ == "__main__":
    unittest.main()
