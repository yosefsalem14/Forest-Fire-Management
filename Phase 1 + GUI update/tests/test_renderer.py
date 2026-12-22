import types
import random
import os
import tempfile
import unittest
from unittest.mock import patch

import config
from agents import TabularAgent
from env import ForestFireEnv
from plane_agent import PlaneTabularAgent
from plane_env import PLANE_ACTION_TO_ID, PLANE_ACTIONS, PlaneFireEnv
from renderer import (
    BRIDGE_COLOR,
    HEALTHY_FOREST_COLOR,
    TILE_SIZE,
    GRID_PADDING,
    GridRenderer,
    WATER_COLOR,
    action_for_click,
    action_for_key,
    auto_action,
    episode_summary,
    fire_stage,
    flame_color,
    forest_color,
    health_bar_color,
    plane_state_summary,
    action_names,
    tile_color,
    tile_from_click,
    water_units_needed,
)
from state import small_state


def make_env(fire_seed=1):
    seed = config.DEFAULT_MAP_SEED
    env = ForestFireEnv(seed=seed, fixed_layout=True, fixed_fire=True)
    env.reset(seed=seed, fire_seed=fire_seed)
    return env


def advance_fire_ticks(env, count):
    for _ in range(count):
        env.step(env.get_valid_actions()[0])


class ForestGridRendererTests(unittest.TestCase):
    def setUp(self):
        self.env = make_env()

    def test_forest_shade_darkens_with_health(self):
        healthy = forest_color(100)
        damaged = forest_color(50)
        destroyed = forest_color(0)

        self.assertEqual(healthy, HEALTHY_FOREST_COLOR)
        self.assertEqual(destroyed, "#000000")
        self.assertTrue(all(
            int(damaged[index:index + 2], 16)
            < int(healthy[index:index + 2], 16)
            for index in (1, 3, 5)
        ))

    def test_terrain_colors_and_damaged_tree_health(self):
        self.assertEqual(tile_color(self.env, (0, 0)), HEALTHY_FOREST_COLOR)
        self.assertEqual(tile_color(self.env, (2, 1)), WATER_COLOR)
        self.assertEqual(tile_color(self.env, (2, 2)), BRIDGE_COLOR)

        fire_pos = next(iter(self.env.fire_tiles))
        advance_fire_ticks(self.env, 5)
        self.assertEqual(tile_color(self.env, fire_pos), forest_color(50))


class PureHelperTests(unittest.TestCase):
    def test_plane_default_q_file_matches_grid_and_movement_speed(self):
        renderer = object.__new__(GridRenderer)
        expected = {
            (6, 0.5): (
                "phase8_plane_6x6_30k_m05",
                "plane_n5_a0.1_m0.5_seed0_q.json",
            ),
            (6, 1.0): (
                "phase8_plane_6x6_60k_m1",
                "plane_n5_a0.1_m1_seed1_q.json",
            ),
            (8, 0.5): (
                "phase8_plane_8x8_60k_20maps_m05",
                "plane_n5_a0.1_m0.5_seed0_q.json",
            ),
            (8, 1.0): (
                "phase8_plane_8x8_120k_20maps_m1",
                "plane_n5_a0.1_m1_seed2_q.json",
            ),
        }
        for (size, tick_cost), path_parts in expected.items():
            with self.subTest(size=size, tick_cost=tick_cost):
                renderer.env = PlaneFireEnv(
                    size=size,
                    movement_tick_cost=tick_cost,
                )
                self.assertEqual(
                    os.path.normcase(renderer._default_q_file()),
                    os.path.normcase(os.path.join(
                        os.path.dirname(os.path.dirname(__file__)),
                        "results",
                        *path_parts,
                    )),
                )

    def test_auto_action_uses_trained_agent(self):
        env = make_env()
        agent = TabularAgent(
            algorithm="n_step_sarsa",
            seed=0,
        )
        state = small_state(env)
        action = env.get_valid_actions()[0]
        agent.values(state)[action] = 10.0

        self.assertEqual(
            auto_action(env, agent, random.Random(0)),
            action,
        )

    def test_auto_action_breaks_repeated_local_position_cycle(self):
        env = make_env()
        agent = TabularAgent(
            algorithm="n_step_sarsa",
            seed=0,
        )
        with patch.object(config, "VIEW_MODE", "local_no_window"):
            state = small_state(env)
            valid_actions = env.get_valid_actions()
            values = agent.values(state)
            for action in valid_actions:
                values[action] = -1.0
            values[config.ACTION_TO_ID["MOVE_E"]] = 10.0

            action = auto_action(
                env,
                agent,
                random.Random(0),
                recent_positions=[
                    (0, 0),
                    (0, 1),
                    (0, 0),
                    (0, 1),
                    (0, 0),
                ],
            )

        self.assertIn(action, valid_actions)
        self.assertNotEqual(action, config.ACTION_TO_ID["MOVE_E"])

    def test_plane_auto_action_supports_random_rule_and_tabular_policies(self):
        env = PlaneFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=True,
            fixed_fire=True,
            movement_tick_cost=1.0,
        )
        env.reset(seed=config.DEFAULT_MAP_SEED)
        valid = env.get_valid_actions()

        self.assertIn(
            auto_action(env, None, random.Random(0), policy="random"),
            valid,
        )
        self.assertIn(
            auto_action(env, None, random.Random(0), policy="rule"),
            valid,
        )

        agent = PlaneTabularAgent(
            algorithm="n_step_sarsa",
            epsilon=0.0,
            seed=0,
            observation_mode="full_map",
        )
        chosen = valid[-1]
        agent.values(agent.state_for(env))[chosen] = 10.0
        self.assertEqual(
            auto_action(env, agent, random.Random(0)),
            chosen,
        )

    def test_plane_controls_and_state_summary_cover_plane_actions(self):
        env = PlaneFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=True,
            fixed_fire=True,
            movement_tick_cost=1.0,
        )
        env.reset(seed=config.DEFAULT_MAP_SEED)
        self.assertEqual(action_names(env), PLANE_ACTIONS)
        self.assertEqual(action_for_key("space", plane=True), "DROP")
        self.assertEqual(action_for_key("x", plane=True), "WAIT")
        self.assertEqual(action_for_key("d", plane=True), "MOVE_E")

        env.agent_pos = (5, 4)
        env.bucket_units = 3
        self.assertEqual(
            action_for_click(env, env.agent_pos),
            PLANE_ACTION_TO_ID["DROP"],
        )
        self.assertEqual(
            action_for_click(env, (5, 3)),
            PLANE_ACTION_TO_ID["MOVE_W"],
        )

        summary = plane_state_summary(env.get_state())
        self.assertIn("tank 3/6", summary)
        self.assertIn("plus", summary)
        self.assertIn("half-tick 0", summary)

    def test_flame_and_health_bar_colors(self):
        self.assertEqual(flame_color(0), "#FBBF24")
        self.assertEqual(flame_color(100), "#DC2626")
        self.assertEqual(flame_color(500), flame_color(100))
        self.assertEqual(health_bar_color(1.0), "#22C55E")
        self.assertEqual(health_bar_color(0.5), "#F59E0B")
        self.assertEqual(health_bar_color(0.1), "#EF4444")

    def test_fire_stage_and_water_needed(self):
        env = make_env()
        pos = next(iter(env.fire_tiles))
        self.assertEqual(fire_stage(env, pos), "young")
        self.assertEqual(water_units_needed("young"), 1)

        advance_fire_ticks(env, 5)
        self.assertEqual(fire_stage(env, pos), "mature")
        self.assertEqual(water_units_needed("mature"), 2)

        env.agent_pos = (pos[0], pos[1] - 1)
        env.bucket_units = 1
        env.step(config.ACTION_TO_ID["DROP_E"])
        self.assertEqual(fire_stage(env, pos), "hit")
        self.assertEqual(water_units_needed("hit"), 1)

        self.assertEqual(water_units_needed("embers"), 0)
        self.assertIsNone(fire_stage(env, (0, 0)))

    def test_key_mapping(self):
        self.assertEqual(action_for_key("Up"), "MOVE_N")
        self.assertEqual(action_for_key("a"), "MOVE_W")
        self.assertEqual(action_for_key("D"), "MOVE_E")
        self.assertEqual(action_for_key("Up", shift=True), "DROP_N")
        self.assertEqual(action_for_key("j"), "DROP_W")
        self.assertEqual(action_for_key("f"), "FILL")
        self.assertEqual(action_for_key("space"), "WAIT")
        self.assertIsNone(action_for_key("q"))
        for key in ("Up", "w", "i", "f", "space"):
            self.assertIn(action_for_key(key), config.ACTION_TO_ID)

    def test_tile_from_click(self):
        middle = GRID_PADDING + TILE_SIZE // 2
        self.assertEqual(tile_from_click(middle, middle, 6), (0, 0))
        far = GRID_PADDING + 5 * TILE_SIZE + 5
        self.assertEqual(tile_from_click(far, middle, 6), (0, 5))
        self.assertIsNone(tile_from_click(2, 2, 6))
        self.assertIsNone(tile_from_click(GRID_PADDING + 6 * TILE_SIZE + 1, middle, 6))

    def test_click_maps_to_drop_move_and_fill(self):
        env = make_env()
        fire = next(iter(env.fire_tiles))
        # Park the agent next to the fire, holding water.
        env.agent_pos = (fire[0], fire[1] - 1) if fire[1] > 0 else (fire[0], fire[1] + 1)
        env.bucket_units = 1
        drop = action_for_click(env, fire)
        self.assertIn(drop, range(5, 9))
        self.assertIsNone(action_for_click(env, (fire[0], fire[1] + 5)))
        self.assertIsNone(action_for_click(env, None))

        # Walkable neighbour -> move.
        env.bucket_units = 0
        row, col = env.agent_pos
        for name, (dr, dc) in config.MOVE_DELTAS.items():
            target = (row + dr, col + dc)
            if config.ACTION_TO_ID[name] in env.get_valid_actions():
                self.assertEqual(action_for_click(env, target), config.ACTION_TO_ID[name])
                break

        # Source next to the agent -> fill.
        source = next(iter(env.water_sources))
        env.agent_pos = next(
            (source[0] + dr, source[1] + dc)
            for dr, dc in config.MOVE_DELTAS.values()
            if env.in_bounds((source[0] + dr, source[1] + dc))
            and env.terrain_at((source[0] + dr, source[1] + dc)) in ("FOREST", "BRIDGE")
            and (source[0] + dr, source[1] + dc) not in env.fire_tiles
        )
        self.assertEqual(action_for_click(env, source), config.ACTION_TO_ID["FILL"])

    def test_episode_summary(self):
        env = make_env()
        summary = episode_summary(env, 12.5)
        self.assertEqual(summary["return"], 12.5)
        self.assertAlmostEqual(
            summary["saved_fraction"],
            env.health_left() / env.starting_forest_health,
        )
        self.assertEqual(summary["actions"], 0)


class WindowTests(unittest.TestCase):
    """Drives the real window; skipped where Tk or a display is missing."""

    def setUp(self):
        try:
            from renderer import GridRenderer

            self.env = ForestFireEnv(
                seed=config.DEFAULT_MAP_SEED, fixed_layout=True, fixed_fire=False
            )
            self.gui = GridRenderer(self.env)
        except Exception as error:  # ImportError or tkinter.TclError
            self.skipTest("Tk window unavailable: {}".format(error))
        self.gui.fire_seed_value.set("5")
        self.gui.reset_episode()

    def tearDown(self):
        if hasattr(self, "gui"):
            self.gui.root.destroy()

    def snapshot(self):
        env = self.env
        return (env.agent_pos, env.bucket_units, frozenset(env.fire_tiles),
                env.actions_taken, env.get_state())

    def test_keyboard_and_buttons_only_take_valid_actions(self):
        before = self.snapshot()
        invalid = next(
            a for a in range(len(config.ACTIONS))
            if a not in self.env.get_valid_actions()
        )
        self.gui.take_action(invalid)  # ignored, no exception
        self.assertEqual(self.snapshot(), before)

        valid = self.env.get_valid_actions()[0]
        self.gui.take_action(valid)
        self.assertEqual(self.env.actions_taken, 1)

    def test_trained_map_seed_option_uses_the_model_map(self):
        trained_seed = config.TRAINED_MAP_SEEDS[0]
        trained_option = "Trained {}".format(trained_seed)
        self.assertIn(trained_option, self.gui.seed_mode_box["values"])

        self.gui.seed_mode.set(trained_option)
        self.gui.seed_value.set("9999")
        self.gui.update_seed_controls()
        self.gui.reset_episode()

        self.assertEqual(self.env.map_seed, trained_seed)
        self.assertEqual(
            self.gui.seed_value.get(),
            str(trained_seed),
        )

    def test_key_press_moves_the_firefighter(self):
        event = types.SimpleNamespace(keysym="", state=0)
        for key, name in (("w", "MOVE_N"), ("d", "MOVE_E"), ("s", "MOVE_S"), ("a", "MOVE_W")):
            if config.ACTION_TO_ID[name] in self.env.get_valid_actions():
                before = self.env.agent_pos
                event.keysym = key
                self.gui.on_key(event)
                self.assertNotEqual(self.env.agent_pos, before)
                return
        self.fail("no valid move found")

    def test_undo_restores_state_and_random_stream(self):
        start = self.snapshot()
        action = self.env.get_valid_actions()[0]
        self.gui.take_action(action)
        reward_first = self.gui.total_reward
        self.gui.undo()
        self.assertEqual(self.snapshot(), start)
        self.assertEqual(self.gui.total_reward, 0.0)
        self.gui.take_action(action)
        self.assertEqual(self.gui.total_reward, reward_first)

    def test_restart_same_replays_the_episode(self):
        start = self.snapshot()
        for _ in range(4):
            self.gui.take_action(self.env.get_valid_actions()[0])
        self.gui.reset_episode(replay=True)
        self.assertEqual(self.snapshot(), start)
        self.assertEqual(self.gui.history, [])

    def test_vehicle_switch_exposes_plane_controls_and_policies(self):
        self.assertEqual(self.gui.movement_tick_cost.get(), "1.0")
        self.gui.vehicle_mode.set("Plane")
        self.gui.on_vehicle_changed()

        self.assertIsInstance(self.gui.env, PlaneFireEnv)
        self.assertEqual(
            self.gui.policy_combo["values"],
            (
                "Random",
                "Rule policy (full-map vision)",
                "Plane SARSA agent",
            ),
        )
        self.assertEqual(
            self.gui.policy.get(),
            "Rule policy (full-map vision)",
        )
        self.assertIn("full-map vision", self.gui.policy_status.get())
        self.assertEqual(
            self.gui.movement_tick_cost.get(),
            "0.5",
        )
        self.assertEqual(
            self.gui._action_id_for_name("DROP"),
            PLANE_ACTION_TO_ID["DROP"],
        )
        plane_agent = PlaneTabularAgent(
            algorithm="n_step_sarsa",
            epsilon=0.0,
            seed=0,
            grid_size=self.gui.env.size,
            movement_tick_cost=0.5,
        )
        state = self.gui.env.get_state()
        plane_agent.values(state)[self.gui.env.get_valid_actions()[0]] = 1.0
        with tempfile.TemporaryDirectory() as temporary_directory:
            q_path = os.path.join(temporary_directory, "plane_q.json")
            plane_agent.save(q_path)
            self.gui.q_file.set(q_path)
            self.gui.policy.set("Plane SARSA agent")
            self.assertIsInstance(self.gui._policy_agent, PlaneTabularAgent)
            self.assertIn("plane_q.json loaded", self.gui.policy_status.get())
            self.assertIn("summary observations", self.gui.policy_status.get())

        plane_start = self.gui.env.agent_pos
        self.gui.take_action_by_name("MOVE_E")
        self.assertEqual(self.gui.total_ticks, 0.5)
        self.gui.undo()
        self.assertEqual(self.gui.env.agent_pos, plane_start)
        self.assertEqual(self.gui.total_ticks, 0.0)
        self.assertEqual(self.gui.env.action_counts["MOVE_E"], 0)

    def test_plane_speed_change_switches_default_q_table(self):
        self.gui.vehicle_mode.set("Plane")
        self.gui.on_vehicle_changed()

        with (
            patch.object(self.gui, "load_q_file") as load_q_file,
            patch.object(self.gui, "_cancel_auto"),
            patch.object(self.gui, "reset_episode"),
        ):
            self.gui.policy.set("Plane SARSA agent")
            self.gui.q_file.set(self.gui._default_q_file())
            self.gui._policy_agent = types.SimpleNamespace(
                movement_tick_cost=0.5
            )
            load_q_file.reset_mock()
            self.gui.movement_tick_cost.set("1.0")
            self.gui.on_movement_tick_changed()

        self.assertIn("phase8_plane_6x6_60k_m1", self.gui.q_file.get())
        load_q_file.assert_called_once()

        self.gui.vehicle_mode.set("Firefighter")
        self.gui.on_vehicle_changed()
        self.assertIsInstance(self.gui.env, ForestFireEnv)
        self.assertEqual(self.gui.movement_tick_cost.get(), "1.0")
        self.gui.vehicle_mode.set("Plane")
        self.gui.on_vehicle_changed()
        self.assertIsInstance(self.gui.env, PlaneFireEnv)
        self.assertEqual(self.gui.env.movement_tick_cost, 1.0)

    def test_grid_size_switches_to_8x8_and_uses_phase7_default_table(self):
        self.gui.policy.set("Full trained agent")
        original_agent = self.gui._policy_agent
        self.assertIsInstance(original_agent, TabularAgent)

        self.gui.grid_size.set("8")
        self.gui.on_grid_size_changed()

        self.assertEqual(self.gui.env.size, 8)
        self.assertFalse(self.gui.env.fixed_layout)
        self.assertIn("8x8", self.gui.q_file.get())
        self.assertTrue(os.path.exists(self.gui.q_file.get()))
        self.assertIsNot(self.gui._policy_agent, original_agent)
        self.assertIsInstance(self.gui._policy_agent, TabularAgent)
        self.assertIn("phase7_n50_seed0_q.json", self.gui.policy_status.get())

    def test_click_acts_and_auto_play_finishes(self):
        row, col = self.env.agent_pos
        for dr, dc in config.MOVE_DELTAS.values():
            target = (row + dr, col + dc)
            action = action_for_click(self.env, target)
            if action is not None:
                x = GRID_PADDING + target[1] * TILE_SIZE + 5
                y = GRID_PADDING + target[0] * TILE_SIZE + 5
                self.gui.on_canvas_click(types.SimpleNamespace(x=x, y=y))
                self.assertEqual(self.env.actions_taken, 1)
                break
        self.gui.refresh()  # the board can always be redrawn
        for _ in range(2000):
            if self.env.done:
                break
            self.gui.take_action(self.gui._auto_rng.choice(self.env.get_valid_actions()))
        self.assertTrue(self.env.done)
        self.assertIn("Fire out", self.gui.result_text.get())


if __name__ == "__main__":
    unittest.main()
