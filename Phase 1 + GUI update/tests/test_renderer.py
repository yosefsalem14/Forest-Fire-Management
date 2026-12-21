import types
import random
import unittest
from unittest.mock import patch

import config
from agents import TabularAgent
from env import ForestFireEnv
from renderer import (
    BRIDGE_COLOR,
    HEALTHY_FOREST_COLOR,
    TILE_SIZE,
    GRID_PADDING,
    WATER_COLOR,
    action_for_click,
    action_for_key,
    auto_action,
    episode_summary,
    fire_stage,
    flame_color,
    forest_color,
    health_bar_color,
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
