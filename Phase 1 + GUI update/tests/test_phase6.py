import os
import tempfile
import unittest
import json
from unittest.mock import patch

import config
from agents import TabularAgent
from env import ForestFireEnv
from state import small_state


class LocalViewMemoryTests(unittest.TestCase):
    def setUp(self):
        self.env = ForestFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=True,
            fixed_fire=True,
        )

    def test_local_view_only_remembers_sources_in_5x5_area(self):
        with patch.object(config, "VIEW_MODE", "local"):
            self.env.reset(seed=config.DEFAULT_MAP_SEED)

        self.assertIn((2, 1), self.env._remembered_source_units)
        self.assertNotIn((0, 4), self.env._remembered_source_units)

    def test_local_view_remembers_seen_source(self):
        with patch.object(config, "VIEW_MODE", "local"):
            self.env.reset(seed=config.DEFAULT_MAP_SEED)
            for _ in range(3):
                self.env.step("MOVE_E")
            seen = self.env.get_state()
            self.env.step("MOVE_W")
            remembered = self.env.get_state()

        self.assertEqual(seen[3], 1)
        self.assertEqual(seen[4], 1)
        self.assertEqual(seen[5], 2)
        self.assertEqual(remembered[3], 1)
        self.assertEqual(remembered[4], 2)
        self.assertEqual(remembered[5], 2)

    def test_local_view_state_keeps_window_and_unviewed_direction(self):
        with patch.object(config, "VIEW_MODE", "local"):
            self.env.reset(seed=config.DEFAULT_MAP_SEED)
            state = self.env.get_state()
            learning_state = small_state(self.env)

        self.assertEqual(len(state), 10)
        self.assertEqual(len(state[7]), 25)
        self.assertIn(state[9], range(5))
        self.assertEqual(len(learning_state), 10)
        hash(learning_state)

    def test_local_view_without_window_keeps_unviewed_direction(self):
        with patch.object(config, "VIEW_MODE", "local_no_window"):
            self.env.reset(seed=config.DEFAULT_MAP_SEED)
            raw_state = self.env.get_state()
            state = small_state(self.env)

        self.assertEqual(len(raw_state[7]), 25)
        self.assertEqual(len(state), 9)
        self.assertIn(state[7], range(5))
        self.assertEqual(state[8], 0)
        self.assertFalse(any(isinstance(value, tuple) for value in state))

    def test_full_view_with_window_keeps_window_feature(self):
        with patch.object(config, "VIEW_MODE", "full_window"):
            self.env.reset(seed=config.DEFAULT_MAP_SEED)
            state = small_state(self.env)

        self.assertEqual(len(state), 9)
        self.assertEqual(len(state[7]), 9)

    def test_local_view_memory_survives_snapshot_restore(self):
        with patch.object(config, "VIEW_MODE", "local"):
            self.env.reset(seed=config.DEFAULT_MAP_SEED)
            for _ in range(3):
                self.env.step("MOVE_E")
            snapshot = self.env.snapshot()
            self.env.step("MOVE_W")
            self.env.restore(snapshot)
            state = self.env.get_state()

        self.assertEqual(state[3], 1)
        self.assertEqual(state[4], 1)
        self.assertEqual(state[5], 2)

    def test_local_view_q_table_save_and_load_preserves_window(self):
        with patch.object(config, "VIEW_MODE", "local"):
            self.env.reset(seed=config.DEFAULT_MAP_SEED)
            state = small_state(self.env)
            agent = TabularAgent(
                algorithm="n_step_sarsa",
                seed=0,
            )
            agent.values(state)[4] = 12.5

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "q.json")
            agent.save(path)
            loaded = TabularAgent(
                algorithm="n_step_sarsa",
                seed=0,
            )
            loaded.load(path)

        self.assertEqual(loaded.q[state][4], 12.5)

    def test_q_table_view_mode_is_saved_and_checked(self):
        agent = TabularAgent(
            algorithm="n_step_sarsa",
            seed=0,
            view_mode="local_no_window",
        )
        agent.values((0, 1, 2, 3, 4, 5, 6, 0))[4] = 12.5

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "q.json")
            agent.save(path)
            with open(path, "r", encoding="utf-8") as source:
                payload = json.load(source)
            loaded = TabularAgent(
                algorithm="n_step_sarsa",
                seed=0,
            )
            loaded.load(
                path,
                expected_view_mode="local_no_window",
            )

        self.assertEqual(payload["view_mode"], "local_no_window")
        self.assertEqual(payload["local_view_radius"], 2)
        self.assertEqual(loaded.view_mode, "local_no_window")

    def test_local_q_table_rejects_a_different_view_radius(self):
        agent = TabularAgent(
            algorithm="n_step_sarsa",
            seed=0,
            view_mode="local_no_window",
        )
        agent.values((0, 1, 2, 3, 4, 5, 6, 0))[4] = 12.5

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "q.json")
            with patch.object(config, "LOCAL_VIEW_RADIUS", 1):
                agent.save(path)
            loaded = TabularAgent(
                algorithm="n_step_sarsa",
                seed=0,
            )
            with self.assertRaisesRegex(ValueError, "local view radius"):
                loaded.load(
                    path,
                    expected_view_mode="local_no_window",
                )

    def test_legacy_local_q_table_without_radius_is_rejected(self):
        agent = TabularAgent(
            algorithm="n_step_sarsa",
            seed=0,
            view_mode="local_no_window",
        )
        agent.values((0, 1, 2, 3, 4, 5, 6, 0))[4] = 12.5

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "q.json")
            agent.save(path)
            with open(path, "r", encoding="utf-8") as source:
                payload = json.load(source)
            payload.pop("local_view_radius")
            with open(path, "w", encoding="utf-8") as output:
                json.dump(payload, output)

            loaded = TabularAgent(
                algorithm="n_step_sarsa",
                seed=0,
            )
            with self.assertRaisesRegex(ValueError, "local view radius"):
                loaded.load(
                    path,
                    expected_view_mode="local_no_window",
                )

    def test_old_q_table_accepts_explicit_view_mode(self):
        agent = TabularAgent(
            algorithm="n_step_sarsa",
            seed=0,
        )
        agent.values((0, 1, 2, 3, 4, 5, 6, 0))[4] = 12.5

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "q.json")
            agent.save(path)
            loaded = TabularAgent(
                algorithm="n_step_sarsa",
                seed=0,
            )
            loaded.load(
                path,
                expected_view_mode="full",
            )

        self.assertEqual(loaded.view_mode, "full")

    def test_q_table_rejects_different_view_mode(self):
        agent = TabularAgent(
            algorithm="n_step_sarsa",
            seed=0,
            view_mode="local_no_window",
        )
        agent.values((0, 1, 2, 3, 4, 5, 6, 0))[4] = 12.5

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "q.json")
            agent.save(path)
            loaded = TabularAgent(
                algorithm="n_step_sarsa",
                seed=0,
            )
            with self.assertRaises(ValueError):
                loaded.load(
                    path,
                    expected_view_mode="full",
                )


if __name__ == "__main__":
    unittest.main()
