import os
import tempfile
import unittest
import json
import csv
from unittest.mock import patch

import config
from agents import TabularAgent
from env import ForestFireEnv
from state import small_state
from summarize_phase4 import ALGORITHMS
from sweep_phase5 import run_sweep
from train import play_training_episode, train


class PhaseFourAgentTests(unittest.TestCase):
    def setUp(self):
        self.env = ForestFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=True,
            fixed_fire=True,
        )
        self.env.reset(
            seed=config.DEFAULT_MAP_SEED,
            fire_seed=1,
        )
        self.state = small_state(self.env)

    def test_q_learning_uses_masked_next_action_max(self):
        agent = TabularAgent(
            algorithm="q_learning",
            alpha=1.0,
            gamma=0.5,
            epsilon=0.0,
            seed=1,
        )
        next_state = self.state
        next_values = agent.values(next_state)
        next_values[0] = 100.0
        next_values[2] = 5.0

        agent.update(
            self.state,
            0,
            1.0,
            next_state,
            False,
            valid_next_actions=(2,),
        )

        self.assertEqual(agent.values(self.state)[0], 3.5)

    def test_sarsa_updates_from_sampled_next_action(self):
        agent = TabularAgent(
            algorithm="sarsa",
            alpha=1.0,
            gamma=0.9,
            epsilon=0.0,
            seed=1,
        )
        next_state = tuple(self.state[:-1]) + (1,)
        agent.values(next_state)[3] = 4.0

        agent.update(
            self.state,
            1,
            -1.0,
            next_state,
            False,
            next_action=3,
        )

        self.assertEqual(agent.values(self.state)[1], 2.6)

    def test_phase4_summary_has_all_three_algorithms(self):
        self.assertEqual(
            [algorithm for algorithm, _ in ALGORITHMS],
            ["q_learning", "sarsa", "n_step_sarsa"],
        )

    def test_training_fire_pools_are_seed_specific_and_disjoint(self):
        pools = [set(pool) for pool in config.TRAINING_FIRE_POOLS]

        self.assertEqual(len(pools), 10)
        for index, pool in enumerate(pools):
            self.assertEqual(len(pool), 1000)
            self.assertTrue(
                pool.isdisjoint(set(config.VALIDATION_FIRE_SEEDS))
            )
            self.assertTrue(pool.isdisjoint(set(config.TEST_FIRE_SEEDS)))
            for other_index in range(index + 1, len(pools)):
                self.assertTrue(pool.isdisjoint(pools[other_index]))

    def test_sweep_rejects_more_than_ten_training_seeds(self):
        with self.assertRaises(ValueError):
            run_sweep(
                episodes=1,
                validation_number=5,
                training_seed_count=11,
                algorithms=("q_learning",),
            )

    def test_n_step_sweep_stage_runs_after_sarsa(self):
        with tempfile.TemporaryDirectory() as output_dir:
            sweep_path, rows = run_sweep(
                episodes=1,
                validation_number=5,
                training_seed_count=1,
                algorithms=("sarsa", "n_step_sarsa"),
                output_dir=output_dir,
            )

            n_step_rows = [
                row for row in rows
                if row["algorithm"] == "n_step_sarsa"
            ]
            self.assertEqual(
                sorted({row["n_step"] for row in n_step_rows}),
                [3, 5, 7, 10, 13, 20, 30, 40, 50],
            )

    def test_n_step_sarsa_three_step_bootstrap_target(self):
        agent = TabularAgent(
            algorithm="n_step_sarsa",
            alpha=1.0,
            gamma=0.5,
            epsilon=0.0,
            n_step=3,
            seed=1,
        )
        state0 = self.state
        state1 = tuple(self.state[:-1]) + (1,)
        state2 = tuple(self.state[:-1]) + (2,)
        agent.values(state2)[2] = 4.0

        agent.update(state0, 0, 1.0, state1, False, next_action=1)
        agent.update(state1, 1, 2.0, state2, False, next_action=2)
        agent.update(state2, 2, 3.0, state2, False, next_action=2)

        self.assertEqual(agent.values(state0)[0], 3.25)

    def test_training_episode_loop_runs_and_records_summary(self):
        env = ForestFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=True,
            fixed_fire=False,
        )
        agent = TabularAgent(
            algorithm="sarsa",
            alpha=0.1,
            gamma=0.95,
            epsilon=0.0,
            seed=7,
        )
        row = play_training_episode(env, agent, 1000, 0)

        self.assertIn("score", row)
        self.assertIn("saved_fraction", row)
        self.assertGreater(row["steps"], 0)
        self.assertEqual(row["fire_seed"], 1000)

    def test_n_step_sarsa_target_uses_remaining_episode_rewards(self):
        agent = TabularAgent(
            algorithm="n_step_sarsa",
            alpha=1.0,
            gamma=0.5,
            epsilon=0.0,
            n_step=2,
            seed=1,
        )
        first_state = self.state
        second_state = tuple(self.state[:-1]) + (1,)

        agent.update(first_state, 0, 1.0, second_state, False, next_action=1)
        agent.update(second_state, 1, 2.0, first_state, True, next_action=None)
        agent.finish_episode()

        self.assertEqual(agent.values(first_state)[0], 2.0)
        self.assertEqual(agent.values(second_state)[1], 2.0)

    def test_save_and_load_preserves_q_table(self):
        agent = TabularAgent(
            algorithm="q_learning",
            alpha=0.1,
            gamma=0.95,
            seed=1,
        )
        agent.values(self.state)[4] = 12.5

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "q.json")
            agent.save(path)

            loaded = TabularAgent(
                algorithm="q_learning",
                epsilon=0.0,
            )
            payload = loaded.load(path)

        self.assertEqual(payload["algorithm"], "q_learning")
        self.assertEqual(loaded.q[self.state][4], 12.5)

    def test_training_saves_per_episode_log(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path, _ = train(
                algorithm="q_learning",
                episodes=2,
                alpha=0.1,
                gamma=0.95,
                epsilon_decay=0.999,
                n_step=1,
                training_seed=0,
                output_dir=directory,
                run_name="training_log_test",
            )
            with open(csv_path, "r", newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["episode"], "0")
        self.assertIn("saved_fraction", rows[0])

    def test_training_can_randomize_maps_and_forest_starts(self):
        map_seeds = (2025, 2026)
        with tempfile.TemporaryDirectory() as directory:
            csv_path, _ = train(
                algorithm="q_learning",
                episodes=2,
                alpha=0.1,
                gamma=0.95,
                epsilon_decay=0.999,
                n_step=1,
                training_seed=3,
                output_dir=directory,
                run_name="randomized_training_test",
                map_seeds=map_seeds,
                random_agent_start=True,
            )
            with open(csv_path, "r", newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))

        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertIn(int(row["map_seed"]), map_seeds)
            self.assertGreaterEqual(int(row["agent_row"]), 0)
            self.assertLess(int(row["agent_row"]), config.GRID_SIZE)
            self.assertGreaterEqual(int(row["agent_col"]), 0)
            self.assertLess(int(row["agent_col"]), config.GRID_SIZE)

    def test_q_learning_save_does_not_record_unused_n_step(self):
        agent = TabularAgent(
            algorithm="q_learning",
            alpha=0.1,
            gamma=0.95,
            n_step=3,
            seed=1,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "q.json")
            agent.save(path)
            with open(path, "r", encoding="utf-8") as source:
                payload = json.load(source)

        self.assertNotIn("n_step", payload)


if __name__ == "__main__":
    unittest.main()
