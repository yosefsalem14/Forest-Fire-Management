import csv
import tempfile
import unittest

from phase8_compare import EPISODE_FIELDS, _paired_interval
from phase8_evaluate import evaluate_policy
from plane_agent import PlaneTabularAgent
from train_plane import train_model


class Phase8EvaluationTests(unittest.TestCase):
    def test_comparison_episode_schema_includes_map_metadata(self):
        self.assertIn("grid_size", EPISODE_FIELDS)
        self.assertIn("water_source_count", EPISODE_FIELDS)

    def test_plane_evaluation_reports_actions_ticks_and_water(self):
        rows, summary = evaluate_policy(
            "plane_rule",
            (500,),
            movement_tick_cost=1.0,
        )

        episode = rows[0]
        self.assertEqual(
            episode["actions"],
            episode["moves"]
            + episode["fills"]
            + episode["drops"]
            + episode["waits"],
        )
        self.assertEqual(episode["ticks"], episode["actions"])
        self.assertEqual(summary["episodes"], 1)
        self.assertEqual(summary["mean_water_used"], episode["water_used"])

    def test_plane_evaluation_can_cover_unseen_eight_by_eight_maps(self):
        rows, summary = evaluate_policy(
            "plane_rule",
            (900,),
            grid_size=8,
            map_seeds=(9000, 9001),
        )

        self.assertEqual(len(rows), 2)
        self.assertEqual({row["grid_size"] for row in rows}, {8})
        self.assertEqual({row["map_seed"] for row in rows}, {9000, 9001})
        self.assertTrue(all(
            8 <= row["water_source_count"] <= 12
            for row in rows
        ))
        self.assertEqual(summary["episodes"], 2)
        self.assertEqual(summary["grid_size"], 8)
        self.assertEqual(summary["map_count"], 2)

    def test_training_saves_a_size_tagged_q_table_and_map_trace(self):
        with tempfile.TemporaryDirectory() as output_dir:
            model = train_model(
                training_seed=0,
                episodes=1,
                n_step=5,
                alpha=0.1,
                gamma=0.95,
                epsilon_decay=0.9995,
                output_dir=output_dir,
                map_seed=2024,
                movement_tick_cost=1.0,
                grid_size=8,
                map_seeds=(9000,),
            )
            agent = PlaneTabularAgent(
                algorithm="n_step_sarsa",
                epsilon=0.0,
                seed=0,
            )
            payload = agent.load(
                model["q_file"],
                expected_grid_size=8,
                expected_movement_tick_cost=1.0,
            )

            self.assertEqual(payload["plane_grid_size"], 8)
            self.assertEqual(payload["plane_movement_tick_cost"], 1.0)
            with self.assertRaisesRegex(
                ValueError,
                "movement cost 1.0 does not match 0.5",
            ):
                agent.load(
                    model["q_file"],
                    expected_movement_tick_cost=0.5,
                )
            with self.assertRaisesRegex(ValueError, "grid size 8 does not match 6"):
                agent.load(model["q_file"], expected_grid_size=6)
            with self.assertRaisesRegex(
                ValueError,
                "movement cost 1.0 does not match 0.5",
            ):
                evaluate_policy(
                    "plane_q",
                    (500,),
                    q_file=model["q_file"],
                    movement_tick_cost=0.5,
                    grid_size=8,
                )

            with open(model["training_file"], newline="", encoding="utf-8") as source:
                row = next(csv.DictReader(source))
            self.assertEqual(row["map_seed"], "9000")

    def test_full_map_training_saves_and_evaluates_full_observation_model(self):
        with tempfile.TemporaryDirectory() as output_dir:
            model = train_model(
                training_seed=0,
                episodes=1,
                n_step=5,
                alpha=0.1,
                gamma=0.95,
                epsilon_decay=0.9995,
                output_dir=output_dir,
                movement_tick_cost=0.5,
                grid_size=8,
                map_seeds=(9000,),
                observation_mode="full_map",
            )
            agent = PlaneTabularAgent(
                algorithm="n_step_sarsa",
                epsilon=0.0,
                seed=0,
            )
            payload = agent.load(
                model["q_file"],
                expected_grid_size=8,
                expected_movement_tick_cost=0.5,
                expected_observation_mode="full_map",
            )

            self.assertEqual(payload["plane_observation_mode"], "full_map")
            self.assertEqual(agent.observation_mode, "full_map")
            self.assertTrue(all(len(state) == 7 for state in agent.q))
            rows, summary = evaluate_policy(
                "plane_q",
                (500,),
                q_file=model["q_file"],
                movement_tick_cost=0.5,
                grid_size=8,
                map_seeds=(9000,),
            )
            self.assertEqual(len(rows), 1)
            self.assertEqual(summary["episodes"], 1)

    def test_paired_interval_uses_training_seed_differences(self):
        result = _paired_interval([1, 2, 3, 4, 5])

        self.assertEqual(result["training_seed_pairs"], 5)
        self.assertEqual(result["mean_difference"], 3)
        self.assertLess(result["ci95_low"], 3)
        self.assertGreater(result["ci95_high"], 3)

    def test_paired_interval_supports_three_training_seeds(self):
        result = _paired_interval([1, 2, 3])

        self.assertEqual(result["training_seed_pairs"], 3)
        self.assertAlmostEqual(result["ci95_low"], -0.484, places=2)
        self.assertAlmostEqual(result["ci95_high"], 4.484, places=2)

    def test_paired_interval_requires_multiple_training_seeds(self):
        with self.assertRaisesRegex(ValueError, "At least two paired"):
            _paired_interval([1])


if __name__ == "__main__":
    unittest.main()
