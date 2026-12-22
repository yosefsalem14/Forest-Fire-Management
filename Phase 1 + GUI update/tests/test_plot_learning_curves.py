import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

from plot_learning_curves import (
    PHASE5_ALGORITHMS,
    read_reference_scores,
    write_svg,
)


class LearningCurvePlotTests(unittest.TestCase):
    def test_phase5_report_selection_keeps_only_six_readable_series(self):
        names = [name for name, _ in PHASE5_ALGORITHMS]
        self.assertEqual(
            names,
            [
                "q_learning",
                "sarsa",
                "n_step_sarsa_n3",
                "n_step_sarsa_n5",
                "n_step_sarsa_n13",
                "n_step_sarsa_n50",
            ],
        )

    def test_svg_labels_bands_axis_and_baselines_are_report_ready(self):
        rows = []
        for algorithm, first_score, last_score in (
            ("n_step_sarsa_n50_full", 10.0, 40.0),
            ("n_step_sarsa_n50_local_no_window_5x5", 5.0, 30.0),
        ):
            for episode, mean_score in ((0, first_score), (10, last_score)):
                rows.append({
                    "algorithm": algorithm,
                    "episode": episode,
                    "mean_score": mean_score,
                    "seed_min_score": mean_score - 2,
                    "seed_max_score": mean_score + 2,
                })

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "phase6.svg")
            write_svg(
                path,
                rows,
                500,
                "Phase 6 smoothed training score",
                read_reference_scores(),
                seed_count=10,
                phase=6,
            )
            root = ET.parse(path).getroot()
            text = " ".join(
                element.text or ""
                for element in root.findall(
                    ".//{http://www.w3.org/2000/svg}text"
                )
            )

        self.assertIn("Full view", text)
        self.assertIn("Local view (5x5 memory)", text)
        self.assertIn("Random baseline (6.35)", text)
        self.assertIn("Rule baseline (80.57)", text)
        self.assertIn("min-max across 10 training seeds", text)
        self.assertIn("5% epsilon exploration", text)
        self.assertIn("Local still rises at 11", text)
        self.assertIn("-10", text)
        self.assertIn("90", text)
        self.assertEqual(
            len(root.findall(".//{http://www.w3.org/2000/svg}polyline")),
            2,
        )


if __name__ == "__main__":
    unittest.main()
