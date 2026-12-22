import csv
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

from plot_phase7_generalization import (
    load_phase7_results,
    read_summary,
    write_svg,
)


def write_summary(path, learned_values, rule_values, groups=None):
    groups = groups or [
        ("2025", "0", "0"),
        ("2026", "1", "1"),
    ]
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "policy",
                "map_seed",
                "agent_row",
                "agent_col",
                "episodes",
                "mean_saved",
            ),
        )
        writer.writeheader()
        for policy, values in (
            ("learned", learned_values),
            ("rule", rule_values),
        ):
            for group, value in zip(groups, values):
                writer.writerow({
                    "policy": policy,
                    "map_seed": group[0],
                    "agent_row": group[1],
                    "agent_col": group[2],
                    "episodes": 50,
                    "mean_saved": value,
                })


class Phase7GeneralizationPlotTests(unittest.TestCase):
    def test_summary_averages_map_start_groups_and_keeps_rule_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "summary.csv")
            write_summary(path, [0.2, 0.8], [0.6, 0.8])
            result = read_summary(path)

        self.assertAlmostEqual(result["learned_mean"], 0.5)
        self.assertAlmostEqual(result["rule_mean"], 0.7)
        self.assertEqual(result["group_count"], 2)
        self.assertEqual(result["episodes_per_group"], 50)

    def test_plot_loads_all_settings_and_writes_valid_svg(self):
        with tempfile.TemporaryDirectory() as directory:
            groups = [
                ("2025", "0", "0"),
                ("2026", "1", "1"),
            ]
            write_summary(
                os.path.join(directory, "phase7_generalization_summary.csv"),
                [0.5, 0.7],
                [0.8, 0.8],
                groups,
            )
            for seed in range(5):
                write_summary(
                    os.path.join(
                        directory,
                        "phase7_generalization_seed{}_summary.csv".format(seed),
                    ),
                    [0.6, 0.8],
                    [0.8, 0.8],
                    groups,
                )
                write_summary(
                    os.path.join(
                        directory,
                        "phase7_generalization_8x8_seed{}_summary.csv".format(
                            seed
                        ),
                    ),
                    [0.1, 0.3],
                    [0.6, 0.6],
                    groups,
                )
                write_summary(
                    os.path.join(
                        directory,
                        "phase7_generalization_8x8_g099_seed{}_summary.csv".format(
                            seed
                        ),
                    ),
                    [0.2, 0.2],
                    [0.6, 0.6],
                    groups,
                )
                write_summary(
                    os.path.join(
                        directory,
                        "phase7_generalization_8x8_water8_12_seed{}_summary.csv".format(
                            seed
                        ),
                    ),
                    [0.5, 0.7],
                    [0.8, 0.8],
                    groups,
                )
                write_summary(
                    os.path.join(
                        directory,
                        "phase7_generalization_8x8_water8_12_30k_seed{}_summary.csv".format(
                            seed
                        ),
                    ),
                    [0.6, 0.8],
                    [0.8, 0.8],
                    groups,
                )
                write_summary(
                    os.path.join(
                        directory,
                        "phase7_generalization_8x8_water8_12_60k_seed{}_summary.csv".format(
                            seed
                        ),
                    ),
                    [0.7, 0.9],
                    [0.8, 0.8],
                    groups,
                )
                write_summary(
                    os.path.join(
                        directory,
                        "phase7_generalization_8x8_water8_12_100maps_seed{}_summary.csv".format(
                            seed
                        ),
                    ),
                    [0.4, 0.6],
                    [0.8, 0.8],
                    groups,
                )

            panels = load_phase7_results(directory)
            svg_path = os.path.join(directory, "phase7.svg")
            write_svg(svg_path, panels)
            root = ET.parse(svg_path).getroot()
            text = " ".join(
                element.text or ""
                for element in root.findall(
                    ".//{http://www.w3.org/2000/svg}text"
                )
            )

        self.assertEqual(root.attrib["width"], "1260")
        self.assertIn("6x6 grid", text)
        self.assertIn("8x8 grid", text)
        self.assertIn("gamma 0.99", text)
        self.assertIn("30k ep.", text)
        self.assertIn("60k ep.", text)
        self.assertIn("10k ep.", text)
        self.assertIn("Rule baseline", text)
        self.assertIn("Rule, 3-6 water", text)
        self.assertIn("Rule, 8-12 water", text)
        self.assertIn("Per-model result", text)
        self.assertIn("Mean across model seeds", text)
        self.assertAlmostEqual(panels["6x6"]["series"][1]["mean"], 0.7)
        self.assertAlmostEqual(panels["8x8"]["series"][0]["mean"], 0.2)
        self.assertAlmostEqual(panels["8x8"]["series"][2]["mean"], 0.6)
        self.assertAlmostEqual(panels["8x8"]["series"][3]["mean"], 0.7)
        self.assertAlmostEqual(panels["8x8"]["series"][4]["mean"], 0.8)
        self.assertAlmostEqual(panels["8x8"]["series"][5]["mean"], 0.5)


if __name__ == "__main__":
    unittest.main()
