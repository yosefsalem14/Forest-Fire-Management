import argparse
import csv
import os
import statistics
from xml.sax.saxutils import escape


MODEL_SPECS = {
    "6x6": (
        (
            "Existing fixed-map table",
            ("phase7_generalization_summary.csv",),
            "#7b3294",
            "6x6",
        ),
        (
            "Randomized-map training",
            tuple(
                "phase7_generalization_seed{}_summary.csv".format(seed)
                for seed in range(5)
            ),
            "#1f77b4",
            "6x6",
        ),
    ),
    "8x8": (
        (
            "gamma 0.9\n3-6 water",
            tuple(
                "phase7_generalization_8x8_seed{}_summary.csv".format(seed)
                for seed in range(5)
            ),
            "#d55e00",
            "8x8_3_6",
        ),
        (
            "gamma 0.99\n3-6 water",
            tuple(
                "phase7_generalization_8x8_g099_seed{}_summary.csv".format(seed)
                for seed in range(5)
            ),
            "#b07c00",
            "8x8_3_6",
        ),
        (
            "10k ep.\n8-12 water",
            tuple(
                "phase7_generalization_8x8_water8_12_seed{}_summary.csv".format(
                    seed
                )
                for seed in range(5)
            ),
            "#238b45",
            "8x8_8_12",
        ),
        (
            "30k ep.\n20 maps",
            tuple(
                "phase7_generalization_8x8_water8_12_30k_seed{}_summary.csv".format(
                    seed
                )
                for seed in range(5)
            ),
            "#0072b2",
            "8x8_8_12",
        ),
        (
            "60k ep.\n20 maps",
            tuple(
                "phase7_generalization_8x8_water8_12_60k_seed{}_summary.csv".format(
                    seed
                )
                for seed in range(5)
            ),
            "#cc3311",
            "8x8_8_12",
        ),
        (
            "10k ep.\n100 maps",
            tuple(
                "phase7_generalization_8x8_water8_12_100maps_seed{}_summary.csv".format(
                    seed
                )
                for seed in range(5)
            ),
            "#9b59a3",
            "8x8_8_12",
        ),
    ),
}

BASELINE_LABELS = {
    "6x6": "Rule baseline",
    "8x8_3_6": "Rule, 3-6 water",
    "8x8_8_12": "Rule, 8-12 water",
}

BASELINE_STYLES = {
    "6x6": ("#222222", "8 5"),
    "8x8_3_6": ("#222222", "8 5"),
    "8x8_8_12": ("#555555", "3 4"),
}


def read_summary(path):
    by_policy = {"learned": {}, "rule": {}}
    with open(path, "r", newline="", encoding="utf-8") as source:
        rows = csv.DictReader(source)
        required_fields = {
            "policy",
            "map_seed",
            "agent_row",
            "agent_col",
            "episodes",
            "mean_saved",
        }
        if not required_fields.issubset(rows.fieldnames or ()):
            raise ValueError("Unexpected summary CSV columns: {}".format(path))
        for row in rows:
            policy = row["policy"]
            if policy not in by_policy:
                raise ValueError(
                    "Unexpected policy {!r} in {}".format(policy, path)
                )
            group = (
                row["map_seed"],
                row["agent_row"],
                row["agent_col"],
            )
            if group in by_policy[policy]:
                raise ValueError(
                    "Duplicate policy/map/start group in {}".format(path)
                )
            saved = float(row["mean_saved"])
            if not 0.0 <= saved <= 1.0:
                raise ValueError(
                    "Saved fraction is outside [0, 1] in {}".format(path)
                )
            by_policy[policy][group] = (
                int(row["episodes"]),
                saved,
            )

    learned_groups = by_policy["learned"]
    rule_groups = by_policy["rule"]
    if not learned_groups or learned_groups.keys() != rule_groups.keys():
        raise ValueError(
            "Learned and rule summaries must cover the same groups: {}".format(
                path
            )
        )
    episode_counts = {
        episodes
        for policy_groups in by_policy.values()
        for episodes, _ in policy_groups.values()
    }
    if len(episode_counts) != 1 or min(episode_counts) <= 0:
        raise ValueError(
            "Expected the same positive episode count for each group: {}".format(
                path
            )
        )

    return {
        "groups": learned_groups,
        "learned_mean": statistics.mean(
            saved for _, saved in learned_groups.values()
        ),
        "rule_groups": rule_groups,
        "rule_mean": statistics.mean(
            saved for _, saved in rule_groups.values()
        ),
        "group_count": len(learned_groups),
        "episodes_per_group": next(iter(episode_counts)),
    }


def _read_series(results_dir, specification):
    label, filenames, color, baseline_key = specification
    summaries = [
        read_summary(os.path.join(results_dir, filename))
        for filename in filenames
    ]
    first = summaries[0]
    for summary in summaries[1:]:
        if summary["groups"].keys() != first["groups"].keys():
            raise ValueError(
                "Model seeds use different map/start groups for {}".format(
                    label
                )
            )
        if summary["episodes_per_group"] != first["episodes_per_group"]:
            raise ValueError(
                "Model seeds use different episode counts for {}".format(
                    label
                )
            )
        for group, (_, saved) in first["rule_groups"].items():
            if abs(summary["rule_groups"][group][1] - saved) > 1e-6:
                raise ValueError(
                    "Rule baselines differ across model seeds for {}".format(
                        label
                    )
                )
    return {
        "label": label,
        "color": color,
        "model_means": [summary["learned_mean"] for summary in summaries],
        "mean": statistics.mean(
            summary["learned_mean"] for summary in summaries
        ),
        "baseline": first["rule_mean"],
        "baseline_key": baseline_key,
        "group_count": first["group_count"],
        "episodes_per_group": first["episodes_per_group"],
    }, summaries


def load_phase7_results(results_dir="results"):
    panels = {}
    for grid_size, specifications in MODEL_SPECS.items():
        series = []
        baselines = {}
        for specification in specifications:
            result, summaries = _read_series(results_dir, specification)
            series.append(result)
            baseline_key = result["baseline_key"]
            reference = summaries[0]
            if baseline_key in baselines:
                previous = baselines[baseline_key]["reference"]
                if reference["groups"].keys() != previous["groups"].keys():
                    raise ValueError(
                        "Settings use different map/start groups for {}".format(
                            baseline_key
                        )
                    )
                for group, (_, saved) in previous["rule_groups"].items():
                    if abs(reference["rule_groups"][group][1] - saved) > 1e-6:
                        raise ValueError(
                            "Rule baseline differs across settings for {}".format(
                                baseline_key
                            )
                        )
            else:
                baselines[baseline_key] = {
                    "mean": result["baseline"],
                    "reference": reference,
                }

        group_counts = {result["group_count"] for result in series}
        episode_counts = {
            result["episodes_per_group"] for result in series
        }
        if len(group_counts) != 1 or len(episode_counts) != 1:
            raise ValueError(
                "Phase 7 settings use different evaluation sizes for {}".format(
                    grid_size
                )
            )

        panels[grid_size] = {
            "series": series,
            "baselines": [
                {
                    "key": key,
                    "label": BASELINE_LABELS[key],
                    "color": BASELINE_STYLES[key][0],
                    "dash": BASELINE_STYLES[key][1],
                    "mean": baseline["mean"],
                }
                for key, baseline in baselines.items()
            ],
            "group_count": next(iter(group_counts)),
            "episodes_per_group": next(iter(episode_counts)),
        }
    return panels


def write_svg(path, panels):
    width = 1260
    height = 770
    top = 125
    plot_height = 390
    plot_bottom = top + plot_height
    panel_lefts = {"6x6": 95, "8x8": 700}
    panel_width = 465
    def y(value):
        return top + plot_height * (1.0 - value)

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'width="{}" height="{}" viewBox="0 0 {} {}">'.format(
            width, height, width, height
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="630" y="38" text-anchor="middle" '
        'font-family="sans-serif" font-size="21" font-weight="bold">'
        'Phase 7: Generalization to unseen maps and starts</text>',
        '<text x="630" y="68" text-anchor="middle" '
        'font-family="sans-serif" font-size="14" fill="#333">'
        'Mean fraction of forest saved on held-out maps, starts, and fires'
        '</text>',
    ]

    for grid_size, panel in panels.items():
        panel_left = panel_lefts[grid_size]
        panel_right = panel_left + panel_width
        lines.append(
            '<text x="{}" y="105" text-anchor="middle" '
            'font-family="sans-serif" font-size="17" font-weight="bold">'
            '{} grid</text>'.format(panel_left + panel_width / 2, grid_size)
        )
        for tick in range(0, 101, 20):
            point_y = y(tick / 100.0)
            lines.append(
                '<line x1="{}" y1="{:.1f}" x2="{}" y2="{:.1f}" '
                'stroke="#dddddd"/>'.format(
                    panel_left, point_y, panel_right, point_y
                )
            )
            lines.append(
                '<text x="{}" y="{:.1f}" text-anchor="end" '
                'font-family="sans-serif" font-size="12" fill="#333">'
                '{}%</text>'.format(panel_left - 10, point_y + 4, tick)
            )
        lines.append(
            '<line x1="{}" y1="{}" x2="{}" y2="{}" '
            'stroke="#666" stroke-width="1"/>'.format(
                panel_left, top, panel_left, plot_bottom
            )
        )

        for baseline in panel["baselines"]:
            baseline_y = y(baseline["mean"])
            lines.append(
                '<line x1="{}" y1="{:.1f}" x2="{}" y2="{:.1f}" '
                'stroke="{}" stroke-width="2" stroke-dasharray="{}"/>'.format(
                    panel_left,
                    baseline_y,
                    panel_right,
                    baseline_y,
                    baseline["color"],
                    baseline["dash"],
                )
            )
            lines.append(
                '<text x="{}" y="{:.1f}" text-anchor="start" '
                'font-family="sans-serif" font-size="12" fill="{}">'
                '{}: {:.1f}%</text>'.format(
                    panel_left + 6,
                    baseline_y - 8,
                    baseline["color"],
                    baseline["label"],
                    baseline["mean"] * 100,
                )
            )

        for category_index, series in enumerate(panel["series"]):
            center_x = panel_left + panel_width * (
                category_index + 1
            ) / (len(panel["series"]) + 1)
            values = series["model_means"]
            if values:
                offsets = (
                    (-24, -12, 0, 12, 24)
                    if len(values) == 5
                    else tuple(
                        (index - (len(values) - 1) / 2) * 12
                        for index in range(len(values))
                    )
                )
                for offset, value in zip(offsets, values):
                    lines.append(
                        '<circle cx="{}" cy="{:.1f}" r="5" fill="{}" '
                        'stroke="white" stroke-width="1.5"/>'.format(
                            center_x + offset,
                            y(value),
                            series["color"],
                        )
                    )
                mean_y = y(series["mean"])
                diamond = " ".join(
                    "{:.1f},{:.1f}".format(*point)
                    for point in (
                        (center_x, mean_y - 8),
                        (center_x + 8, mean_y),
                        (center_x, mean_y + 8),
                        (center_x - 8, mean_y),
                    )
                )
                lines.append(
                    '<polygon points="{}" fill="{}" stroke="white" '
                    'stroke-width="1.5"/>'.format(diamond, series["color"])
                )
                lines.append(
                    '<text x="{}" y="{:.1f}" text-anchor="middle" '
                    'font-family="sans-serif" font-size="12" '
                    'font-weight="bold" fill="#222">{:.1f}%</text>'.format(
                        center_x,
                        mean_y - 15,
                        series["mean"] * 100,
                    )
                )

            label_lines = series["label"].split("\n")
            for line_index, label in enumerate(label_lines):
                lines.append(
                    '<text x="{}" y="{}" text-anchor="middle" '
                    'font-family="sans-serif" font-size="{}" fill="#222">'
                    '{}</text>'.format(
                        center_x,
                        plot_bottom + 24 + line_index * 16,
                        11 if grid_size == "8x8" else 12,
                        escape(label),
                    )
                )

    lines.extend([
        '<text x="25" y="320" transform="rotate(-90 25 320)" '
        'text-anchor="middle" font-family="sans-serif" font-size="14">'
        'Mean saved fraction</text>',
        '<circle cx="250" cy="620" r="5" fill="#555" stroke="white" '
        'stroke-width="1.5"/>',
        '<text x="263" y="624" font-family="sans-serif" font-size="12">'
        'Per-model result</text>',
        '<polygon points="395,612 403,620 395,628 387,620" fill="#555"/>',
        '<text x="410" y="624" font-family="sans-serif" font-size="12">'
        'Mean across model seeds</text>',
        '<line x1="585" y1="620" x2="615" y2="620" stroke="#222" '
        'stroke-width="2" stroke-dasharray="8 5"/>',
        '<text x="623" y="624" font-family="sans-serif" font-size="12">'
        'Rule baseline</text>',
    ])

    six = panels["6x6"]
    eight = panels["8x8"]
    lines.extend([
        '<text x="95" y="670" font-family="sans-serif" font-size="12" '
        'fill="#222">Each dot averages {} map/start groups, with {} fire episodes '
        'per group. The existing fixed-map table is one model; other learned '
        'settings show five training seeds.</text>'.format(
            six["group_count"], six["episodes_per_group"]
        ),
        '<text x="95" y="692" font-family="sans-serif" font-size="12" '
        'fill="#222">Diamonds mark the mean across training seeds. Baselines '
        'are specific to their map size and water range.</text>',
        '<text x="95" y="725" font-family="sans-serif" font-size="11" '
        'fill="#555">8x8 evaluation: {} map/start groups, {} fire episodes per '
        'group. More water also reduces forest density; results remain exploratory.'
        '</text>'.format(
            eight["group_count"], eight["episodes_per_group"]
        ),
        "</svg>",
    ])
    with open(path, "w", encoding="utf-8") as output:
        output.write("\n".join(lines))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot Phase 7 map/start generalization results."
    )
    parser.add_argument("--results-dir", default="results")
    parser.add_argument(
        "--output",
        help=(
            "SVG output path "
            "(default: <results-dir>/plots/phase7_generalization.svg)"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output = args.output or os.path.join(
        args.results_dir, "plots", "phase7_generalization.svg"
    )
    panels = load_phase7_results(args.results_dir)
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    write_svg(output, panels)
    print("Phase 7 generalization plot: {}".format(output))


if __name__ == "__main__":
    main()
