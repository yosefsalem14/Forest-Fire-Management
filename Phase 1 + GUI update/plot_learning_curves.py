import argparse
import csv
import os
import statistics


PHASE5_ALGORITHMS = (
    ("q_learning", "q_learning_td_seed{}_training.csv"),
    ("sarsa", "sarsa_td_seed{}_training.csv"),
    ("n_step_sarsa_n3", "n_step_sarsa_n3_seed{}_training.csv"),
    ("n_step_sarsa_n5", "n_step_sarsa_n5_seed{}_training.csv"),
    ("n_step_sarsa_n13", "n_step_sarsa_n13_seed{}_training.csv"),
    ("n_step_sarsa_n50", "n_step_sarsa_n50_seed{}_training.csv"),
)

REPORT_ALGORITHMS = {
    "q_learning": "Q-learning",
    "sarsa": "SARSA",
    "n_step_sarsa_n3": "n-step, n = 3",
    "n_step_sarsa_n5": "n-step, n = 5",
    "n_step_sarsa_n13": "n-step, n = 13",
    "n_step_sarsa_n50": "n-step, n = 50",
    "n_step_sarsa_n50_full": "Full view",
    "n_step_sarsa_n50_local_no_window_5x5": "Local view (5x5 memory)",
}

PHASE6_ALGORITHMS = (
    (
        "n_step_sarsa_n50_full",
        "n_step_sarsa_n50_full_10k_seed{}_training.csv",
    ),
    (
        "n_step_sarsa_n50_local_no_window_5x5",
        "n_step_sarsa_n50_local_no_window_5x5_10k_seed{}_training.csv",
    ),
)

COLORS = {
    "q_learning": "#1f77b4",
    "sarsa": "#c44e00",
    "n_step_sarsa_n3": "#238b45",
    "n_step_sarsa_n5": "#c51b29",
    "n_step_sarsa_n7": "#9467bd",
    "n_step_sarsa_n10": "#8c564b",
    "n_step_sarsa_n13": "#a64d79",
    "n_step_sarsa_n20": "#bcbd22",
    "n_step_sarsa_n30": "#17becf",
    "n_step_sarsa_n40": "#aec7e8",
    "n_step_sarsa_n50": "#b17b00",
    "n_step_sarsa_n50_full": "#1f77b4",
    "n_step_sarsa_n50_local_no_window_5x5": "#7b3294",
}


def moving_average(values, window):
    smoothed = []
    running = 0.0
    for index, value in enumerate(values):
        running += value
        if index >= window:
            running -= values[index - window]
        count = min(index + 1, window)
        smoothed.append(running / count)
    return smoothed


def read_algorithm(results_dir, name, template, seed_count, window):
    seed_rows = []
    for seed in range(seed_count):
        path = os.path.join(results_dir, template.format(seed))
        with open(path, "r", newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        if not rows:
            raise ValueError("Training log is empty: {}".format(path))
        seed_rows.append({
            "score": moving_average(
                [float(row["score"]) for row in rows],
                window,
            ),
            "saved": moving_average(
                [float(row["saved_fraction"]) for row in rows],
                window,
            ),
        })

    output = []
    episode_count = len(seed_rows[0]["score"])
    if any(len(seed["score"]) != episode_count for seed in seed_rows):
        raise ValueError(
            "Training logs have different episode counts for {}".format(name)
        )
    for episode in range(episode_count):
        scores = [seed["score"][episode] for seed in seed_rows]
        saved = [seed["saved"][episode] for seed in seed_rows]
        output.append({
            "algorithm": name,
            "episode": episode,
            "mean_score": round(statistics.mean(scores), 6),
            "seed_min_score": round(min(scores), 6),
            "seed_max_score": round(max(scores), 6),
            "mean_saved": round(statistics.mean(saved), 6),
        })
    return output


def read_reference_scores():
    return {
        "random": 6.35,
        "rule": 80.57,
    }


def write_svg(path, rows, window, title, reference_scores, seed_count, phase):
    width = 1100
    height = 750
    left = 85
    right = 40
    top = 55
    bottom = 170
    plot_width = width - left - right
    plot_height = height - top - bottom
    max_episode = max(row["episode"] for row in rows)
    x_axis_max = max_episode + 1
    tick_min = -10
    tick_max = 90
    score_span = tick_max - tick_min

    def x(episode):
        return left + plot_width * episode / x_axis_max

    def y(score):
        return top + plot_height * (tick_max - score) / score_span

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'width="{0}" height="{1}">'.format(width, height),
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="{0}" y="24" text-anchor="middle" '
        'font-family="sans-serif" font-size="18">'
        '{1} (window {2})</text>'.format(width / 2, title, window),
        '<defs><clipPath id="plot-clip"><rect x="{0}" y="{1}" '
        'width="{2}" height="{3}"/></clipPath></defs>'.format(
            left,
            top,
            plot_width,
            plot_height,
        ),
    ]

    for score in range(tick_min, tick_max + 1, 10):
        point_y = y(score)
        lines.append(
            '<line x1="{0}" y1="{1}" x2="{2}" y2="{1}" '
            'stroke="#ddd"/>'.format(left, point_y, left + plot_width)
        )
        lines.append(
            '<text x="{0}" y="{1}" text-anchor="end" '
            'font-family="sans-serif" font-size="12">{2}</text>'.format(
                left - 8,
                point_y + 4,
                int(score),
            )
        )

    tick_step = max(1, x_axis_max // 5)
    for tick in range(0, x_axis_max + 1, tick_step):
        tick_x = x(tick)
        lines.append(
            '<line x1="{0}" y1="{1}" x2="{0}" y2="{2}" '
            'stroke="#eee"/>'.format(tick_x, top, top + plot_height)
        )
        lines.append(
            '<text x="{0}" y="{1}" text-anchor="middle" '
            'font-family="sans-serif" font-size="12">{2}</text>'.format(
                tick_x,
                top + plot_height + 22,
                tick,
            )
        )

    by_algorithm = {}
    for row in rows:
        by_algorithm.setdefault(row["algorithm"], []).append(row)

    reference_colors = {"random": "#555555", "rule": "#111111"}
    for name, score in reference_scores.items():
        reference_y = y(score)
        lines.append(
            '<line x1="{0}" y1="{1}" x2="{2}" y2="{1}" '
            'stroke="{3}" stroke-dasharray="8 5" stroke-width="2"/>'.format(
                left,
                reference_y,
                left + plot_width,
                reference_colors[name],
            )
        )

    legend_items = [
        (name, REPORT_ALGORITHMS.get(name, name), COLORS[name], False)
        for name in by_algorithm
    ]
    legend_items.extend(
        (
            name,
            "{} baseline ({:.2f})".format(name.capitalize(), score),
            reference_colors[name],
            True,
        )
        for name, score in reference_scores.items()
    )
    legend_columns = 4
    legend_item_width = plot_width / legend_columns
    for index, (name, label, color, dashed) in enumerate(legend_items):
        row_index, column_index = divmod(index, legend_columns)
        legend_y = top + plot_height + 76 + row_index * 24
        legend_x = left + column_index * legend_item_width
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        lines.append(
            '<line x1="{0}" y1="{1}" x2="{2}" y2="{1}" '
            'stroke="{3}" stroke-width="3"{4}/>'.format(
                legend_x,
                legend_y,
                legend_x + 25,
                color,
                dash,
            )
        )
        lines.append(
            '<text x="{0}" y="{1}" font-family="sans-serif" '
            'font-size="13" fill="#222">{2}</text>'.format(
                legend_x + 33,
                legend_y + 4,
                label,
            )
        )

    for name, algorithm_rows in by_algorithm.items():
        plotted_rows = [
            row
            for row in algorithm_rows
            if row["episode"] % 10 == 0
            or row["episode"] == algorithm_rows[-1]["episode"]
        ]
        upper = " ".join(
            "{:.1f},{:.1f}".format(
                x(row["episode"]),
                y(row["seed_max_score"]),
            )
            for row in plotted_rows
        )
        lower = " ".join(
            "{:.1f},{:.1f}".format(
                x(row["episode"]),
                y(row["seed_min_score"]),
            )
            for row in reversed(plotted_rows)
        )
        lines.append(
            '<polygon points="{0} {1}" fill="{2}" '
            'fill-opacity="0.10" clip-path="url(#plot-clip)"/>'.format(
                upper,
                lower,
                COLORS[name],
            )
        )
        points = " ".join(
            "{:.1f},{:.1f}".format(
                x(row["episode"]),
                y(row["mean_score"]),
            )
            for row in plotted_rows
        )
        lines.append(
            '<polyline points="{0}" fill="none" stroke="{1}" '
            'stroke-width="2" clip-path="url(#plot-clip)"/>'.format(
                points,
                COLORS[name],
            )
        )

    lines.append(
        '<text x="{0}" y="{1}" text-anchor="middle" '
        'font-family="sans-serif" font-size="14">Training episode</text>'
        .format(left + plot_width / 2, top + plot_height + 48)
    )
    if phase == 5:
        caption_lines = (
            "Smoothed training return; shaded band = min-max across {} training seeds.".format(
                seed_count
            ),
            "Training retains 5% epsilon exploration; n=50 greedy test score was 79.7 (separate evaluation).",
        )
    else:
        caption_lines = (
            "Smoothed training return; shaded band = min-max across {} training seeds.".format(
                seed_count
            ),
            "Training retains 5% epsilon exploration. Local still rises at {}; the 7-point test gap is at that budget.".format(
                x_axis_max
            ),
        )
    for index, caption in enumerate(caption_lines):
        lines.append(
            '<text x="{0}" y="{1}" font-family="sans-serif" '
            'font-size="11" fill="#222">{2}</text>'.format(
                left,
                height - 31 + index * 16,
                caption,
            )
        )
    lines.append("</svg>")
    with open(path, "w", encoding="utf-8") as output:
        output.write("\n".join(lines))


def plot_phase(
    phase,
    results_dir="results",
    seed_count=None,
    window=500,
):
    if phase == 5:
        algorithms = PHASE5_ALGORITHMS
        title = "Phase 5 smoothed training score"
        prefix = "phase5"
        default_seed_count = 5
    elif phase == 6:
        algorithms = PHASE6_ALGORITHMS
        title = "Phase 6 smoothed training score"
        prefix = "phase6"
        default_seed_count = 10
    else:
        raise ValueError("Unknown phase")
    seed_count = default_seed_count if seed_count is None else seed_count

    rows = []
    for name, template in algorithms:
        rows.extend(
            read_algorithm(
                results_dir,
                name,
                template,
                seed_count,
                window,
            )
        )
    csv_path = os.path.join(results_dir, prefix + "_learning_curves.csv")
    fieldnames = [
        "algorithm",
        "episode",
        "mean_score",
        "seed_min_score",
        "seed_max_score",
        "mean_saved",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    plot_dir = os.path.join(results_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    svg_path = os.path.join(plot_dir, prefix + "_learning_curves.svg")
    reference_scores = read_reference_scores()
    write_svg(
        svg_path,
        rows,
        window,
        title,
        reference_scores,
        seed_count,
        phase,
    )
    return csv_path, svg_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=("5", "6", "both"),
        default="both",
    )
    parser.add_argument("--results-dir", default="results")
    parser.add_argument(
        "--seed-count",
        type=int,
        help="Override the default: 5 seeds for Phase 5, 10 for Phase 6.",
    )
    parser.add_argument("--window", type=int, default=500)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    phases = (5, 6) if args.phase == "both" else (int(args.phase),)
    for phase in phases:
        csv_path, svg_path = plot_phase(
            phase,
            args.results_dir,
            args.seed_count,
            args.window,
        )
        print("Wrote", csv_path)
        print("Wrote", svg_path)
