import argparse
import csv
import os
import statistics


PHASE5_ALGORITHMS = (
    ("q_learning", "q_learning_td_seed{}_training.csv"),
    ("sarsa", "sarsa_td_seed{}_training.csv"),
    ("n_step_sarsa_n3", "n_step_sarsa_n3_seed{}_training.csv"),
    ("n_step_sarsa_n5", "n_step_sarsa_n5_seed{}_training.csv"),
    ("n_step_sarsa_n7", "n_step_sarsa_n7_seed{}_training.csv"),
    ("n_step_sarsa_n10", "n_step_sarsa_n10_seed{}_training.csv"),
    ("n_step_sarsa_n13", "n_step_sarsa_n13_seed{}_training.csv"),
    ("n_step_sarsa_n20", "n_step_sarsa_n20_seed{}_training.csv"),
    ("n_step_sarsa_n30", "n_step_sarsa_n30_seed{}_training.csv"),
    ("n_step_sarsa_n40", "n_step_sarsa_n40_seed{}_training.csv"),
    ("n_step_sarsa_n50", "n_step_sarsa_n50_seed{}_training.csv"),
)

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
    "sarsa": "#ff7f0e",
    "n_step_sarsa_n3": "#2ca02c",
    "n_step_sarsa_n5": "#d62728",
    "n_step_sarsa_n7": "#9467bd",
    "n_step_sarsa_n10": "#8c564b",
    "n_step_sarsa_n13": "#e377c2",
    "n_step_sarsa_n20": "#bcbd22",
    "n_step_sarsa_n30": "#17becf",
    "n_step_sarsa_n40": "#aec7e8",
    "n_step_sarsa_n50": "#ffbb78",
    "n_step_sarsa_n50_full": "#1f77b4",
    "n_step_sarsa_n50_local_no_window_5x5": "#9467bd",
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


def read_reference_scores(results_dir):
    path = os.path.join(results_dir, "phase2_baselines.csv")
    with open(path, "r", newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    policy_scores = {}
    for policy in ("random", "rule_based"):
        policy_scores[policy] = statistics.mean(
            float(row["score"])
            for row in rows
            if row["policy"] == policy
        )
    return {
        "random": policy_scores["random"],
        "rule": policy_scores["rule_based"],
    }


def write_svg(path, rows, window, title, reference_scores):
    width = 1000
    height = 600
    left = 180
    right = 30
    top = 40
    bottom = 60
    plot_width = width - left - right
    plot_height = height - top - bottom
    max_episode = max(row["episode"] for row in rows)
    x_axis_max = max_episode + 1
    score_values = [
        value
        for row in rows
        for value in (
            row["mean_score"],
            row["seed_min_score"],
            row["seed_max_score"],
        )
    ] + list(reference_scores.values())
    tick_min = int(min(score_values) // 10) * 10
    tick_max = int(max(score_values) // 10 + 1) * 10
    score_span = tick_max - tick_min

    def x(episode):
        return left + plot_width * episode / x_axis_max

    def y(score):
        return top + plot_height * (tick_max - score) / score_span

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'width="{0}" height="{1}">'.format(width, height),
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="500" y="24" text-anchor="middle" '
        'font-family="sans-serif" font-size="18">'
        '{0} (window {1})</text>'.format(title, window),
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

    reference_colors = {
        "random": "#333333",
        "rule": "#000000",
    }
    for name, score in reference_scores.items():
        reference_y = y(score)
        lines.append(
            '<line x1="{0}" y1="{1}" x2="{2}" y2="{1}" '
            'stroke="{3}" stroke-dasharray="8 5"/>'.format(
                left,
                reference_y,
                left + plot_width,
                reference_colors[name],
            )
        )
        lines.append(
            '<text x="{0}" y="{1}" text-anchor="end" '
            'font-family="sans-serif" font-size="12" fill="{2}">'
            '{3} {4:.2f}</text>'.format(
                left + plot_width - 5,
                reference_y - 5,
                reference_colors[name],
                name,
                score,
            )
        )

    by_algorithm = {}
    for row in rows:
        by_algorithm.setdefault(row["algorithm"], []).append(row)
    legend_names = list(by_algorithm)
    for index, name in enumerate(legend_names):
        legend_y = top + 20 + index * 24
        lines.append(
            '<line x1="15" y1="{0}" x2="45" y2="{0}" '
            'stroke="{1}" stroke-width="3"/>'.format(
                legend_y,
                COLORS[name],
            )
        )
        lines.append(
            '<text x="52" y="{0}" font-family="sans-serif" '
            'font-size="13" fill="{1}">{2}</text>'.format(
                legend_y + 4,
                COLORS[name],
                name,
            )
        )

    for name, algorithm_rows in by_algorithm.items():
        upper = " ".join(
            "{:.1f},{:.1f}".format(
                x(row["episode"]),
                y(row["seed_max_score"]),
            )
            for row in algorithm_rows
        )
        lower = " ".join(
            "{:.1f},{:.1f}".format(
                x(row["episode"]),
                y(row["seed_min_score"]),
            )
            for row in reversed(algorithm_rows)
        )
        lines.append(
            '<polygon points="{0} {1}" fill="{2}" '
            'fill-opacity="0.10"/>'.format(upper, lower, COLORS[name])
        )
        points = " ".join(
            "{:.1f},{:.1f}".format(
                x(row["episode"]),
                y(row["mean_score"]),
            )
            for row in algorithm_rows
        )
        lines.append(
            '<polyline points="{0}" fill="none" stroke="{1}" '
            'stroke-width="2"/>'.format(points, COLORS[name])
        )

    lines.append(
        '<text x="500" y="585" text-anchor="middle" '
        'font-family="sans-serif" font-size="14">Training episode</text>'
    )
    lines.append("</svg>")
    with open(path, "w", encoding="utf-8") as output:
        output.write("\n".join(lines))


def plot_phase(
    phase,
    results_dir="results",
    seed_count=5,
    window=500,
):
    if phase == 5:
        algorithms = PHASE5_ALGORITHMS
        title = "Phase 5 smoothed training score"
        prefix = "phase5"
    elif phase == 6:
        algorithms = PHASE6_ALGORITHMS
        title = "Phase 6 smoothed training score"
        prefix = "phase6"
    else:
        raise ValueError("Unknown phase")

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

    svg_path = os.path.join(results_dir, prefix + "_learning_curves.svg")
    reference_scores = read_reference_scores(results_dir)
    write_svg(svg_path, rows, window, title, reference_scores)
    return csv_path, svg_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=("5", "6", "both"),
        default="both",
    )
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed-count", type=int, default=5)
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
