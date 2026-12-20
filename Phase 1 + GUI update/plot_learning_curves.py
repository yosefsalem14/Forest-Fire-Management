import argparse
import csv
import os
import statistics


ALGORITHMS = (
    ("q_learning", "q_learning_td_seed{}_training.csv"),
    ("sarsa", "sarsa_td_seed{}_training.csv"),
    ("n_step_sarsa_n3", "n_step_sarsa_n3_seed{}_training.csv"),
    ("n_step_sarsa_n5", "n_step_sarsa_n5_seed{}_training.csv"),
    ("n_step_sarsa_n7", "n_step_sarsa_n7_seed{}_training.csv"),
    ("n_step_sarsa_n10", "n_step_sarsa_n10_seed{}_training.csv"),
    ("n_step_sarsa_n13", "n_step_sarsa_n13_seed{}_training.csv"),
    ("n_step_sarsa_n20", "n_step_sarsa_n20_seed{}_training.csv"),
    ("n_step_sarsa_n30", "n_step_sarsa_n30_seed{}_training.csv"),
)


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

    episode_count = len(seed_rows[0]["score"])
    output = []
    for episode in range(episode_count):
        output.append({
            "algorithm": name,
            "episode": episode,
            "mean_score": round(
                statistics.mean(
                    seed["score"][episode]
                    for seed in seed_rows
                ),
                6,
            ),
            "mean_saved": round(
                statistics.mean(
                    seed["saved"][episode]
                    for seed in seed_rows
                ),
                6,
            ),
        })
    return output


def write_svg(path, rows, window):
    width = 1000
    height = 600
    left = 180
    right = 30
    top = 40
    bottom = 60
    plot_width = width - left - right
    plot_height = height - top - bottom
    colors = {
        "q_learning": "#1f77b4",
        "sarsa": "#ff7f0e",
        "n_step_sarsa_n3": "#2ca02c",
        "n_step_sarsa_n5": "#d62728",
        "n_step_sarsa_n7": "#9467bd",
        "n_step_sarsa_n10": "#8c564b",
        "n_step_sarsa_n13": "#e377c2",
        "n_step_sarsa_n20": "#bcbd22",
        "n_step_sarsa_n30": "#17becf",
    }
    max_episode = max(row["episode"] for row in rows)
    min_score = min(row["mean_score"] for row in rows)
    max_score = max(row["mean_score"] for row in rows)
    score_span = max_score - min_score or 1.0

    def x(episode):
        return left + plot_width * episode / max_episode

    def y(score):
        return top + plot_height * (max_score - score) / score_span

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="{0}" height="{1}">'.format(
            width,
            height,
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="500" y="24" text-anchor="middle" font-family="sans-serif" '
        'font-size="18">Smoothed training score (window {})</text>'.format(window),
    ]
    for value in range(6):
        score = min_score + score_span * value / 5
        point_y = y(score)
        lines.append(
            '<line x1="{0}" y1="{1}" x2="{2}" y2="{1}" '
            'stroke="#ddd"/>'.format(left, point_y, left + plot_width)
        )
        lines.append(
            '<text x="{0}" y="{1}" text-anchor="end" '
            'font-family="sans-serif" font-size="12">{2:.1f}</text>'.format(
                left - 8,
                point_y + 4,
                score,
            )
        )

    by_algorithm = {}
    for row in rows:
        by_algorithm.setdefault(row["algorithm"], []).append(row)
    legend_names = (
        "q_learning",
        "sarsa",
        "n_step_sarsa_n3",
        "n_step_sarsa_n5",
        "n_step_sarsa_n7",
        "n_step_sarsa_n10",
        "n_step_sarsa_n13",
        "n_step_sarsa_n20",
        "n_step_sarsa_n30",
    )
    for index, name in enumerate(legend_names):
        legend_y = top + 20 + index * 24
        lines.append(
            '<line x1="15" y1="{0}" x2="45" y2="{0}" '
            'stroke="{1}" stroke-width="3"/>'.format(
                legend_y,
                colors[name],
            )
        )
        lines.append(
            '<text x="52" y="{0}" font-family="sans-serif" '
            'font-size="13" fill="{1}">{2}</text>'.format(
                legend_y + 4,
                colors[name],
                name,
            )
        )

    for name, algorithm_rows in by_algorithm.items():
        points = " ".join(
            "{:.1f},{:.1f}".format(
                x(row["episode"]),
                y(row["mean_score"]),
            )
            for row in algorithm_rows
        )
        lines.append(
            '<polyline points="{0}" fill="none" stroke="{1}" '
            'stroke-width="2"/>'.format(points, colors[name])
        )

    lines.append(
        '<text x="500" y="585" text-anchor="middle" '
        'font-family="sans-serif" font-size="14">Training episode</text>'
    )
    lines.append("</svg>")
    with open(path, "w", encoding="utf-8") as output:
        output.write("\n".join(lines))


def plot(results_dir="results", seed_count=5, window=500):
    rows = []
    for name, template in ALGORITHMS:
        rows.extend(
            read_algorithm(
                results_dir,
                name,
                template,
                seed_count,
                window,
            )
        )
    csv_path = os.path.join(results_dir, "learning_curves.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "algorithm",
                "episode",
                "mean_score",
                "mean_saved",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    svg_path = os.path.join(results_dir, "learning_curves.svg")
    write_svg(svg_path, rows, window)
    return csv_path, svg_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed-count", type=int, default=5)
    parser.add_argument("--window", type=int, default=500)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    csv_path, svg_path = plot(
        args.results_dir,
        args.seed_count,
        args.window,
    )
    print("Wrote", csv_path)
    print("Wrote", svg_path)
