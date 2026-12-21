import argparse
import csv
import os
import statistics


MODE_COLORS = {
    "full": "#1f77b4",
    "full_window": "#7f7f7f",
    "local_no_window": "#9467bd",
    "local": "#d62728",
}


def load_rows(path):
    with open(path, "r", newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def write_summary(rows, path):
    q_rows = [row for row in rows if row["kind"] == "q_table"]
    groups = {}
    for row in q_rows:
        key = (
            row["algorithm"],
            row["view_mode"],
            row["n_step"],
        )
        groups.setdefault(key, []).append(float(row["mean_saved"]))

    summary_rows = []
    for key, values in sorted(groups.items()):
        algorithm, view_mode, n_step = key
        summary_rows.append({
            "algorithm": algorithm,
            "view_mode": view_mode,
            "n_step": n_step,
            "model_count": len(values),
            "mean_saved": round(statistics.mean(values), 6),
            "min_saved": round(min(values), 6),
            "max_saved": round(max(values), 6),
        })

    fieldnames = [
        "algorithm",
        "view_mode",
        "n_step",
        "model_count",
        "mean_saved",
        "min_saved",
        "max_saved",
    ]
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


def write_svg(rows, path):
    q_rows = sorted(
        (
            row
            for row in rows
            if row["kind"] == "q_table"
        ),
        key=lambda row: float(row["mean_saved"]),
    )
    policy_rows = {
        row["kind"]: float(row["mean_saved"])
        for row in rows
        if row["kind"] in ("random", "rule")
    }

    width = 1400
    height = 820
    left = 240
    right = 220
    top = 70
    bottom = 80
    plot_width = width - left - right
    plot_height = height - top - bottom

    def x(index):
        return left + plot_width * index / max(1, len(q_rows) - 1)

    def y(value):
        return top + plot_height * (1.0 - value)

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'width="{0}" height="{1}">'.format(width, height),
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="700" y="28" text-anchor="middle" '
        'font-family="sans-serif" font-size="22">'
        'Quick evaluation: mean saved fraction</text>',
    ]

    for tick in range(0, 11):
        value = tick / 10
        tick_y = y(value)
        lines.append(
            '<line x1="{0}" y1="{1}" x2="{2}" y2="{1}" '
            'stroke="#ddd"/>'.format(left, tick_y, left + plot_width)
        )
        lines.append(
            '<text x="{0}" y="{1}" text-anchor="end" '
            'font-family="sans-serif" font-size="12">{2:.1f}</text>'.format(
                left - 8,
                tick_y + 4,
                value,
            )
        )

    for tick in range(0, len(q_rows) + 1, max(1, len(q_rows) // 5)):
        tick_x = x(tick if tick < len(q_rows) else len(q_rows) - 1)
        lines.append(
            '<line x1="{0}" y1="{1}" x2="{0}" y2="{2}" '
            'stroke="#eee"/>'.format(tick_x, top, top + plot_height)
        )
        lines.append(
            '<text x="{0}" y="{1}" text-anchor="middle" '
            'font-family="sans-serif" font-size="12">{2}</text>'.format(
                tick_x,
                top + plot_height + 24,
                tick,
            )
        )

    reference_colors = {
        "random": "#333333",
        "rule": "#000000",
    }
    for name in ("random", "rule"):
        value = policy_rows[name]
        reference_y = y(value)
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
            '{3} {4:.3f}</text>'.format(
                left + plot_width - 5,
                reference_y - 6,
                reference_colors[name],
                name,
                value,
            )
        )

    for index, row in enumerate(q_rows):
        value = float(row["mean_saved"])
        lines.append(
            '<circle cx="{0:.1f}" cy="{1:.1f}" r="2.2" '
            'fill="{2}" fill-opacity="0.72"/>'.format(
                x(index),
                y(value),
                MODE_COLORS[row["view_mode"]],
            )
        )

    legend_y = top + 10
    for mode, color in MODE_COLORS.items():
        lines.append(
            '<circle cx="18" cy="{0}" r="5" fill="{1}"/>'.format(
                legend_y,
                color,
            )
        )
        lines.append(
            '<text x="30" y="{0}" font-family="sans-serif" '
            'font-size="13">{1}</text>'.format(
                legend_y + 4,
                mode,
            )
        )
        legend_y += 24

    top_rows = q_rows[-10:]
    label_x = left + plot_width + 15
    label_y = top + 10
    lines.append(
        '<text x="{0}" y="{1}" font-family="sans-serif" '
        'font-size="13" font-weight="bold">Top 10 quick scores</text>'.format(
            label_x,
            label_y,
        )
    )
    for row in reversed(top_rows):
        label_y += 25
        short_name = os.path.basename(row["q_file"])
        lines.append(
            '<text x="{0}" y="{1}" font-family="sans-serif" '
            'font-size="11">{2} {3:.3f}</text>'.format(
                label_x,
                label_y,
                short_name,
                float(row["mean_saved"]),
            )
        )

    lines.append(
        '<text x="700" y="785" text-anchor="middle" '
        'font-family="sans-serif" font-size="14">'
        'Q-table index (sorted by quick mean saved)</text>'
    )
    lines.append("</svg>")
    with open(path, "w", encoding="utf-8") as output:
        output.write("\n".join(lines))


def plot(input_path="debugging/quick_eval.csv", output_dir="debugging"):
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.isabs(input_path):
        input_path = os.path.join(project_dir, input_path)
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(project_dir, output_dir)
    rows = load_rows(input_path)
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, "quick_eval_summary.csv")
    svg_path = os.path.join(output_dir, "quick_eval.svg")
    write_summary(rows, summary_path)
    write_svg(rows, svg_path)
    return summary_path, svg_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="debugging/quick_eval.csv",
    )
    parser.add_argument("--output-dir", default="debugging")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary_path, svg_path = plot(args.input, args.output_dir)
    print("Wrote", summary_path)
    print("Wrote", svg_path)
