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


def compare_rows(previous_rows, current_rows):
    previous = {
        (row["kind"], row["q_file"]): row
        for row in previous_rows
    }
    current = {
        (row["kind"], row["q_file"]): row
        for row in current_rows
    }
    output = []

    for key in sorted(current):
        if key not in previous:
            continue
        old = previous[key]
        new = current[key]
        old_saved = float(old["mean_saved"])
        new_saved = float(new["mean_saved"])
        old_score = float(old["mean_score"])
        new_score = float(new["mean_score"])
        old_steps = float(old["mean_steps"])
        new_steps = float(new["mean_steps"])
        saved_delta = new_saved - old_saved
        output.append({
            "kind": new["kind"],
            "q_file": new["q_file"],
            "algorithm": new["algorithm"],
            "view_mode": new["view_mode"],
            "n_step": new["n_step"],
            "training_seed": new["training_seed"],
            "previous_saved": round(old_saved, 6),
            "current_saved": round(new_saved, 6),
            "delta_saved": round(saved_delta, 6),
            "previous_score": round(old_score, 6),
            "current_score": round(new_score, 6),
            "delta_score": round(new_score - old_score, 6),
            "previous_steps": round(old_steps, 6),
            "current_steps": round(new_steps, 6),
            "delta_steps": round(new_steps - old_steps, 6),
            "status": (
                "improved"
                if saved_delta > 0.000001
                else "regressed"
                if saved_delta < -0.000001
                else "unchanged"
            ),
        })
    return output


def write_comparison(rows, path):
    fieldnames = [
        "kind",
        "q_file",
        "algorithm",
        "view_mode",
        "n_step",
        "training_seed",
        "previous_saved",
        "current_saved",
        "delta_saved",
        "previous_score",
        "current_score",
        "delta_score",
        "previous_steps",
        "current_steps",
        "delta_steps",
        "status",
    ]
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(rows, path):
    q_rows = [row for row in rows if row["kind"] == "q_table"]
    groups = {}
    for row in q_rows:
        key = (
            row["algorithm"],
            row["view_mode"],
            row["n_step"],
        )
        groups.setdefault(key, []).append(float(row["delta_saved"]))

    summary_rows = []
    for key, values in sorted(groups.items()):
        algorithm, view_mode, n_step = key
        summary_rows.append({
            "algorithm": algorithm,
            "view_mode": view_mode,
            "n_step": n_step,
            "model_count": len(values),
            "mean_delta_saved": round(statistics.mean(values), 6),
            "median_delta_saved": round(statistics.median(values), 6),
            "min_delta_saved": round(min(values), 6),
            "max_delta_saved": round(max(values), 6),
            "improved": sum(value > 0.000001 for value in values),
            "regressed": sum(value < -0.000001 for value in values),
            "unchanged": sum(abs(value) <= 0.000001 for value in values),
        })

    fieldnames = [
        "algorithm",
        "view_mode",
        "n_step",
        "model_count",
        "mean_delta_saved",
        "median_delta_saved",
        "min_delta_saved",
        "max_delta_saved",
        "improved",
        "regressed",
        "unchanged",
    ]
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


def write_svg(rows, path):
    q_rows = [row for row in rows if row["kind"] == "q_table"]
    status_counts = {
        status: sum(row["status"] == status for row in rows)
        for status in ("improved", "unchanged", "regressed")
    }
    delta_values = [
        float(row["delta_saved"])
        for row in q_rows
    ]
    delta_min = min(-0.1, min(delta_values))
    delta_max = max(0.1, max(delta_values))
    delta_span = delta_max - delta_min
    bin_width = 0.01
    bins = {}
    for value in delta_values:
        bin_index = int((value - delta_min) // bin_width)
        bins[bin_index] = bins.get(bin_index, 0) + 1
    max_count = max(bins.values()) if bins else 1

    width = 1200
    height = 760
    left = 120
    right = 80
    top = 90
    bottom = 90
    plot_width = width - left - right
    plot_height = height - top - bottom

    def delta_x(value):
        return left + plot_width * (value - delta_min) / delta_span

    def count_y(count):
        return top + plot_height * (1.0 - count / max_count)

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'width="{0}" height="{1}">'.format(width, height),
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="600" y="28" text-anchor="middle" '
        'font-family="sans-serif" font-size="22">'
        'Quick evaluation changes</text>',
        '<text x="600" y="52" text-anchor="middle" '
        'font-family="sans-serif" font-size="14">'
        'Current minus previous quick saved fraction</text>',
    ]

    status_y = 110
    status_colors = {
        "improved": "#16A34A",
        "unchanged": "#2563EB",
        "regressed": "#DC2626",
    }
    for status in ("improved", "unchanged", "regressed"):
        count = status_counts[status]
        lines.append(
            '<rect x="{0}" y="{1}" width="{2}" height="24" '
            'fill="{3}"/>'.format(
                left,
                status_y,
                plot_width * count / max(1, len(rows)),
                status_colors[status],
            )
        )
        lines.append(
            '<text x="{0}" y="{1}" font-family="sans-serif" '
            'font-size="14">{2}: {3}</text>'.format(
                left + 8,
                status_y + 17,
                status,
                count,
            )
        )
        status_y += 34

    all_unchanged = status_counts["unchanged"] == len(rows)
    lines.append(
        '<text x="600" y="245" text-anchor="middle" '
        'font-family="sans-serif" font-size="30" '
        'font-weight="bold" fill="#2563EB">'
        '{0}</text>'.format(
            "NO CHANGES DETECTED"
            if all_unchanged
            else "CHANGES DETECTED"
        )
    )
    lines.append(
        '<text x="600" y="278" text-anchor="middle" '
        'font-family="sans-serif" font-size="16">'
        '{0} of {1} results are unchanged</text>'.format(
            status_counts["unchanged"],
            len(rows),
        )
    )

    histogram_top = 330
    histogram_height = 300
    histogram_bottom = histogram_top + histogram_height
    for tick in range(5):
        count = max_count * tick / 4
        tick_y = histogram_bottom - histogram_height * tick / 4
        lines.append(
            '<line x1="{0}" y1="{1}" x2="{2}" y2="{1}" '
            'stroke="#ddd"/>'.format(
                left,
                tick_y,
                left + plot_width,
            )
        )
        lines.append(
            '<text x="{0}" y="{1}" text-anchor="end" '
            'font-family="sans-serif" font-size="12">{2:.0f}</text>'.format(
                left - 8,
                tick_y + 4,
                count,
            )
        )

    for bin_index, count in sorted(bins.items()):
        bin_start = delta_min + bin_index * bin_width
        bar_x = delta_x(bin_start)
        bar_width = plot_width * bin_width / delta_span
        bar_height = histogram_height * count / max_count
        lines.append(
            '<rect x="{0:.1f}" y="{1:.1f}" width="{2:.1f}" '
            'height="{3:.1f}" fill="#2563EB"/>'.format(
                bar_x,
                histogram_bottom - bar_height,
                max(1, bar_width),
                bar_height,
            )
        )

    zero_x = delta_x(0)
    lines.append(
        '<line x1="{0}" y1="{1}" x2="{0}" y2="{2}" '
        'stroke="#000" stroke-dasharray="8 5"/>'.format(
            zero_x,
            histogram_top,
            histogram_bottom,
        )
    )
    for value in (-0.1, -0.05, 0, 0.05, 0.1):
        tick_x = delta_x(value)
        lines.append(
            '<text x="{0}" y="{1}" text-anchor="middle" '
            'font-family="sans-serif" font-size="12">{2:.2f}</text>'.format(
                tick_x,
                histogram_bottom + 24,
                value,
            )
        )
    lines.append(
        '<text x="600" y="690" text-anchor="middle" '
        'font-family="sans-serif" font-size="14">'
        'Delta saved fraction (current - previous)</text>'
    )
    lines.append(
        '<text x="32" y="480" text-anchor="middle" '
        'font-family="sans-serif" font-size="14" '
        'transform="rotate(-90 32 480)">Number of results</text>'
    )
    lines.append("</svg>")
    with open(path, "w", encoding="utf-8") as output:
        output.write("\n".join(lines))


def compare(previous_path, current_path, output_dir="debugging"):
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.isabs(previous_path):
        previous_path = os.path.join(project_dir, previous_path)
    if not os.path.isabs(current_path):
        current_path = os.path.join(project_dir, current_path)
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(project_dir, output_dir)

    rows = compare_rows(
        load_rows(previous_path),
        load_rows(current_path),
    )
    os.makedirs(output_dir, exist_ok=True)
    comparison_path = os.path.join(output_dir, "comparison.csv")
    summary_path = os.path.join(output_dir, "comparison_summary.csv")
    svg_path = os.path.join(output_dir, "comparison.svg")
    write_comparison(rows, comparison_path)
    write_summary(rows, summary_path)
    write_svg(rows, svg_path)
    return comparison_path, summary_path, svg_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--previous",
        default="debugging/pre_fix/quick_eval.csv",
    )
    parser.add_argument(
        "--current",
        default="debugging/current/quick_eval.csv",
    )
    parser.add_argument("--output-dir", default="debugging")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    paths = compare(
        args.previous,
        args.current,
        args.output_dir,
    )
    for path in paths:
        print("Wrote", path)
