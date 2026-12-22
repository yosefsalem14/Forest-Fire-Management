import csv
import os
import statistics

import config
from evaluate import evaluate_q_file


T_CRITICAL_95_DF_9 = 2.262


def main():
    os.makedirs("results", exist_ok=True)
    per_seed_path = os.path.join(
        "results",
        "phase6_full_vs_local_per_seed.csv",
    )
    summary_path = os.path.join(
        "results",
        "phase6_full_vs_local_summary.csv",
    )
    difference_path = os.path.join(
        "results",
        "phase6_full_vs_local_difference.csv",
    )
    variants = (
        (
            "full",
            "n_step_sarsa_n50_full_10k_seed{}_q.json",
            "full",
        ),
        (
            "local_no_window_5x5",
            "n_step_sarsa_n50_local_no_window_5x5_10k_seed{}_q.json",
            "local_no_window",
        ),
    )
    rows = []
    summaries = []
    seed_counts = {
        "full": 10,
        "local_no_window_5x5": 10,
    }

    for name, template, view_mode in variants:
        seed_rows = []
        for seed in range(seed_counts[name]):
            q_path = os.path.join("results", template.format(seed))
            if not os.path.exists(q_path):
                raise FileNotFoundError(q_path)
            config.VIEW_MODE = view_mode
            _, summary = evaluate_q_file(
                q_path,
                config.TEST_FIRE_SEEDS,
                seed=seed,
            )
            row = {
                "view": name,
                "training_seed": seed,
                "mean_score": round(summary["mean_score"], 6),
                "score_sd": round(summary["score_sd"], 6),
                "mean_saved": round(summary["mean_saved"], 6),
                "saved_sd": round(summary["saved_sd"], 6),
                "mean_steps": round(summary["mean_steps"], 6),
                "episodes": len(config.TEST_FIRE_SEEDS),
            }
            rows.append(row)
            seed_rows.append(row)

        summaries.append({
            "view": name,
            "training_seed": "mean_across_{}".format(seed_counts[name]),
            "mean_score": round(
                statistics.mean(row["mean_score"] for row in seed_rows),
                6,
            ),
            "score_sd": round(
                statistics.stdev(row["mean_score"] for row in seed_rows),
                6,
            ),
            "mean_saved": round(
                statistics.mean(row["mean_saved"] for row in seed_rows),
                6,
            ),
            "saved_sd": round(
                statistics.stdev(row["mean_saved"] for row in seed_rows),
                6,
            ),
            "mean_steps": round(
                statistics.mean(row["mean_steps"] for row in seed_rows),
                6,
            ),
            "episodes": len(config.TEST_FIRE_SEEDS) * seed_counts[name],
        })

    full_rows = [
        row for row in rows
        if row["view"] == "full"
    ]
    local_rows = [
        row for row in rows
        if row["view"] == "local_no_window_5x5"
    ]
    paired = [
        full["mean_saved"] - local["mean_saved"]
        for full, local in zip(full_rows, local_rows)
    ]
    if len(paired) != 10:
        raise ValueError(
            "The Phase 6 confidence interval requires 10 matched training seeds."
        )
    difference_mean = statistics.mean(paired)
    difference_se = (
        statistics.stdev(paired) / (len(paired) ** 0.5)
        if len(paired) > 1
        else 0.0
    )
    difference_row = {
        "comparison": "full_minus_local_no_window_5x5",
        "seed_count": len(paired),
        "mean_saved_difference": round(difference_mean, 6),
        "difference_sd": round(statistics.stdev(paired), 6),
        "difference_se": round(difference_se, 6),
        "ci_low": round(
            difference_mean - T_CRITICAL_95_DF_9 * difference_se,
            6,
        ),
        "ci_high": round(
            difference_mean + T_CRITICAL_95_DF_9 * difference_se,
            6,
        ),
    }

    fieldnames = [
        "view",
        "training_seed",
        "mean_score",
        "score_sd",
        "mean_saved",
        "saved_sd",
        "mean_steps",
        "episodes",
    ]
    with open(per_seed_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerows(summaries)

    with open(summary_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)

    difference_fieldnames = [
        "comparison",
        "seed_count",
        "mean_saved_difference",
        "difference_sd",
        "difference_se",
        "ci_low",
        "ci_high",
    ]
    with open(difference_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=difference_fieldnames)
        writer.writeheader()
        writer.writerow(difference_row)

    print("Wrote", per_seed_path)
    print("Wrote", summary_path)
    print("Wrote", difference_path)


if __name__ == "__main__":
    main()
