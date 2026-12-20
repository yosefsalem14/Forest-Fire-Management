import csv
import os
import statistics
import argparse

import config
from evaluate import evaluate_q_file


ALGORITHMS = (
    ("q_learning", "q_learning_td_seed{}_q.json"),
    ("sarsa", "sarsa_td_seed{}_q.json"),
    ("n_step_sarsa", "n_step_sarsa_n3_seed{}_q.json"),
)


def summarize(seed_count=3, test_number=100, n_step=3):
    os.makedirs("results", exist_ok=True)
    per_seed_path = os.path.join("results", "phase4_test_results.csv")
    summary_path = os.path.join("results", "phase4_summary.csv")
    per_seed_rows = []

    algorithms = (
        ("q_learning", "q_learning_td_seed{}_q.json"),
        ("sarsa", "sarsa_td_seed{}_q.json"),
        ("n_step_sarsa", "n_step_sarsa_n{}_seed{}_q.json".format(n_step, "{}")),
    )
    for algorithm, filename_template in algorithms:
        algorithm_rows = []
        for seed in range(seed_count):
            q_path = os.path.join(
                "results",
                filename_template.format(seed),
            )
            if not os.path.exists(q_path):
                raise FileNotFoundError(q_path)

            episode_rows, summary = evaluate_q_file(
                q_path,
                config.TEST_FIRE_SEEDS[:test_number],
                seed=seed,
            )
            row = {
                "algorithm": algorithm,
                "training_seed": seed,
                "mean_score": round(summary["mean_score"], 6),
                "score_sd": round(summary["score_sd"], 6),
                "mean_saved": round(summary["mean_saved"], 6),
                "saved_sd": round(summary["saved_sd"], 6),
                "mean_steps": round(summary["mean_steps"], 6),
                "episodes": summary["episodes"],
            }
            per_seed_rows.append(row)
            algorithm_rows.append(row)

        scores = [row["mean_score"] for row in algorithm_rows]
        saved = [row["mean_saved"] for row in algorithm_rows]
        steps = [row["mean_steps"] for row in algorithm_rows]

        per_seed_rows.append({
            "algorithm": algorithm,
            "training_seed": "mean_across_{}".format(seed_count),
            "mean_score": round(statistics.mean(scores), 6),
            "score_sd": round(
                statistics.stdev(scores) if len(scores) > 1 else 0.0,
                6,
            ),
            "mean_saved": round(statistics.mean(saved), 6),
            "saved_sd": round(
                statistics.stdev(saved) if len(saved) > 1 else 0.0,
                6,
            ),
            "mean_steps": round(statistics.mean(steps), 6),
            "episodes": test_number * seed_count,
        })

    fieldnames = [
        "algorithm",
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
        writer.writerows(per_seed_rows)

    aggregate_rows = [
        row for row in per_seed_rows
        if str(row["training_seed"]).startswith("mean_across_")
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(aggregate_rows)

    return per_seed_path, summary_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-count", type=int, default=3)
    parser.add_argument("--test-number", type=int, default=100)
    parser.add_argument("--n-step", type=int, default=3)
    args = parser.parse_args()
    per_seed_path, summary_path = summarize(
        seed_count=args.seed_count,
        test_number=args.test_number,
        n_step=args.n_step,
    )
    print("Wrote", per_seed_path)
    print("Wrote", summary_path)
