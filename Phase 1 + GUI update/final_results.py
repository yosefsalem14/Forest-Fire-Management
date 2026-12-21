import csv
import os
import statistics

import config
from evaluate import evaluate_q_file


ALGORITHMS = (
    ("q_learning", "q_learning_td_seed{}_q.json"),
    ("sarsa", "sarsa_td_seed{}_q.json"),
    ("n_step_sarsa_n3", "n_step_sarsa_n3_seed{}_q.json"),
    ("n_step_sarsa_n5", "n_step_sarsa_n5_seed{}_q.json"),
    ("n_step_sarsa_n7", "n_step_sarsa_n7_seed{}_q.json"),
    ("n_step_sarsa_n10", "n_step_sarsa_n10_seed{}_q.json"),
    ("n_step_sarsa_n13", "n_step_sarsa_n13_seed{}_q.json"),
    ("n_step_sarsa_n20", "n_step_sarsa_n20_seed{}_q.json"),
    ("n_step_sarsa_n30", "n_step_sarsa_n30_seed{}_q.json"),
    ("n_step_sarsa_n40", "n_step_sarsa_n40_seed{}_q.json"),
    ("n_step_sarsa_n50", "n_step_sarsa_n50_seed{}_q.json"),
)


def main():
    os.makedirs("results", exist_ok=True)
    per_seed_path = os.path.join("results", "final_test_per_seed.csv")
    summary_path = os.path.join("results", "final_test_summary.csv")
    per_seed_rows = []
    aggregate_rows = []

    test_seeds = config.TEST_FIRE_SEEDS
    for algorithm, filename_template in ALGORITHMS:
        algorithm_rows = []
        for seed in range(5):
            q_path = os.path.join("results", filename_template.format(seed))
            if not os.path.exists(q_path):
                raise FileNotFoundError(q_path)
            _, summary = evaluate_q_file(q_path, test_seeds, seed=seed)
            row = {
                "algorithm": algorithm,
                "training_seed": seed,
                "mean_score": round(summary["mean_score"], 6),
                "score_sd": round(summary["score_sd"], 6),
                "mean_saved": round(summary["mean_saved"], 6),
                "saved_sd": round(summary["saved_sd"], 6),
                "mean_steps": round(summary["mean_steps"], 6),
                "episodes": len(test_seeds),
            }
            per_seed_rows.append(row)
            algorithm_rows.append(row)

        aggregate = {
            "algorithm": algorithm,
            "training_seed": "mean_across_5",
            "mean_score": round(
                statistics.mean(row["mean_score"] for row in algorithm_rows),
                6,
            ),
            "score_sd": round(
                statistics.stdev(row["mean_score"] for row in algorithm_rows),
                6,
            ) if len(algorithm_rows) > 1 else 0.0,
            "mean_saved": round(
                statistics.mean(row["mean_saved"] for row in algorithm_rows),
                6,
            ),
            "saved_sd": round(
                statistics.stdev(row["mean_saved"] for row in algorithm_rows),
                6,
            ) if len(algorithm_rows) > 1 else 0.0,
            "mean_steps": round(
                statistics.mean(row["mean_steps"] for row in algorithm_rows),
                6,
            ),
            "episodes": len(test_seeds) * len(algorithm_rows),
        }
        aggregate_rows.append(aggregate)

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
        writer.writerows(aggregate_rows)

    with open(summary_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(aggregate_rows)

    print("Wrote", per_seed_path)
    print("Wrote", summary_path)


if __name__ == "__main__":
    main()
