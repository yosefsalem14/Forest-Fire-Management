import argparse
import csv
import os
import itertools
import statistics

import config
from evaluate import evaluate_q_file
from train import train


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--validation-number", type=int, default=500)
    parser.add_argument("--training-seeds", type=int, default=3)
    parser.add_argument(
        "--output-dir",
        default=os.path.join("results", "sweep"),
        help="Directory for sweep CSV files and Q-tables",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=("q_learning", "sarsa", "n_step_sarsa"),
        default=("q_learning", "sarsa", "n_step_sarsa"),
    )
    return parser.parse_args()


def run_sweep(
    episodes=10000,
    validation_number=500,
    training_seed_count=3,
    algorithms=("q_learning", "sarsa", "n_step_sarsa"),
    output_dir=None,
):
    if training_seed_count < 1 or training_seed_count > 5:
        raise ValueError("--training-seeds must be between 1 and 5")

    sweep_dir = output_dir or os.path.join("results", "sweep")
    os.makedirs(sweep_dir, exist_ok=True)
    sweep_path = os.path.join(sweep_dir, "phase5_validation_sweep.csv")
    validation_seeds = config.VALIDATION_FIRE_SEEDS[:validation_number]
    rows = []
    per_seed_path = os.path.join(sweep_dir, "phase5_validation_seed_rows.csv")
    per_seed_fieldnames = [
        "algorithm",
        "n_step",
        "alpha",
        "gamma",
        "epsilon_decay",
        "training_seed",
        "q_file",
        "fire_seed",
        "score",
        "saved_fraction",
        "steps",
    ]

    fieldnames = [
        "algorithm",
        "n_step",
        "alpha",
        "gamma",
        "epsilon_decay",
        "episodes",
        "training_seeds",
        "validation_episodes",
        "mean_saved",
        "saved_sd",
        "mean_score",
        "score_sd",
        "mean_steps",
        "steps_sd",
    ]
    with open(sweep_path, "w", newline="", encoding="utf-8") as sweep_output, open(
        per_seed_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as seed_output:
        writer = csv.DictWriter(sweep_output, fieldnames=fieldnames)
        writer.writeheader()
        seed_writer = csv.DictWriter(
            seed_output,
            fieldnames=per_seed_fieldnames,
        )
        seed_writer.writeheader()

        def run_setting(algorithm, n_step, alpha, gamma, epsilon_decay):
            setting_rows = []
            for training_seed in range(training_seed_count):
                run_name = "{}_n{}_a{}_g{}_e{}_seed{}".format(
                    algorithm,
                    n_step,
                    str(alpha).replace(".", "p"),
                    str(gamma).replace(".", "p"),
                    str(epsilon_decay).replace(".", "p"),
                    training_seed,
                )
                _, q_path = train(
                    algorithm=algorithm,
                    episodes=episodes,
                    alpha=alpha,
                    gamma=gamma,
                    epsilon_decay=epsilon_decay,
                    n_step=n_step,
                    training_seed=training_seed,
                    output_dir=sweep_dir,
                    run_name=run_name,
                )
                episode_rows, summary = evaluate_q_file(
                    q_path,
                    validation_seeds,
                    seed=training_seed,
                )
                setting_rows.append(summary)
                for episode_row in episode_rows:
                    seed_writer.writerow({
                        "algorithm": algorithm,
                        "n_step": n_step,
                        "alpha": alpha,
                        "gamma": gamma,
                        "epsilon_decay": epsilon_decay,
                        "training_seed": training_seed,
                        "q_file": episode_row["q_file"],
                        "fire_seed": episode_row["fire_seed"],
                        "score": episode_row["score"],
                        "saved_fraction": episode_row["saved_fraction"],
                        "steps": episode_row["steps"],
                    })
                seed_output.flush()

            saved = [row["mean_saved"] for row in setting_rows]
            scores = [row["mean_score"] for row in setting_rows]
            steps = [row["mean_steps"] for row in setting_rows]
            def sample_sd(values):
                return statistics.stdev(values) if len(values) > 1 else 0.0
            row = {
                "algorithm": algorithm,
                "n_step": n_step,
                "alpha": alpha,
                "gamma": gamma,
                "epsilon_decay": epsilon_decay,
                "episodes": episodes,
                "training_seeds": training_seed_count,
                "validation_episodes": validation_number,
                "mean_saved": round(statistics.mean(saved), 6),
                "saved_sd": round(sample_sd(saved), 6),
                "mean_score": round(statistics.mean(scores), 6),
                "score_sd": round(sample_sd(scores), 6),
                "mean_steps": round(statistics.mean(steps), 6),
                "steps_sd": round(sample_sd(steps), 6),
            }
            writer.writerow(row)
            sweep_output.flush()
            rows.append(row)
            print(
                "{} n={} alpha={} gamma={} epsilon_decay={} saved={:.3f} sd={:.3f}".format(
                    algorithm,
                    n_step,
                    alpha,
                    gamma,
                    epsilon_decay,
                    row["mean_saved"],
                    row["saved_sd"],
                )
            )

        for algorithm in algorithms:
            if algorithm == "n_step_sarsa":
                continue
            for alpha, gamma, epsilon_decay in itertools.product(
                config.ALPHA_VALUES,
                config.GAMMA_VALUES,
                config.EPSILON_DECAYS,
            ):
                run_setting(
                    algorithm,
                    1,
                    alpha,
                    gamma,
                    epsilon_decay,
                )

        if "n_step_sarsa" in algorithms:
            completed_sarsa_rows = [
                row for row in rows
                if row["algorithm"] == "sarsa"
            ]
            if not completed_sarsa_rows:
                raise ValueError(
                    "n-step sweep requires SARSA to be included in --algorithms"
                )
            best_sarsa = max(
                completed_sarsa_rows,
                key=lambda row: row["mean_score"],
            )
            for n_step in (3, 5, 7, 10, 13, 20, 30):
                run_setting(
                    "n_step_sarsa",
                    n_step,
                    best_sarsa["alpha"],
                    best_sarsa["gamma"],
                    best_sarsa["epsilon_decay"],
                )

    rows.sort(
        key=lambda row: (
            row["algorithm"],
            -row["mean_score"],
            -row["mean_saved"],
        )
    )
    return sweep_path, rows


if __name__ == "__main__":
    args = parse_args()
    path, rows = run_sweep(
        args.episodes,
        args.validation_number,
        args.training_seeds,
        tuple(args.algorithms),
        args.output_dir,
    )
    print("Wrote", path)
