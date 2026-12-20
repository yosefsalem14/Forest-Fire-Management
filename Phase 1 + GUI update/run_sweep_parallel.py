import argparse
import csv
import itertools
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import config


AGGREGATE_FIELDS = [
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

PER_SEED_FIELDS = [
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--validation-number", type=int, default=500)
    parser.add_argument("--training-seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        default=os.path.join("results", "sweep"),
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=("q_learning", "sarsa", "n_step_sarsa"),
        default=("q_learning", "sarsa", "n_step_sarsa"),
    )
    parser.add_argument(
        "--max-settings-per-algorithm",
        type=int,
        default=0,
        help="Limit 1-step settings per algorithm; 0 means all settings.",
    )
    return parser.parse_args()


def setting_key(row):
    return (
        row["algorithm"],
        int(row["n_step"]),
        float(row["alpha"]),
        float(row["gamma"]),
        float(row["epsilon_decay"]),
    )


def sample_sd(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def run_one_setting(
    algorithm,
    n_step,
    alpha,
    gamma,
    epsilon_decay,
    episodes,
    training_seed_count,
    validation_number,
    output_dir,
):
    seed_summaries = []
    seed_rows = []

    for training_seed in range(training_seed_count):
        run_name = "{}_n{}_a{}_g{}_e{}_seed{}".format(
            algorithm,
            n_step,
            str(alpha).replace(".", "p"),
            str(gamma).replace(".", "p"),
            str(epsilon_decay).replace(".", "p"),
            training_seed,
        )
        q_path = os.path.join(output_dir, run_name + "_q.json")

        if not os.path.exists(q_path):
            train_command = [
                sys.executable,
                "train.py",
                "--algorithm",
                algorithm,
                "--episodes",
                str(episodes),
                "--alpha",
                str(alpha),
                "--gamma",
                str(gamma),
                "--epsilon-decay",
                str(epsilon_decay),
                "--n-step",
                str(n_step),
                "--training-seed",
                str(training_seed),
                "--backend",
                "dict",
                "--output-dir",
                output_dir,
                "--run-name",
                run_name,
            ]
            subprocess.run(
                train_command,
                cwd=os.getcwd(),
                check=True,
                stdout=subprocess.DEVNULL,
            )

        if not os.path.exists(q_path):
            raise FileNotFoundError(
                "Missing Q-table after training: {}".format(q_path)
            )

        episode_output = os.path.join(
            output_dir,
            "{}_n{}_seed{}_episodes.csv".format(
                algorithm,
                n_step,
                training_seed,
            ),
        )
        evaluate_command = [
            sys.executable,
            "evaluate.py",
            q_path,
            "--number",
            str(validation_number),
            "--first-seed",
            "500",
            "--output",
            episode_output,
        ]
        subprocess.run(
            evaluate_command,
            cwd=os.getcwd(),
            check=True,
            stdout=subprocess.DEVNULL,
        )

        with open(episode_output, newline="", encoding="utf-8") as source:
            seed_rows.extend(
                {
                    "algorithm": algorithm,
                    "n_step": n_step,
                    "alpha": alpha,
                    "gamma": gamma,
                    "epsilon_decay": epsilon_decay,
                    "training_seed": training_seed,
                    **row,
                }
                for row in csv.DictReader(source)
            )

        with open(episode_output, newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
            scores = [float(row["score"]) for row in rows]
            saved = [float(row["saved_fraction"]) for row in rows]
            steps = [float(row["steps"]) for row in rows]
            seed_summaries.append({
                "mean_score": statistics.mean(scores),
                "mean_saved": statistics.mean(saved),
                "mean_steps": statistics.mean(steps),
            })

    scores = [row["mean_score"] for row in seed_summaries]
    saved = [row["mean_saved"] for row in seed_summaries]
    steps = [row["mean_steps"] for row in seed_summaries]

    aggregate_row = {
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
    return aggregate_row, seed_rows


def load_existing(sweep_path, episodes, validation_number):
    if not os.path.exists(sweep_path):
        return [], set()

    with open(sweep_path, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))

    completed_keys = set()
    valid_rows = []
    for row in rows:
        if int(row["episodes"]) != episodes:
            raise ValueError(
                "Existing sweep used {} episodes; requested {}. "
                "Delete the sweep folder or use matching episodes.".format(
                    row["episodes"],
                    episodes,
                )
            )
        if int(row["validation_episodes"]) != validation_number:
            raise ValueError(
                "Existing sweep used {} validation episodes; requested {}. "
                "Delete the sweep folder or use matching validation episodes.".format(
                    row["validation_episodes"],
                    validation_number,
                )
            )
        valid_rows.append(row)
        completed_keys.add(setting_key(row))
    return valid_rows, completed_keys


def main():
    args = parse_args()
    if args.training_seeds < 1 or args.training_seeds > 5:
        raise ValueError("--training-seeds must be between 1 and 5")

    os.makedirs(args.output_dir, exist_ok=True)
    sweep_path = os.path.join(args.output_dir, "phase5_validation_sweep.csv")
    per_seed_path = os.path.join(
        args.output_dir,
        "phase5_validation_seed_rows.csv",
    )

    existing_rows, completed_keys = load_existing(
        sweep_path,
        args.episodes,
        args.validation_number,
    )

    base_settings = list(itertools.product(
        config.ALPHA_VALUES,
        config.GAMMA_VALUES,
        config.EPSILON_DECAYS,
    ))
    if args.max_settings_per_algorithm > 0:
        base_settings = base_settings[:args.max_settings_per_algorithm]

    work = []
    for algorithm in args.algorithms:
        if algorithm == "n_step_sarsa":
            continue
        work.extend(
            (algorithm, 1, alpha, gamma, epsilon_decay)
            for alpha, gamma, epsilon_decay in base_settings
        )

    work = [
        item for item in work
        if (
            item[0],
            item[1],
            item[2],
            item[3],
            item[4],
        ) not in completed_keys
    ]

    aggregate_output_exists = os.path.exists(sweep_path)
    aggregate_output = open(
        sweep_path,
        "a" if aggregate_output_exists else "w",
        newline="",
        encoding="utf-8",
    )
    aggregate_writer = csv.DictWriter(
        aggregate_output,
        fieldnames=AGGREGATE_FIELDS,
    )
    if not aggregate_output_exists:
        aggregate_writer.writeheader()

    per_seed_output_exists = os.path.exists(per_seed_path)
    per_seed_output = open(
        per_seed_path,
        "a" if per_seed_output_exists else "w",
        newline="",
        encoding="utf-8",
    )
    per_seed_writer = csv.DictWriter(
        per_seed_output,
        fieldnames=PER_SEED_FIELDS,
    )
    if not per_seed_output_exists:
        per_seed_writer.writeheader()

    aggregate_rows = list(existing_rows)
    worker_count = args.workers or max(1, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(
                run_one_setting,
                algorithm,
                n_step,
                alpha,
                gamma,
                epsilon_decay,
                args.episodes,
                args.training_seeds,
                args.validation_number,
                args.output_dir,
            ): (algorithm, n_step)
            for algorithm, n_step, alpha, gamma, epsilon_decay in work
        }
        for future in as_completed(futures):
            row, seed_rows = future.result()
            key = setting_key(row)
            if key not in completed_keys:
                aggregate_writer.writerow(row)
                aggregate_output.flush()
                per_seed_writer.writerows(seed_rows)
                per_seed_output.flush()
                completed_keys.add(key)
                aggregate_rows.append(row)
                print(
                    "{} n={} alpha={} gamma={} epsilon_decay={} score={:.3f}".format(
                        row["algorithm"],
                        row["n_step"],
                        row["alpha"],
                        row["gamma"],
                        row["epsilon_decay"],
                        row["mean_score"],
                    )
                )

    sarasa_rows = [
        row for row in aggregate_rows
        if row["algorithm"] == "sarsa"
    ]

    if "n_step_sarsa" in args.algorithms:
        if not sarasa_rows:
            raise ValueError(
                "n-step sweep requires SARSA in --algorithms"
            )
        best_sarsa = max(
            sarasa_rows,
            key=lambda row: float(row["mean_score"]),
        )
        nstep_work = [
            (
                "n_step_sarsa",
                n,
                float(best_sarsa["alpha"]),
                float(best_sarsa["gamma"]),
                float(best_sarsa["epsilon_decay"]),
            )
            for n in (3, 5, 7, 10, 13, 20, 30)
        ]
        nstep_work = [
            item for item in nstep_work
            if (
                item[0],
                item[1],
                item[2],
                item[3],
                item[4],
            ) not in completed_keys
        ]
        with ThreadPoolExecutor(max_workers=min(2, worker_count)) as executor:
            futures = {
                executor.submit(
                    run_one_setting,
                    algorithm,
                    n_step,
                    alpha,
                    gamma,
                    epsilon_decay,
                    args.episodes,
                    args.training_seeds,
                    args.validation_number,
                    args.output_dir,
                ): (algorithm, n_step)
                for algorithm, n_step, alpha, gamma, epsilon_decay in nstep_work
            }
            for future in as_completed(futures):
                row, seed_rows = future.result()
                key = setting_key(row)
                if key not in completed_keys:
                    aggregate_writer.writerow(row)
                    aggregate_output.flush()
                    per_seed_writer.writerows(seed_rows)
                    per_seed_output.flush()
                    completed_keys.add(key)
                    aggregate_rows.append(row)

    aggregate_output.close()
    per_seed_output.close()

    aggregate_rows.sort(
        key=lambda row: (
            row["algorithm"],
            -float(row["mean_score"]),
            -float(row["mean_saved"]),
        )
    )
    with open(sweep_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=AGGREGATE_FIELDS)
        writer.writeheader()
        writer.writerows(aggregate_rows)

    print("Wrote", sweep_path)
    print("Wrote", per_seed_path)


if __name__ == "__main__":
    main()
