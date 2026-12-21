import argparse
from concurrent.futures import ThreadPoolExecutor

from train import train


FINAL_SETTINGS = (
    ("q_learning", 1, 0.05, 0.9, 0.9995),
    ("sarsa", 1, 0.05, 0.9, 0.9995),
    ("n_step_sarsa", 3, 0.02, 0.9, 0.9995),
    ("n_step_sarsa", 5, 0.05, 0.9, 0.9995),
    ("n_step_sarsa", 7, 0.05, 0.9, 0.9995),
    ("n_step_sarsa", 10, 0.05, 0.9, 0.9995),
    ("n_step_sarsa", 13, 0.1, 0.9, 0.9995),
    ("n_step_sarsa", 20, 0.1, 0.9, 0.9995),
    ("n_step_sarsa", 30, 0.1, 0.9, 0.9995),
    ("n_step_sarsa", 40, 0.05, 0.9, 0.9995),
    ("n_step_sarsa", 50, 0.1, 0.9, 0.9995),
)


def run_name(algorithm, n_step, seed):
    if algorithm == "q_learning":
        return "q_learning_td_seed{}".format(seed)
    if algorithm == "sarsa":
        return "sarsa_td_seed{}".format(seed)
    return "n_step_sarsa_n{}_seed{}".format(n_step, seed)


def train_one(
    algorithm,
    n_step,
    alpha,
    gamma,
    epsilon_decay,
    seed,
    output_dir,
):
    train(
        algorithm=algorithm,
        episodes=10000,
        alpha=alpha,
        gamma=gamma,
        epsilon_decay=epsilon_decay,
        n_step=n_step,
        training_seed=seed,
        output_dir=output_dir,
        run_name=run_name(algorithm, n_step, seed),
    )


def main(seed_count=5, workers=8, output_dir="results"):
    work = [
        (algorithm, n_step, alpha, gamma, epsilon_decay, seed)
        for algorithm, n_step, alpha, gamma, epsilon_decay in FINAL_SETTINGS
        for seed in range(seed_count)
    ]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                train_one,
                algorithm,
                n_step,
                alpha,
                gamma,
                epsilon_decay,
                seed,
                output_dir,
            )
            for algorithm, n_step, alpha, gamma, epsilon_decay, seed in work
        ]
        for future in futures:
            future.result()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-count", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", default="results")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args.seed_count, args.workers, args.output_dir)
