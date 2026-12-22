import argparse
from concurrent.futures import ThreadPoolExecutor

from train import train


def train_one(training_seed, episodes, gamma, map_seeds, output_dir, grid_size):
    return train(
        algorithm="n_step_sarsa",
        episodes=episodes,
        alpha=0.1,
        gamma=gamma,
        epsilon_decay=0.9995,
        n_step=50,
        training_seed=training_seed,
        output_dir=output_dir,
        run_name="phase7_n50_seed{}".format(training_seed),
        map_seeds=map_seeds,
        random_agent_start=True,
        grid_size=grid_size,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train the existing n=50 setting on randomized maps and starts."
        )
    )
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--training-seeds", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--first-map-seed", type=int, default=3000)
    parser.add_argument("--map-count", type=int, default=20)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--grid-size", type=int, default=6)
    parser.add_argument("--output-dir", default="results/phase7_training")
    args = parser.parse_args()
    if min(
        args.episodes,
        args.training_seeds,
        args.map_count,
        args.workers,
    ) <= 0:
        parser.error("episodes, training-seeds, map-count, and workers must be positive")
    if args.grid_size < 6:
        parser.error("grid-size must be at least 6")
    if not 0.0 <= args.gamma <= 1.0:
        parser.error("gamma must be between 0 and 1")
    return args


def main():
    args = parse_args()
    map_seeds = tuple(
        range(args.first_map_seed, args.first_map_seed + args.map_count)
    )
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                train_one,
                seed,
                args.episodes,
                args.gamma,
                map_seeds,
                args.output_dir,
                args.grid_size,
            )
            for seed in range(args.training_seeds)
        ]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
