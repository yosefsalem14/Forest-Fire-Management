import argparse

import config
from train import train


def main(
    episodes=10000,
    seed_count=5,
    output_dir="results",
    view_mode="local_no_window",
    start_seed=0,
    n_step=50,
):
    if view_mode not in ("full", "local", "local_no_window", "full_window"):
        raise ValueError("Unsupported Phase 6 view mode")
    config.VIEW_MODE = view_mode
    run_names = {
        "full": "n_step_sarsa_n{}_full_10k_seed{}",
        "local": "n_step_sarsa_n{}_local_5x5_10k_seed{}",
        "local_no_window": (
            "n_step_sarsa_n{}_local_no_window_5x5_10k_seed{}"
        ),
        "full_window": "n_step_sarsa_n{}_full_window_10k_seed{}",
    }
    for seed in range(start_seed, start_seed + seed_count):
        train(
            algorithm="n_step_sarsa",
            episodes=episodes,
            alpha=0.1,
            gamma=0.9,
            epsilon_decay=0.9995,
            n_step=n_step,
            training_seed=seed,
            output_dir=output_dir,
            run_name=run_names[view_mode].format(n_step, seed),
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--seed-count", type=int, default=5)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--n-step", type=int, default=50)
    parser.add_argument(
        "--view-mode",
        choices=("full", "local", "local_no_window", "full_window"),
        default="local_no_window",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        args.episodes,
        args.seed_count,
        args.output_dir,
        args.view_mode,
        args.start_seed,
        args.n_step,
    )
