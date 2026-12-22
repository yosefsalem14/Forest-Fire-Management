import argparse
import csv
import os
import statistics
from concurrent.futures import ThreadPoolExecutor

import config
from phase8_evaluate import evaluate_policy
from train_plane import train_model


DEFAULT_GRID = (
    (5, 0.1),
    (5, 0.3),
    (13, 0.1),
    (13, 0.3),
)


def tune(
    episodes=5000,
    training_seeds=3,
    gamma=0.95,
    epsilon_decay=0.9995,
    output_dir="results/phase8_tuning",
    map_seed=config.DEFAULT_MAP_SEED,
    movement_tick_cost=1.0,
    grid_size=6,
    map_seeds=None,
    validation_map_seeds=None,
):
    results = []
    for n_step, alpha in DEFAULT_GRID:
        setting_dir = os.path.join(
            output_dir,
            "n{}_a{}".format(n_step, format(alpha, "g")),
        )
        with ThreadPoolExecutor(max_workers=training_seeds) as executor:
            futures = [
                executor.submit(
                    train_model,
                    seed,
                    episodes,
                    n_step,
                    alpha,
                    gamma,
                    epsilon_decay,
                    setting_dir,
                    map_seed,
                    movement_tick_cost,
                    grid_size,
                    map_seeds,
                )
                for seed in range(training_seeds)
            ]
            trained = [future.result() for future in futures]

        validation = []
        for model in trained:
            rows, summary = evaluate_policy(
                "plane_q",
                config.VALIDATION_FIRE_SEEDS,
                q_file=model["q_file"],
                seed=model["training_seed"],
                map_seed=map_seed,
                movement_tick_cost=movement_tick_cost,
                grid_size=grid_size,
                map_seeds=validation_map_seeds,
            )
            del rows
            validation.append({
                "seed": model["training_seed"],
                "summary": summary,
                "state_count": model["state_count"],
            })

        seed_means = [
            item["summary"]["mean_saved"]
            for item in validation
        ]
        result = {
            "n_step": n_step,
            "alpha": alpha,
            "gamma": gamma,
            "epsilon_decay": epsilon_decay,
            "movement_tick_cost": movement_tick_cost,
            "grid_size": grid_size,
            "training_map_count": len(
                map_seeds if map_seeds is not None else (map_seed,)
            ),
            "validation_map_count": len(
                validation_map_seeds
                if validation_map_seeds is not None
                else (map_seed,)
            ),
            "episodes_per_seed": episodes,
            "training_seeds": training_seeds,
            "validation_mean_saved": statistics.mean(seed_means),
            "validation_sd_across_seeds": (
                statistics.stdev(seed_means)
                if len(seed_means) > 1
                else 0.0
            ),
            "validation_min_seed_saved": min(seed_means),
            "validation_max_seed_saved": max(seed_means),
            "mean_actions": statistics.mean(
                item["summary"]["mean_actions"]
                for item in validation
            ),
            "mean_ticks": statistics.mean(
                item["summary"]["mean_ticks"]
                for item in validation
            ),
            "mean_water_used": statistics.mean(
                item["summary"]["mean_water_used"]
                for item in validation
            ),
            "mean_state_count": statistics.mean(
                item["state_count"]
                for item in validation
            ),
            "max_state_count": max(
                item["state_count"]
                for item in validation
            ),
        }
        results.append(result)
        print(result)

    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, "phase8_tuning_summary.csv")
    fieldnames = tuple(results[0])
    with open(summary_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print("Wrote {}".format(summary_path))
    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tune n-step and alpha on Phase 8 validation fires."
    )
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--training-seeds", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-decay", type=float, default=0.9995)
    parser.add_argument("--movement-tick-cost", type=float, default=1.0)
    parser.add_argument("--map-seed", type=int, default=config.DEFAULT_MAP_SEED)
    parser.add_argument("--grid-size", type=int, choices=(6, 8), default=6)
    parser.add_argument("--map-seeds", type=int, nargs="+")
    parser.add_argument("--validation-map-seeds", type=int, nargs="+")
    parser.add_argument("--output-dir", default="results/phase8_tuning")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.episodes <= 0 or args.training_seeds <= 0:
        raise SystemExit("episodes and training-seeds must be positive")
    if args.training_seeds > len(config.TRAINING_FIRE_POOLS):
        raise SystemExit(
            "training-seeds cannot exceed the available disjoint fire pools"
        )
    if args.training_seeds > len(config.TRAINING_FIRE_POOLS):
        raise SystemExit(
            "training-seeds cannot exceed the available disjoint fire pools"
        )
    if not 0.0 <= args.gamma <= 1.0:
        raise SystemExit("gamma must be between 0 and 1")
    tune(
        episodes=args.episodes,
        training_seeds=args.training_seeds,
        gamma=args.gamma,
        epsilon_decay=args.epsilon_decay,
        output_dir=args.output_dir,
        map_seed=args.map_seed,
        movement_tick_cost=args.movement_tick_cost,
        grid_size=args.grid_size,
        map_seeds=args.map_seeds,
        validation_map_seeds=args.validation_map_seeds,
    )


if __name__ == "__main__":
    main()
