import argparse
import csv
import os
import statistics

import config
from phase8_evaluate import evaluate_policy


T_CRITICAL_95 = {
    2: 4.3026527297,
    3: 3.1824463053,
    4: 2.7764451052,
    5: 2.5705818356,
    6: 2.4469118511,
}
COMPARISON_METRICS = (
    ("saved", "mean_saved"),
    ("score", "mean_score"),
    ("actions", "mean_actions"),
    ("ticks", "mean_ticks"),
    ("water_used", "mean_water_used"),
)
EPISODE_FIELDS = (
    "policy",
    "training_seed",
    "q_file",
    "grid_size",
    "water_source_count",
    "map_seed",
    "fire_seed",
    "score",
    "saved_fraction",
    "actions",
    "ticks",
    "water_used",
    "moves",
    "fills",
    "drops",
    "waits",
)


def _paired_interval(values):
    if len(values) < 2:
        raise ValueError("At least two paired training seeds are required")
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    degrees_of_freedom = len(values) - 1
    try:
        critical_value = T_CRITICAL_95[degrees_of_freedom]
    except KeyError:
        raise ValueError(
            "Paired intervals are supported for 3 to 7 training seeds"
        )
    half_width = critical_value * sd / (len(values) ** 0.5)
    return {
        "mean_difference": mean,
        "sd_across_seed_differences": sd,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
        "training_seed_pairs": len(values),
    }


def _summary_row(policy, training_seed, summary):
    return {
        "policy": policy,
        "training_seed": training_seed,
        "episodes": summary["episodes"],
        "grid_size": summary["grid_size"],
        "map_count": summary["map_count"],
        "mean_score": summary["mean_score"],
        "mean_saved": summary["mean_saved"],
        "mean_actions": summary["mean_actions"],
        "mean_ticks": summary["mean_ticks"],
        "mean_water_used": summary["mean_water_used"],
        "mean_moves": summary["mean_moves"],
        "mean_fills": summary["mean_fills"],
        "mean_drops": summary["mean_drops"],
        "mean_waits": summary["mean_waits"],
        "state_count": summary.get("state_count", ""),
    }


def _mean_seed_summary(policy, seed_summaries, episode_count):
    keys = (
        "mean_score",
        "mean_saved",
        "mean_actions",
        "mean_ticks",
        "mean_water_used",
        "mean_moves",
        "mean_fills",
        "mean_drops",
        "mean_waits",
        "state_count",
        "grid_size",
        "map_count",
    )
    row = {
        "policy": policy,
        "training_seed": "mean_across_{}".format(len(seed_summaries)),
        "episodes": episode_count * len(seed_summaries),
    }
    for key in keys:
        values = [
            summary[key]
            for summary in seed_summaries
            if key in summary
        ]
        row[key] = statistics.mean(values) if values else ""
    return row


def _write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compare(
    n_step,
    alpha,
    movement_tick_cost,
    plane_dir,
    firefighter_pattern,
    output_dir,
    fire_seeds=config.TEST_FIRE_SEEDS,
    map_seed=config.DEFAULT_MAP_SEED,
    grid_size=6,
    map_seeds=None,
    training_seeds=5,
):
    if training_seeds < 3 or training_seeds > 7:
        raise ValueError("training_seeds must be between 3 and 7")
    os.makedirs(output_dir, exist_ok=True)
    map_seeds = (map_seed,) if map_seeds is None else tuple(map_seeds)
    if not map_seeds:
        raise ValueError("At least one map seed is required")
    all_episode_rows = []
    summary_rows = []
    seed_summaries = {
        "plane_random": [],
        "plane_q": [],
        "firefighter_q": [],
    }
    per_seed_episode_rows = {
        "plane_random": {},
        "plane_q": {},
        "firefighter_q": {},
    }

    for random_seed in range(training_seeds):
        rows, summary = evaluate_policy(
            "plane_random",
            fire_seeds,
            seed=random_seed,
            map_seed=map_seed,
            movement_tick_cost=movement_tick_cost,
            grid_size=grid_size,
            map_seeds=map_seeds,
        )
        for row in rows:
            row["training_seed"] = random_seed
        all_episode_rows.extend(rows)
        per_seed_episode_rows["plane_random"][random_seed] = rows
        seed_summaries["plane_random"].append(summary)
        summary_rows.append(
            _summary_row(
                "plane_random",
                "rng_seed_{}".format(random_seed),
                summary,
            )
        )

    for policy in ("plane_rule", "firefighter_rule"):
        rows, summary = evaluate_policy(
            policy,
            fire_seeds,
            seed=12345,
            map_seed=map_seed,
            movement_tick_cost=movement_tick_cost,
            grid_size=grid_size,
            map_seeds=map_seeds,
        )
        all_episode_rows.extend(rows)
        summary_rows.append(_summary_row(policy, "baseline", summary))

    for training_seed in range(training_seeds):
        plane_q_file = os.path.join(
            plane_dir,
            "plane_n{}_a{}_m{}_seed{}_q.json".format(
                n_step,
                format(alpha, "g"),
                format(movement_tick_cost, "g"),
                training_seed,
            ),
        )
        firefighter_q_file = firefighter_pattern.format(
            training_seed=training_seed
        )
        for policy, q_file in (
            ("plane_q", plane_q_file),
            ("firefighter_q", firefighter_q_file),
        ):
            rows, summary = evaluate_policy(
                policy,
                fire_seeds,
                q_file=q_file,
                seed=training_seed,
                map_seed=map_seed,
                movement_tick_cost=movement_tick_cost,
                grid_size=grid_size,
                map_seeds=map_seeds,
            )
            for row in rows:
                row["training_seed"] = training_seed
            all_episode_rows.extend(rows)
            per_seed_episode_rows[policy][training_seed] = rows
            seed_summaries[policy].append(summary)
            summary_rows.append(
                _summary_row(policy, training_seed, summary)
            )

    summary_rows.append(
        _mean_seed_summary(
            "plane_random",
            seed_summaries["plane_random"],
            len(fire_seeds) * len(map_seeds),
        )
    )
    summary_rows.append(
        _mean_seed_summary(
            "plane_q",
            seed_summaries["plane_q"],
            len(fire_seeds) * len(map_seeds),
        )
    )
    summary_rows.append(
        _mean_seed_summary(
            "firefighter_q",
            seed_summaries["firefighter_q"],
            len(fire_seeds) * len(map_seeds),
        )
    )

    paired_rows = []
    metric_fields = {
        "saved": "saved_fraction",
        "score": "score",
        "actions": "actions",
        "ticks": "ticks",
        "water_used": "water_used",
    }
    for comparator, comparison_policy in (
        ("random", "plane_random"),
        ("firefighter", "firefighter_q"),
    ):
        for metric_name, _ in COMPARISON_METRICS:
            differences = []
            for training_seed in range(training_seeds):
                plane_rows = per_seed_episode_rows["plane_q"][
                    training_seed
                ]
                comparator_rows = per_seed_episode_rows[
                    comparison_policy
                ][training_seed]
                plane_by_fire = {
                    (row["map_seed"], row["fire_seed"]): row
                    for row in plane_rows
                }
                comparator_by_fire = {
                    (row["map_seed"], row["fire_seed"]): row
                    for row in comparator_rows
                }
                if plane_by_fire.keys() != comparator_by_fire.keys():
                    raise ValueError(
                        "Comparison policies must use identical fire seeds"
                    )
                episode_differences = [
                    plane_by_fire[fire_seed][metric_fields[metric_name]]
                    - comparator_by_fire[fire_seed][
                        metric_fields[metric_name]
                    ]
                    for fire_seed in sorted(plane_by_fire)
                ]
                differences.append(statistics.mean(episode_differences))
            interval = _paired_interval(differences)
            paired_rows.append({
                "comparator": comparator,
                "metric": metric_name,
                "plane_minus_comparator_mean": interval["mean_difference"],
                "sd_across_seed_differences": interval[
                    "sd_across_seed_differences"
                ],
                "ci95_low": interval["ci95_low"],
                "ci95_high": interval["ci95_high"],
                "training_seed_pairs": interval["training_seed_pairs"],
            })

    summary_fields = tuple(summary_rows[0])
    paired_fields = tuple(paired_rows[0])
    _write_csv(
        os.path.join(output_dir, "phase8_test_episodes.csv"),
        all_episode_rows,
        EPISODE_FIELDS,
    )
    _write_csv(
        os.path.join(output_dir, "phase8_test_summary.csv"),
        summary_rows,
        summary_fields,
    )
    _write_csv(
        os.path.join(output_dir, "phase8_paired_comparison.csv"),
        paired_rows,
        paired_fields,
    )
    print("Wrote Phase 8 results to {}".format(output_dir))
    for row in paired_rows:
        print(row)
    return summary_rows, paired_rows


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare the tuned plane with random/rule baselines and the "
            "existing firefighter models on common test fires."
        )
    )
    parser.add_argument("--n-step", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--movement-tick-cost", type=float, default=1.0)
    parser.add_argument("--grid-size", type=int, choices=(6, 8), default=6)
    parser.add_argument("--map-seeds", type=int, nargs="+")
    parser.add_argument("--training-seeds", type=int, default=5)
    parser.add_argument("--first-fire-seed", type=int, default=1000)
    parser.add_argument("--fire-count", type=int, default=500)
    parser.add_argument("--plane-dir", default="results/phase8_training_m1")
    parser.add_argument(
        "--firefighter-pattern",
        default="results/n_step_sarsa_n50_seed{training_seed}_q.json",
    )
    parser.add_argument("--output-dir", default="results/phase8_final")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    compare(
        n_step=args.n_step,
        alpha=args.alpha,
        movement_tick_cost=args.movement_tick_cost,
        plane_dir=args.plane_dir,
        firefighter_pattern=args.firefighter_pattern,
        output_dir=args.output_dir,
        grid_size=args.grid_size,
        map_seeds=args.map_seeds,
        training_seeds=args.training_seeds,
        fire_seeds=range(
            args.first_fire_seed,
            args.first_fire_seed + args.fire_count,
        ),
    )
