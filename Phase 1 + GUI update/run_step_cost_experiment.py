import csv
import json
import os
import statistics

import config
from agents import TabularAgent
from compare_episodes import play_episode
from env import ForestFireEnv
from train import train


EPISODES = 10000
SEED_COUNT = 10
STEP_COST = -0.02
N_STEP = 50
ALPHA = 0.1
GAMMA = 0.9
EPSILON_DECAY = 0.9995
OUTPUT_DIR = os.path.join("results", "step_cost_minus_0_02")
BASELINE_DIR = "results"
T_CRITICAL_95 = 2.262


def model_path(directory, seed):
    if directory == BASELINE_DIR:
        name = "n_step_sarsa_n50_full_10k_seed{}_q.json".format(seed)
    else:
        name = "n_step_sarsa_n50_full_10k_stepcost_m002_seed{}_q.json".format(
            seed
        )
    return os.path.join(directory, name)


def evaluate_model(q_path, training_seed):
    agent = TabularAgent(
        algorithm="n_step_sarsa",
        epsilon=0.0,
        seed=training_seed,
        view_mode="full",
    )
    agent.load(q_path, expected_view_mode="full")
    agent.epsilon = 0.0
    env = ForestFireEnv(
        seed=config.DEFAULT_MAP_SEED,
        fixed_layout=True,
        fixed_fire=False,
    )

    saved = []
    scores = []
    steps = []
    reversals = 0
    movement_pairs = 0
    opposite_moves = {
        "MOVE_N": "MOVE_S",
        "MOVE_S": "MOVE_N",
        "MOVE_E": "MOVE_W",
        "MOVE_W": "MOVE_E",
    }

    for fire_seed in config.TEST_FIRE_SEEDS:
        summary, trace = play_episode(
            env,
            "agent",
            fire_seed,
            agent=agent,
        )
        saved.append(summary["saved_fraction"])
        scores.append(summary["score"])
        steps.append(summary["steps"])
        for previous, current in zip(trace, trace[1:]):
            previous_action = previous["action"]
            current_action = current["action"]
            if (
                previous_action in opposite_moves
                and current_action in opposite_moves
            ):
                movement_pairs += 1
                if opposite_moves[previous_action] == current_action:
                    reversals += 1

    return {
        "mean_score": statistics.mean(scores),
        "mean_saved": statistics.mean(saved),
        "mean_steps": statistics.mean(steps),
        "reversal_rate": reversals / movement_pairs if movement_pairs else 0.0,
        "reversal_pairs": reversals,
        "movement_pairs": movement_pairs,
        "episodes": len(config.TEST_FIRE_SEEDS),
    }


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not config.TEST_FIRE_SEEDS:
        raise ValueError("The test fire seed set must not be empty")
    config.VIEW_MODE = "full"
    if os.path.isdir(OUTPUT_DIR) and os.listdir(OUTPUT_DIR):
        raise FileExistsError(
            "Experiment output directory is not empty: {}".format(OUTPUT_DIR)
        )
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    baseline_paths = [model_path(BASELINE_DIR, seed) for seed in range(SEED_COUNT)]
    missing = [path for path in baseline_paths if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(
            "Missing baseline Q-tables: {}".format(", ".join(missing))
        )

    config.STEP_COST_REWARD = STEP_COST
    for seed in range(SEED_COUNT):
        train(
            algorithm="n_step_sarsa",
            episodes=EPISODES,
            alpha=ALPHA,
            gamma=GAMMA,
            epsilon_decay=EPSILON_DECAY,
            n_step=N_STEP,
            training_seed=seed,
            output_dir=OUTPUT_DIR,
            run_name=(
                "n_step_sarsa_n50_full_10k_stepcost_m002_seed{}".format(seed)
            ),
        )

    # Score the learned policies under the unchanged baseline task reward.
    config.STEP_COST_REWARD = 0.0
    per_model_rows = []
    for variant, directory in (
        ("baseline_0", BASELINE_DIR),
        ("step_cost_-0.02", OUTPUT_DIR),
    ):
        for seed in range(SEED_COUNT):
            metrics = evaluate_model(model_path(directory, seed), seed)
            per_model_rows.append({
                "variant": variant,
                "training_seed": seed,
                **metrics,
            })
            print(
                "{} seed={} saved={:.4f} steps={:.2f} reversals={:.2%}".format(
                    variant,
                    seed,
                    metrics["mean_saved"],
                    metrics["mean_steps"],
                    metrics["reversal_rate"],
                ),
                flush=True,
            )

    paired_rows = []
    metric_names = (
        "mean_score",
        "mean_saved",
        "mean_steps",
        "reversal_rate",
    )
    for seed in range(SEED_COUNT):
        baseline = per_model_rows[seed]
        treatment = per_model_rows[SEED_COUNT + seed]
        paired_rows.append({
            "training_seed": seed,
            **{
                "delta_" + metric: treatment[metric] - baseline[metric]
                for metric in metric_names
            },
        })

    summary_rows = []
    for variant in ("baseline_0", "step_cost_-0.02"):
        variant_rows = [
            row for row in per_model_rows if row["variant"] == variant
        ]
        summary_rows.append({
            "variant": variant,
            "training_seeds": len(variant_rows),
            "episodes_per_model": len(config.TEST_FIRE_SEEDS),
            **{
                metric: statistics.mean(row[metric] for row in variant_rows)
                for metric in metric_names
            },
        })

    paired_summary = {
        "comparison": "step_cost_-0.02_minus_baseline_0",
        "training_seeds": len(paired_rows),
    }
    for metric in metric_names:
        deltas = [row["delta_" + metric] for row in paired_rows]
        mean_delta = statistics.mean(deltas)
        standard_error = statistics.stdev(deltas) / (len(deltas) ** 0.5)
        paired_summary["delta_" + metric] = mean_delta
        paired_summary["delta_" + metric + "_ci_low"] = (
            mean_delta - T_CRITICAL_95 * standard_error
        )
        paired_summary["delta_" + metric + "_ci_high"] = (
            mean_delta + T_CRITICAL_95 * standard_error
        )

    write_csv(
        os.path.join(OUTPUT_DIR, "per_model_summary.csv"),
        per_model_rows,
        [
            "variant",
            "training_seed",
            "mean_score",
            "mean_saved",
            "mean_steps",
            "reversal_rate",
            "reversal_pairs",
            "movement_pairs",
            "episodes",
        ],
    )
    write_csv(
        os.path.join(OUTPUT_DIR, "paired_differences.csv"),
        paired_rows,
        [
            "training_seed",
            "delta_mean_score",
            "delta_mean_saved",
            "delta_mean_steps",
            "delta_reversal_rate",
        ],
    )
    write_csv(
        os.path.join(OUTPUT_DIR, "summary.csv"),
        summary_rows,
        [
            "variant",
            "training_seeds",
            "episodes_per_model",
            "mean_score",
            "mean_saved",
            "mean_steps",
            "reversal_rate",
        ],
    )
    with open(
        os.path.join(OUTPUT_DIR, "paired_summary.json"),
        "w",
        encoding="utf-8",
    ) as output:
        json.dump(paired_summary, output, indent=2, sort_keys=True)

    with open(
        os.path.join(OUTPUT_DIR, "experiment.json"),
        "w",
        encoding="utf-8",
    ) as output:
        json.dump(
            {
                "step_cost_reward": STEP_COST,
                "episodes": EPISODES,
                "training_seeds": list(range(SEED_COUNT)),
                "test_fire_seeds": [
                    config.TEST_FIRE_SEEDS[0],
                    config.TEST_FIRE_SEEDS[-1],
                ],
                "test_episode_count_per_model": len(config.TEST_FIRE_SEEDS),
                "algorithm": "n_step_sarsa",
                "n_step": N_STEP,
                "alpha": ALPHA,
                "gamma": GAMMA,
                "epsilon_decay": EPSILON_DECAY,
                "view_mode": "full",
            },
            output,
            indent=2,
            sort_keys=True,
        )

    print("Paired summary:", json.dumps(paired_summary, sort_keys=True))


if __name__ == "__main__":
    main()
