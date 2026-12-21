import csv
import os
import statistics

import config
from agents import TabularAgent
from env import ForestFireEnv
from state import small_from_full, small_state


def play_one(env, agent, fire_seed):
    env.reset(
        seed=config.DEFAULT_MAP_SEED,
        fire_seed=fire_seed,
    )
    state = small_state(env)
    fill_count = 0

    while not env.done:
        action = agent.greedy(state, env.get_valid_actions())
        if action == config.ACTION_TO_ID["FILL"]:
            fill_count += 1
        next_state, _, _, _ = env.step(action)
        state = small_from_full(next_state)

    return fill_count


def main():
    env = ForestFireEnv(
        seed=config.DEFAULT_MAP_SEED,
        fixed_layout=True,
        fixed_fire=False,
    )
    variants = (
        (
            "full",
            "n_step_sarsa_n50_full_10k_seed{}_q.json",
            "full",
            10,
        ),
        (
            "local_no_window_5x5",
            "n_step_sarsa_n50_local_no_window_5x5_10k_seed{}_q.json",
            "local_no_window",
            10,
        ),
    )
    rows = []
    for view, template, view_mode, seed_count in variants:
        config.VIEW_MODE = view_mode
        for seed in range(seed_count):
            agent = TabularAgent(
                algorithm="n_step_sarsa",
                epsilon=config.EPSILON_END,
                seed=seed,
            )
            agent.load(
                os.path.join(
                    "results",
                    template.format(seed),
                ),
                expected_view_mode=view_mode,
            )
            agent.epsilon = 0.0
            fill_counts = [
                play_one(env, agent, fire_seed)
                for fire_seed in config.TEST_FIRE_SEEDS
            ]
            rows.append({
                "view": view,
                "training_seed": seed,
                "episodes": len(fill_counts),
                "episodes_with_fill": sum(
                    count > 0 for count in fill_counts
                ),
                "episodes_with_multiple_fills": sum(
                    count >= 2 for count in fill_counts
                ),
                "fill_actions": sum(fill_counts),
                "mean_fills": round(statistics.mean(fill_counts), 6),
            })

    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", "phase6_fill_stats.csv")
    fieldnames = [
        "view",
        "training_seed",
        "episodes",
        "episodes_with_fill",
        "episodes_with_multiple_fills",
        "fill_actions",
        "mean_fills",
    ]
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        for view, _, _, _ in variants:
            variant_rows = [row for row in rows if row["view"] == view]
            writer.writerow({
                "view": view,
                "training_seed": "total",
                "episodes": sum(row["episodes"] for row in variant_rows),
                "episodes_with_fill": sum(
                    row["episodes_with_fill"] for row in variant_rows
                ),
                "episodes_with_multiple_fills": sum(
                    row["episodes_with_multiple_fills"]
                    for row in variant_rows
                ),
                "fill_actions": sum(
                    row["fill_actions"] for row in variant_rows
                ),
                "mean_fills": round(
                    statistics.mean(
                        row["mean_fills"] for row in variant_rows
                    ),
                    6,
                ),
            })
    print("Wrote", path)


if __name__ == "__main__":
    main()
