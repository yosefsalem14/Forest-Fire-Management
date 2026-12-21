import argparse
import csv
import os
import statistics

import config
from agents import TabularAgent
from env import ForestFireEnv
from state import small_from_full, small_state


def evaluate_q_file(q_path, fire_seeds=None, seed=0):
    agent = TabularAgent(
        algorithm="q_learning",
        epsilon=config.EPSILON_END,
        seed=seed,
    )
    payload = agent.load(
        q_path,
        expected_view_mode=config.VIEW_MODE,
    )
    agent.epsilon = 0.0

    if fire_seeds is None:
        fire_seeds = config.TEST_FIRE_SEEDS[:100]

    env = ForestFireEnv(
        seed=config.DEFAULT_MAP_SEED,
        fixed_layout=True,
        fixed_fire=False,
    )
    rows = []

    for fire_seed in fire_seeds:
        env.reset(
            seed=config.DEFAULT_MAP_SEED,
            fire_seed=fire_seed,
        )
        state = small_state(env)
        score = 0.0

        while not env.done:
            action = agent.greedy(state, env.get_valid_actions())
            next_full_state, reward, done, info = env.step(action)
            score += reward
            state = small_from_full(next_full_state)

        rows.append({
            "q_file": q_path,
            "fire_seed": fire_seed,
            "score": round(score, 4),
            "saved_fraction": round(
                info.get("health_saved_fraction", 0.0),
                4,
            ),
            "steps": info["actions_taken"],
        })

    scores = [row["score"] for row in rows]
    saved = [row["saved_fraction"] for row in rows]
    summary = {
        "mean_score": statistics.mean(scores),
        "score_sd": statistics.pstdev(scores),
        "mean_saved": statistics.mean(saved),
        "saved_sd": statistics.pstdev(saved),
        "mean_steps": statistics.mean(row["steps"] for row in rows),
        "episodes": len(rows),
    }
    return rows, summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("q_file")
    parser.add_argument("--number", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument(
        "--output",
        default=os.path.join("results", "evaluation.csv"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    seeds = tuple(range(args.first_seed, args.first_seed + args.number))
    rows, summary = evaluate_q_file(args.q_file, seeds)
    output_path = args.output
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=["q_file", "fire_seed", "score", "saved_fraction", "steps"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(summary)
