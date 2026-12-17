"""Run the Phase 2 baselines and write per-episode metrics to a CSV file.

Usage (from the project folder):  python run_baselines.py [episodes]
"""
import csv
import os
import statistics
import sys

import config
from env import ForestFireEnv
from policies import RandomPolicy, RuleBasedPolicy

RESULTS_DIR = "results"
RESULTS_FILE = os.path.join(RESULTS_DIR, "phase2_baselines.csv")
FIELDS = ["policy", "map_seed", "fire_seed", "score", "saved_fraction", "steps", "drops", "fills"]


def run_episode(policy, env, map_seed, fire_seed):
    state = env.reset(seed=map_seed, fire_seed=fire_seed)
    score = 0.0
    drops = fills = 0
    while not env.done:
        action = policy.act(env, state)
        if action in range(5, 9):
            drops += 1
        elif action == config.ACTION_TO_ID["FILL"]:
            fills += 1
        state, reward, done, info = env.step(action)
        score += reward
    return {
        "policy": policy.name,
        "map_seed": map_seed,
        "fire_seed": fire_seed,
        "score": round(score, 4),
        "saved_fraction": round(info["health_saved_fraction"], 4),
        "steps": info["actions_taken"],
        "drops": drops,
        "fills": fills,
    }


def summarise(rows, policy_name):
    mine = [r for r in rows if r["policy"] == policy_name]
    scores = [r["score"] for r in mine]
    saved = [r["saved_fraction"] for r in mine]
    steps = [r["steps"] for r in mine]
    return {
        "policy": policy_name,
        "episodes": len(mine),
        "score_mean": statistics.mean(scores),
        "score_sd": statistics.stdev(scores),
        "saved_mean": statistics.mean(saved),
        "saved_sd": statistics.stdev(saved),
        "steps_mean": statistics.mean(steps),
    }


def main(episodes=500):
    env = ForestFireEnv(seed=config.DEFAULT_MAP_SEED, fixed_layout=True, fixed_fire=False)
    policies = [RandomPolicy(seed=12345), RuleBasedPolicy()]
    rows = []
    for policy in policies:
        for i in range(episodes):
            rows.append(run_episode(policy, env, config.DEFAULT_MAP_SEED, fire_seed=1000 + i))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(RESULTS_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    for policy in policies:
        s = summarise(rows, policy.name)
        print(
            "{policy}: n={episodes} score {score_mean:.2f} (SD {score_sd:.2f}), "
            "saved {saved_mean:.3f} (SD {saved_sd:.3f}), steps {steps_mean:.1f}".format(**s)
        )
    print("Per-episode metrics written to", RESULTS_FILE)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 500)
