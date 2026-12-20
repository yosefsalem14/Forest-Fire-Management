import csv
import os
import random
import statistics
import sys

import config
from env import ForestFireEnv
from policies import random_agent, rule_agent


def play_one(env, who, rng, fire_seed):
    state = env.reset(seed=config.DEFAULT_MAP_SEED, fire_seed=fire_seed)
    score = 0
    drops = 0
    fills = 0

    while not env.done:
        if who == "random":
            action = random_agent(env, rng)
        else:
            action = rule_agent(env, state)

        if action in [5, 6, 7, 8]:
            drops += 1
        if action == 4:
            fills += 1

        state, reward, done, info = env.step(action)
        score += reward

    saved = info["health_saved_fraction"]
    steps = info["actions_taken"]
    return [who, config.DEFAULT_MAP_SEED, fire_seed, round(score, 4),
            round(saved, 4), steps, drops, fills]


def main(n):
    env = ForestFireEnv(seed=config.DEFAULT_MAP_SEED)
    rng = random.Random(12345)
    rows = []
    test_seeds = config.TEST_FIRE_SEEDS[:n]

    for who in ["random", "rule_based"]:
        for fire_seed in test_seeds:
            rows.append(play_one(env, who, rng, fire_seed))

    os.makedirs("results", exist_ok=True)
    f = open("results/phase2_baselines.csv", "w", newline="")
    w = csv.writer(f)
    w.writerow(["policy", "map_seed", "fire_seed", "score",
                "saved_fraction", "steps", "drops", "fills"])
    w.writerows(rows)
    f.close()

    for who in ["random", "rule_based"]:
        scores = [r[3] for r in rows if r[0] == who]
        saved = [r[4] for r in rows if r[0] == who]
        print(who, "average score:", round(statistics.mean(scores), 2),
              "average saved:", round(statistics.mean(saved), 3))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    main(n)
