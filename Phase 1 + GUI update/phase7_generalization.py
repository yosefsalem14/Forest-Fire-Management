import argparse
import csv
import os
import random
import statistics

import config
from agents import TabularAgent
from env import ForestFireEnv
from policies import rule_agent
from state import small_from_full, small_state


def _sample_starts(env, map_seed, count):
    candidates = env.get_valid_agent_starts()
    if count > len(candidates):
        raise ValueError(
            "Requested {} starts but map seed {} has only {} forest tiles".format(
                count,
                map_seed,
                len(candidates),
            )
        )
    return random.Random(map_seed).sample(candidates, count)


def _play_episode(env, policy, agent, fire_seed, map_seed, start):
    env.reset(
        seed=map_seed,
        fire_seed=fire_seed,
        agent_start=start,
    )
    state = small_state(env)
    score = 0.0
    info = {}

    while not env.done:
        if policy == "learned":
            action = agent.greedy(state, env.get_valid_actions())
        else:
            action = rule_agent(env, state)
        next_full_state, reward, done, info = env.step(action)
        score += reward
        state = small_from_full(next_full_state)

    return {
        "policy": policy,
        "map_seed": map_seed,
        "agent_row": start[0],
        "agent_col": start[1],
        "fire_seed": fire_seed,
        "score": round(score, 4),
        "saved_fraction": round(info["health_saved_fraction"], 6),
        "steps": info["actions_taken"],
    }


def evaluate(
    q_path,
    map_seeds,
    starts_per_map,
    fire_seeds,
    seed=0,
    grid_size=6,
):
    agent = TabularAgent(
        algorithm="q_learning",
        epsilon=0.0,
        seed=seed,
    )
    agent.load(q_path, expected_view_mode=config.VIEW_MODE)
    agent.epsilon = 0.0
    rows = []

    for map_seed in map_seeds:
        env = ForestFireEnv(
            seed=map_seed,
            fixed_layout=False,
            size=grid_size,
        )
        env.reset(seed=map_seed, fire_seed=fire_seeds[0])
        starts = _sample_starts(env, map_seed, starts_per_map)

        for start in starts:
            for fire_seed in fire_seeds:
                for policy in ("learned", "rule"):
                    rows.append(
                        _play_episode(
                            env,
                            policy,
                            agent,
                            fire_seed,
                            map_seed,
                            start,
                        )
                    )

    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        key = (
            row["policy"],
            row["map_seed"],
            row["agent_row"],
            row["agent_col"],
        )
        groups.setdefault(key, []).append(row)

    summary_rows = []
    for (policy, map_seed, agent_row, agent_col), group in sorted(groups.items()):
        summary_rows.append({
            "policy": policy,
            "map_seed": map_seed,
            "agent_row": agent_row,
            "agent_col": agent_col,
            "episodes": len(group),
            "mean_saved": round(
                statistics.mean(row["saved_fraction"] for row in group),
                6,
            ),
            "sd_saved": round(
                statistics.pstdev(row["saved_fraction"] for row in group),
                6,
            ),
            "mean_score": round(
                statistics.mean(row["score"] for row in group),
                4,
            ),
            "mean_steps": round(
                statistics.mean(row["steps"] for row in group),
                4,
            ),
        })

    overall = {}
    for policy in ("learned", "rule"):
        policy_groups = [
            row for row in summary_rows if row["policy"] == policy
        ]
        map_start_means = [row["mean_saved"] for row in policy_groups]
        overall[policy] = {
            "map_start_groups": len(policy_groups),
            "episodes": sum(row["episodes"] for row in policy_groups),
            "mean_of_map_start_means": round(
                statistics.mean(map_start_means),
                6,
            ),
            "sd_across_map_start_means": round(
                statistics.pstdev(map_start_means),
                6,
            ),
        }
    return summary_rows, overall


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a full-view table and the rule baseline on unseen map "
            "seeds and randomized forest starts."
        )
    )
    parser.add_argument(
        "--q-file",
        default=os.path.join(
            "results",
            "n_step_sarsa_n50_full_10k_seed0_q.json",
        ),
    )
    parser.add_argument("--first-map-seed", type=int, default=2025)
    parser.add_argument("--map-count", type=int, default=20)
    parser.add_argument("--starts-per-map", type=int, default=5)
    parser.add_argument("--grid-size", type=int, default=6)
    parser.add_argument("--first-fire-seed", type=int, default=1500)
    parser.add_argument("--fire-count", type=int, default=50)
    parser.add_argument(
        "--output",
        default=os.path.join("results", "phase7_generalization.csv"),
    )
    args = parser.parse_args()
    if min(args.map_count, args.starts_per_map, args.fire_count) <= 0:
        parser.error("map-count, starts-per-map, and fire-count must be positive")
    if args.grid_size < 6:
        parser.error("grid-size must be at least 6")
    return args


def main():
    args = parse_args()
    map_seeds = range(args.first_map_seed, args.first_map_seed + args.map_count)
    fire_seeds = range(
        args.first_fire_seed,
        args.first_fire_seed + args.fire_count,
    )
    rows = evaluate(
        args.q_file,
        map_seeds,
        args.starts_per_map,
        fire_seeds,
        grid_size=args.grid_size,
    )
    summary_rows, overall = summarize(rows)

    output_path = args.output
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary_path = os.path.splitext(output_path)[0] + "_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=summary_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print("Episode results: {}".format(output_path))
    print("Map/start summary: {}".format(summary_path))
    print(
        "Summary means are averaged across map/start groups; "
        "the SD is across those groups."
    )
    for policy, values in overall.items():
        print("{}: {}".format(policy, values))


if __name__ == "__main__":
    main()
