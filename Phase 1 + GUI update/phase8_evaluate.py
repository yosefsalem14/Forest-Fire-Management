import argparse
import csv
import json
import os
import random
import statistics
from itertools import product

import config
from agents import TabularAgent
from env import ForestFireEnv
from plane_agent import PlaneTabularAgent
from plane_env import PLANE_ACTIONS, PlaneFireEnv
from plane_policies import plane_rule_agent, random_plane_agent
from policies import random_agent, rule_agent
from state import small_state


POLICIES = (
    "plane_random",
    "plane_rule",
    "plane_q",
    "firefighter_random",
    "firefighter_rule",
    "firefighter_q",
)


def _summary(rows, state_count=None):
    summary = {
        "episodes": len(rows),
        "mean_score": statistics.mean(row["score"] for row in rows),
        "mean_saved": statistics.mean(
            row["saved_fraction"] for row in rows
        ),
        "mean_actions": statistics.mean(row["actions"] for row in rows),
        "mean_ticks": statistics.mean(row["ticks"] for row in rows),
        "mean_water_used": statistics.mean(
            row["water_used"] for row in rows
        ),
        "mean_moves": statistics.mean(row["moves"] for row in rows),
        "mean_fills": statistics.mean(row["fills"] for row in rows),
        "mean_drops": statistics.mean(row["drops"] for row in rows),
        "mean_waits": statistics.mean(row["waits"] for row in rows),
    }
    if state_count is not None:
        summary["state_count"] = state_count
    summary["grid_size"] = rows[0]["grid_size"]
    summary["map_count"] = len({
        row["map_seed"]
        for row in rows
    })
    return summary


def evaluate_policy(
    policy,
    fire_seeds,
    q_file=None,
    seed=0,
    map_seed=config.DEFAULT_MAP_SEED,
    movement_tick_cost=1.0,
    grid_size=6,
    map_seeds=None,
):
    if policy not in POLICIES:
        raise ValueError("Unknown Phase 8 policy: {}".format(policy))
    if policy.endswith("_q") and not q_file:
        raise ValueError("A Q-table path is required for {}".format(policy))

    map_seeds = (map_seed,) if map_seeds is None else tuple(map_seeds)
    if not map_seeds:
        raise ValueError("At least one map seed is required")
    is_plane = policy.startswith("plane_")
    env = (
        PlaneFireEnv(
            seed=map_seed,
            fixed_layout=True,
            size=grid_size,
            movement_tick_cost=movement_tick_cost,
        )
        if is_plane
        else ForestFireEnv(
            seed=map_seed,
            fixed_layout=True,
            fixed_fire=False,
            size=grid_size,
        )
    )
    agent = None
    state_count = None
    if policy == "plane_q":
        agent = PlaneTabularAgent(
            algorithm="n_step_sarsa",
            epsilon=0.0,
            seed=seed,
        )
        payload = agent.load(
            q_file,
            expected_movement_tick_cost=movement_tick_cost,
        )
        saved_grid_size = payload.get("plane_grid_size")
        if saved_grid_size is None and grid_size != 6:
            raise ValueError(
                "Legacy plane Q-tables without grid metadata are 6x6 only"
            )
        if saved_grid_size is not None and saved_grid_size != grid_size:
            raise ValueError(
                "Plane Q-table grid size {} does not match {}".format(
                    saved_grid_size,
                    grid_size,
                )
            )
        state_count = len(agent.q)
    elif policy == "firefighter_q":
        agent = TabularAgent(
            algorithm="n_step_sarsa",
            epsilon=0.0,
            seed=seed,
        )
        agent.load(q_file, expected_view_mode=config.VIEW_MODE)
        state_count = len(agent.q)

    rng = random.Random(seed)
    rows = []
    for episode_map_seed, fire_seed in product(map_seeds, fire_seeds):
        state = env.reset(seed=episode_map_seed, fire_seed=fire_seed)
        if policy == "plane_q":
            state = agent.state_for(env)
        score = 0.0
        water_used = 0
        ticks_elapsed = 0.0
        counts = {
            "moves": 0,
            "fills": 0,
            "drops": 0,
            "waits": 0,
        }
        info = {}

        while not env.done:
            if policy == "plane_random":
                action = random_plane_agent(env, rng)
                action_name = PLANE_ACTIONS[action]
            elif policy == "plane_rule":
                action = plane_rule_agent(env, state)
                action_name = PLANE_ACTIONS[action]
            elif policy == "plane_q":
                action = agent.greedy(state, env.get_valid_actions())
                action_name = PLANE_ACTIONS[action]
            elif policy == "firefighter_random":
                action = random_agent(env, rng)
                action_name = config.ACTIONS[action]
            elif policy == "firefighter_rule":
                action = rule_agent(env, state)
                action_name = config.ACTIONS[action]
            else:
                action = agent.greedy(
                    small_state(env),
                    env.get_valid_actions(),
                )
                action_name = config.ACTIONS[action]

            if action_name.startswith("MOVE_"):
                counts["moves"] += 1
            elif action_name == "FILL":
                counts["fills"] += 1
            elif action_name == "DROP" or action_name.startswith("DROP_"):
                counts["drops"] += 1
            else:
                counts["waits"] += 1

            bucket_before = env.bucket_units
            next_state, step_reward, _, info = env.step(action)
            state = (
                agent.state_for(env)
                if policy == "plane_q"
                else next_state
            )
            score += step_reward

            if is_plane:
                water_used = info["water_used"]
                ticks_elapsed = info["ticks_elapsed"]
            else:
                if action_name.startswith("DROP_"):
                    water_used += 1
                ticks_elapsed += (
                    1.5
                    if action_name.startswith("MOVE_") and bucket_before > 0
                    else 1.0
                )

        rows.append({
            "policy": policy,
            "q_file": q_file or "",
            "grid_size": grid_size,
            "water_source_count": len(env.water_sources),
            "map_seed": episode_map_seed,
            "fire_seed": fire_seed,
            "score": score,
            "saved_fraction": info["health_saved_fraction"],
            "actions": info["actions_taken"],
            "ticks": ticks_elapsed,
            "water_used": water_used,
            "moves": counts["moves"],
            "fills": counts["fills"],
            "drops": counts["drops"],
            "waits": counts["waits"],
        })

    return rows, _summary(rows, state_count)
def write_rows(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fieldnames = (
        "policy",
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
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Phase 8 policies on fixed-map fire seeds."
    )
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--q-file")
    parser.add_argument("--map-seed", type=int, default=config.DEFAULT_MAP_SEED)
    parser.add_argument("--grid-size", type=int, choices=(6, 8), default=6)
    parser.add_argument("--map-seeds", type=int, nargs="+")
    parser.add_argument("--movement-tick-cost", type=float, default=1.0)
    parser.add_argument("--first-seed", type=int, default=500)
    parser.add_argument("--number", type=int, default=500)
    parser.add_argument("--agent-seed", type=int, default=0)
    parser.add_argument("--output")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.number <= 0:
        raise SystemExit("number must be positive")
    fire_seeds = range(args.first_seed, args.first_seed + args.number)
    rows, summary = evaluate_policy(
        args.policy,
        fire_seeds,
        q_file=args.q_file,
        seed=args.agent_seed,
        map_seed=args.map_seed,
        movement_tick_cost=args.movement_tick_cost,
        grid_size=args.grid_size,
        map_seeds=args.map_seeds,
    )
    output = args.output or os.path.join(
        "results",
        "phase8_{}_{}-{}.csv".format(
            args.policy,
            args.first_seed,
            args.first_seed + args.number - 1,
        ),
    )
    write_rows(output, rows)
    print("Wrote {}".format(output))
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
