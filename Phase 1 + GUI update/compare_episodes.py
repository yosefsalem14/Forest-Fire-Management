import argparse
import csv
import json
import os

import config
from agents import TabularAgent
from env import ForestFireEnv
from policies import rule_agent
from state import small_from_full, small_state


def play_episode(env, policy, fire_seed, agent=None, rng=None):
    env.reset(
        seed=config.DEFAULT_MAP_SEED,
        fire_seed=fire_seed,
    )
    state = small_state(env)
    trace = []
    score = 0.0

    while not env.done:
        position = env.agent_pos
        remainder = env._fire_tick_remainder
        bucket_units = env.bucket_units
        valid_actions = env.get_valid_actions()
        if policy == "rule":
            action = rule_agent(env, state)
            q_values = ""
            best_actions = ""
        else:
            values = agent.values(state)
            best_value = max(values[action_id] for action_id in valid_actions)
            best_actions = [
                config.ACTIONS[action_id]
                for action_id in valid_actions
                if values[action_id] == best_value
            ]
            q_values = json.dumps(
                {
                    config.ACTIONS[action_id]: values[action_id]
                    for action_id in valid_actions
                },
                separators=(",", ":"),
            )
            action = agent.greedy(state, valid_actions)

        next_state, reward, done, info = env.step(action)
        score += reward
        trace.append({
            "fire_seed": fire_seed,
            "policy": policy,
            "step": info["actions_taken"],
            "view_mode": config.VIEW_MODE,
            "local_view_radius": (
                config.LOCAL_VIEW_RADIUS
                if config.VIEW_MODE in ("local", "local_no_window")
                else ""
            ),
            "agent_row": position[0],
            "agent_col": position[1],
            "remainder": remainder,
            "state_key": json.dumps(list(state), separators=(",", ":")),
            "valid_actions": json.dumps(
                [config.ACTIONS[action_id] for action_id in valid_actions],
                separators=(",", ":"),
            ),
            "action": config.ACTIONS[action],
            "best_actions": (
                json.dumps(best_actions, separators=(",", ":"))
                if best_actions
                else ""
            ),
            "q_values": q_values,
            "bucket_units": bucket_units,
            "score_to_date": round(score, 4),
        })
        state = small_from_full(next_state)

    return {
        "fire_seed": fire_seed,
        "policy": policy,
        "local_view_radius": (
            config.LOCAL_VIEW_RADIUS
            if config.VIEW_MODE in ("local", "local_no_window")
            else ""
        ),
        "score": round(score, 4),
        "saved_fraction": round(
            info.get("health_saved_fraction", 0.0),
            4,
        ),
        "steps": info["actions_taken"],
    }, trace


def compare(
    number=3,
    first_seed=1000,
    q_file=None,
    output_dir="results",
    n_step=5,
    view_mode="full",
):
    if view_mode not in ("full", "local", "local_no_window", "full_window"):
        raise ValueError("Unsupported view mode: {}".format(view_mode))
    if view_mode != "full" and q_file is None:
        raise ValueError("--q-file is required for non-full view modes")
    config.VIEW_MODE = view_mode

    if q_file:
        q_files = [q_file]
    else:
        q_files = [
            os.path.join(
                "results",
                "n_step_sarsa_n{}_seed{}_q.json".format(n_step, seed),
            )
            for seed in range(5)
        ]
    missing = [path for path in q_files if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(", ".join(missing))

    env = ForestFireEnv(
        seed=config.DEFAULT_MAP_SEED,
        fixed_layout=True,
        fixed_fire=False,
    )
    test_start = first_seed - config.TEST_FIRE_SEEDS[0]
    if test_start < 0:
        raise ValueError("first_seed must be within the test seed range")
    fire_seeds = config.TEST_FIRE_SEEDS[test_start:test_start + number]
    if len(fire_seeds) != number:
        raise ValueError("Requested test range exceeds the test seed pool")
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, "episode_comparison_summary.csv")
    trace_path = os.path.join(output_dir, "episode_comparison_actions.csv")
    summaries = []
    traces = []

    for fire_seed in fire_seeds:
        rule_summary, rule_trace = play_episode(
            env,
            "rule",
            fire_seed,
        )
        rule_summary["training_seed"] = "all"
        summaries.append(rule_summary)
        for row in rule_trace:
            row["training_seed"] = "all"
        traces.extend(rule_trace)

    for training_seed, q_file in enumerate(q_files):
        agent = TabularAgent(
            algorithm="n_step_sarsa",
            epsilon=config.EPSILON_END,
            seed=training_seed,
        )
        agent.load(
            q_file,
            expected_view_mode=config.VIEW_MODE,
        )
        agent.epsilon = 0.0

        for fire_seed in fire_seeds:
            agent_summary, agent_trace = play_episode(
                env,
                "agent",
                fire_seed,
                agent=agent,
            )
            agent_summary["training_seed"] = training_seed
            summaries.append(agent_summary)
            for row in agent_trace:
                row["training_seed"] = training_seed
            traces.extend(agent_trace)

    with open(summary_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "fire_seed",
                "training_seed",
                "n_step",
                "view_mode",
                "local_view_radius",
                "policy",
                "score",
                "saved_fraction",
                "steps",
            ],
        )
        writer.writeheader()
        for row in summaries:
            row["n_step"] = n_step
            row["view_mode"] = view_mode
        writer.writerows(summaries)

    with open(trace_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "fire_seed",
                "training_seed",
                "n_step",
                "view_mode",
                "policy",
                "step",
                "local_view_radius",
                "agent_row",
                "agent_col",
                "remainder",
                "state_key",
                "valid_actions",
                "action",
                "best_actions",
                "q_values",
                "bucket_units",
                "score_to_date",
            ],
        )
        writer.writeheader()
        for row in traces:
            row["n_step"] = n_step
            row["view_mode"] = view_mode
        writer.writerows(traces)

    return summary_path, trace_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--number", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--q-file")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--n-step", type=int, default=5)
    parser.add_argument(
        "--view-mode",
        choices=("full", "local", "local_no_window", "full_window"),
        default="full",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary_path, trace_path = compare(
        args.number,
        args.first_seed,
        args.q_file,
        args.output_dir,
        args.n_step,
        args.view_mode,
    )
    print("Wrote", summary_path)
    print("Wrote", trace_path)
