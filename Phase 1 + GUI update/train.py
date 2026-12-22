import argparse
import csv
import os
import random
import config
from agents import TabularAgent
from env import ForestFireEnv
from state import small_from_full, small_state


def play_training_episode(
    env,
    agent,
    fire_seed,
    episode_number,
    map_seed=None,
    agent_start=None,
    record_map_context=False,
):
    map_seed = (
        config.TRAINED_MAP_SEEDS[0] if map_seed is None else map_seed
    )
    env.reset(
        seed=map_seed,
        fire_seed=fire_seed,
        agent_start=agent_start,
    )
    episode_agent_start = env.agent_pos
    state = small_state(env)
    agent.reset_episode()
    episode_score = 0.0
    visited_states = set()
    action = None

    while not env.done:
        visited_states.add(state)
        valid_actions = env.get_valid_actions()
        if action is None:
            action = agent.epsilon_greedy(state, valid_actions)

        next_full_state, reward, done, info = env.step(action)
        next_state = small_from_full(next_full_state)
        episode_score += reward

        next_action = None
        if not done:
            if agent.algorithm in ("sarsa", "n_step_sarsa"):
                next_action = agent.epsilon_greedy(
                    next_state,
                    env.get_valid_actions(),
                )

        agent.update(
            state,
            action,
            reward,
            next_state,
            done,
            next_action,
            env.get_valid_actions() if not done and agent.algorithm == "q_learning" else None,
        )

        state = next_state
        action = next_action if agent.algorithm in ("sarsa", "n_step_sarsa") else None

    if agent.algorithm == "n_step_sarsa":
        agent.finish_episode()

    agent.decay_epsilon()
    saved_fraction = info.get("health_saved_fraction", 0.0)
    row = {
        "episode": episode_number,
        "fire_seed": fire_seed,
        "score": episode_score,
        "saved_fraction": saved_fraction,
        "steps": info["actions_taken"],
        "epsilon": agent.epsilon,
        "states_seen_episode": len(visited_states),
    }
    if record_map_context:
        row.update({
            "map_seed": map_seed,
            "agent_row": episode_agent_start[0],
            "agent_col": episode_agent_start[1],
        })
    return row


def train(
    algorithm,
    episodes,
    alpha,
    gamma,
    epsilon_decay,
    n_step,
    training_seed,
    output_dir="results",
    run_name=None,
    backend="dict",
    map_seeds=None,
    random_agent_start=False,
    grid_size=None,
):
    env = ForestFireEnv(
        seed=config.TRAINED_MAP_SEEDS[0],
        fixed_layout=True,
        fixed_fire=False,
        size=grid_size,
    )
    if backend != "dict":
        raise ValueError("Only the dict backend is supported")
    map_seeds = tuple(
        config.TRAINED_MAP_SEEDS if map_seeds is None else map_seeds
    )
    if not map_seeds:
        raise ValueError("At least one training map seed is required")
    map_rng = random.Random(training_seed + 7013)
    starts_by_map = {}
    if random_agent_start:
        for map_seed in map_seeds:
            env.reset(seed=map_seed, fire_seed=map_seed)
            starts_by_map[map_seed] = env.get_valid_agent_starts()
            if not starts_by_map[map_seed]:
                raise ValueError(
                    "Map seed {} has no valid agent starts".format(map_seed)
                )

    agent = TabularAgent(
        algorithm=algorithm,
        alpha=alpha,
        gamma=gamma,
        epsilon=config.EPSILON_START,
        epsilon_end=config.EPSILON_END,
        epsilon_decay=epsilon_decay,
        n_step=n_step,
        seed=training_seed,
        view_mode=config.VIEW_MODE,
    )

    os.makedirs(output_dir, exist_ok=True)
    name = run_name or "{}_{}_seed{}".format(
        algorithm,
        "n{}".format(n_step) if algorithm == "n_step_sarsa" else "td",
        training_seed,
    )
    csv_path = os.path.join(output_dir, name + "_training.csv")
    q_path = os.path.join(output_dir, name + "_q.json")
    with open(csv_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "episode",
                "fire_seed",
                "score",
                "saved_fraction",
                "steps",
                "epsilon",
                "states_seen_episode",
            ] + (
                ["map_seed", "agent_row", "agent_col"]
                if len(map_seeds) > 1 or random_agent_start
                else []
            ),
        )
        writer.writeheader()

        for episode_number in range(episodes):
            pool = (
                config.TRAINING_FIRE_POOLS[training_seed]
                if training_seed < len(config.TRAINING_FIRE_POOLS)
                else config.TRAINING_FIRE_SEEDS
            )
            fire_seed = pool[
                episode_number % len(pool)
            ]
            map_seed = map_rng.choice(map_seeds)
            agent_start = (
                map_rng.choice(starts_by_map[map_seed])
                if random_agent_start
                else None
            )
            row = play_training_episode(
                env,
                agent,
                fire_seed,
                episode_number,
                map_seed=map_seed,
                agent_start=agent_start,
                record_map_context=(
                    len(map_seeds) > 1 or random_agent_start
                ),
            )
            writer.writerow(row)

    agent.save(q_path)
    state_count = len(agent.q)
    print(
        "{} seed={} episodes={} states={} q_file={}".format(
            algorithm,
            training_seed,
            episodes,
            state_count,
            q_path,
        )
    )
    return csv_path, q_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algorithm",
        choices=("q_learning", "sarsa", "n_step_sarsa"),
        required=True,
    )
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-decay", type=float, default=0.999)
    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--training-seed", type=int, default=0)
    parser.add_argument(
        "--backend",
        choices=("dict",),
        default="dict",
    )
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--run-name")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        args.algorithm,
        args.episodes,
        args.alpha,
        args.gamma,
        args.epsilon_decay,
        args.n_step,
        args.training_seed,
        args.output_dir,
        args.run_name,
        args.backend,
    )
