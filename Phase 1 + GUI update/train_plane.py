import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor
import statistics

import config
from plane_agent import PlaneTabularAgent
from plane_env import PlaneFireEnv


def train_model(
    training_seed,
    episodes,
    n_step,
    alpha,
    gamma,
    epsilon_decay,
    output_dir,
    map_seed=config.DEFAULT_MAP_SEED,
    movement_tick_cost=1.0,
    grid_size=6,
    map_seeds=None,
    observation_mode="summary",
):
    map_seeds = (map_seed,) if map_seeds is None else tuple(map_seeds)
    if not map_seeds:
        raise ValueError("At least one map seed is required")
    env = PlaneFireEnv(
        seed=map_seed,
        fixed_layout=True,
        fixed_fire=False,
        size=grid_size,
        movement_tick_cost=movement_tick_cost,
    )
    agent = PlaneTabularAgent(
        algorithm="n_step_sarsa",
        alpha=alpha,
        gamma=gamma,
        epsilon=config.EPSILON_START,
        epsilon_end=config.EPSILON_END,
        epsilon_decay=epsilon_decay,
        n_step=n_step,
        seed=training_seed,
        grid_size=grid_size,
        movement_tick_cost=movement_tick_cost,
        observation_mode=observation_mode,
    )
    os.makedirs(output_dir, exist_ok=True)
    run_name = "plane_n{}_a{}_m{}_seed{}".format(
        n_step,
        format(alpha, "g"),
        format(movement_tick_cost, "g"),
        training_seed,
    )
    training_path = os.path.join(output_dir, run_name + "_training.csv")
    q_path = os.path.join(output_dir, run_name + "_q.json")
    fire_seeds = config.TRAINING_FIRE_POOLS[training_seed]
    saved_fractions = []
    scores = []

    with open(training_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "episode",
                "map_seed",
                "fire_seed",
                "score",
                "saved_fraction",
                "actions",
                "ticks",
                "water_used",
                "epsilon",
                "states_seen_episode",
            ),
        )
        writer.writeheader()

        for episode in range(episodes):
            fire_seed = fire_seeds[episode % len(fire_seeds)]
            episode_map_seed = map_seeds[episode % len(map_seeds)]
            env.reset(seed=episode_map_seed, fire_seed=fire_seed)
            state = agent.state_for(env)
            agent.reset_episode()
            episode_score = 0.0
            visited_states = set()
            action = agent.epsilon_greedy(
                state,
                env.get_valid_actions(),
            )
            info = {}

            while not env.done:
                visited_states.add(state)
                _, reward, done, info = env.step(action)
                next_state = agent.state_for(env)
                episode_score += reward
                next_action = None
                if not done:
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
                )
                state = next_state
                action = next_action

            agent.finish_episode()
            agent.decay_epsilon()
            saved_fraction = info["health_saved_fraction"]
            saved_fractions.append(saved_fraction)
            scores.append(episode_score)
            writer.writerow({
                "episode": episode,
                "map_seed": episode_map_seed,
                "fire_seed": fire_seed,
                "score": episode_score,
                "saved_fraction": saved_fraction,
                "actions": info["actions_taken"],
                "ticks": info["ticks_elapsed"],
                "water_used": info["water_used"],
                "epsilon": agent.epsilon,
                "states_seen_episode": len(visited_states),
            })

    agent.save(q_path)
    summary = {
        "training_seed": training_seed,
        "episodes": episodes,
        "mean_training_saved": statistics.mean(saved_fractions),
        "mean_training_score": statistics.mean(scores),
        "state_count": len(agent.q),
        "movement_tick_cost": movement_tick_cost,
        "observation_mode": observation_mode,
        "grid_size": grid_size,
        "map_seeds": map_seeds,
        "q_file": q_path,
        "training_file": training_path,
    }
    print(summary)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train n-step SARSA in the isolated plane environment."
    )
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--training-seeds", type=int, default=5)
    parser.add_argument("--first-training-seed", type=int, default=0)
    parser.add_argument("--n-step", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-decay", type=float, default=0.9995)
    parser.add_argument("--movement-tick-cost", type=float, default=1.0)
    parser.add_argument("--map-seed", type=int, default=config.DEFAULT_MAP_SEED)
    parser.add_argument("--grid-size", type=int, choices=(6, 8), default=6)
    parser.add_argument(
        "--observation-mode",
        choices=("summary", "full_map"),
        default="summary",
    )
    parser.add_argument("--first-map-seed", type=int)
    parser.add_argument("--map-count", type=int, default=1)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output-dir", default="results/phase8_training")
    return parser.parse_args()


def main():
    args = parse_args()
    if min(args.episodes, args.training_seeds, args.workers) <= 0:
        raise SystemExit("episodes, training-seeds, and workers must be positive")
    if args.n_step <= 0:
        raise SystemExit("n-step must be positive")
    if args.map_count <= 0:
        raise SystemExit("map-count must be positive")
    if args.first_map_seed is None and args.map_count != 1:
        raise SystemExit(
            "first-map-seed is required when map-count is greater than one"
        )
    if (
        args.first_training_seed < 0
        or args.first_training_seed + args.training_seeds
        > len(config.TRAINING_FIRE_POOLS)
    ):
        raise SystemExit(
            "training seeds must fit within the available disjoint fire pools"
        )
    if not 0.0 <= args.gamma <= 1.0:
        raise SystemExit("gamma must be between 0 and 1")
    if not 0.0 < args.alpha <= 1.0:
        raise SystemExit("alpha must be in (0, 1]")
    if not 0.0 < args.epsilon_decay <= 1.0:
        raise SystemExit("epsilon-decay must be in (0, 1]")
    seeds = range(
        args.first_training_seed,
        args.first_training_seed + args.training_seeds,
    )
    map_seeds = (
        (args.map_seed,)
        if args.first_map_seed is None
        else tuple(
            range(
                args.first_map_seed,
                args.first_map_seed + args.map_count,
            )
        )
    )
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                train_model,
                seed,
                args.episodes,
                args.n_step,
                args.alpha,
                args.gamma,
                args.epsilon_decay,
                args.output_dir,
                args.map_seed,
                args.movement_tick_cost,
                args.grid_size,
                map_seeds,
                args.observation_mode,
            )
            for seed in seeds
        ]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
