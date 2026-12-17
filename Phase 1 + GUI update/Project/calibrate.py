import random
import statistics

import config
from env import BURNING, FOREST, ForestFireEnv


def fire_only_calibration(episodes=config.FIRE_ONLY_CALIBRATION_EPISODES):
    burned_fractions = []
    for episode in range(episodes):
        env = ForestFireEnv(seed=10000 + episode, fixed_layout=True, fixed_fire=False)
        env.reset(seed=10000 + episode)
        env.agent_pos = None
        forest_tile_count = sum(
            terrain in (FOREST, BURNING)
            for terrain in env._terrain.values()
        )
        max_fire_ticks = (
            config.MAX_EPISODE_ACTIONS_MULTIPLIER * forest_tile_count
        )
        fire_ticks = 0
        while env.fire_tiles:
            if fire_ticks >= max_fire_ticks:
                raise RuntimeError("Fire-only calibration exceeded its tick limit")
            for _ in range(config.FIRE_TICK_SUBDIVISIONS):
                env._advance_fire_subtick()
            env._advance_fire_spread_one_tick()
            fire_ticks += 1
        burned_fractions.append(
            1.0 - (env._health_left() / env.starting_forest_health)
        )
    return {
        "episodes": episodes,
        "mean_forest_burned_fraction": statistics.mean(burned_fractions),
        "stdev_forest_burned_fraction": statistics.pstdev(burned_fractions),
    }


def random_agent_calibration(episodes=config.RANDOM_CALIBRATION_EPISODES):
    step_counts = []
    rewards = []
    for episode in range(episodes):
        env = ForestFireEnv(seed=20000 + episode, fixed_layout=True, fixed_fire=False)
        rng = random.Random(30000 + episode)
        env.reset(seed=20000 + episode)
        total_reward = 0.0
        while not env.done:
            valid = env.get_valid_actions()
            _, reward, done, info = env.step(rng.choice(valid))
            total_reward += reward
        step_counts.append(env.actions_taken)
        rewards.append(total_reward)
    return {
        "episodes": episodes,
        "mean_steps": statistics.mean(step_counts),
        "mean_reward": statistics.mean(rewards),
        "stdev_reward": statistics.pstdev(rewards),
    }


if __name__ == "__main__":
    print("Fire-only:", fire_only_calibration())
    print("Random agent:", random_agent_calibration())
