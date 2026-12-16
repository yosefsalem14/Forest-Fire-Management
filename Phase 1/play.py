import config
from env import ForestFireEnv
from renderer import render


def main():
    env = ForestFireEnv(
        seed=config.DEFAULT_MAP_SEED, fixed_layout=True, fixed_fire=False
    )
    env.reset(seed=config.DEFAULT_MAP_SEED)
    render(env)


if __name__ == "__main__":
    main()
