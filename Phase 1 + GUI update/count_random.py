import random
import config
from env import ForestFireEnv
from state import small_state

env = ForestFireEnv(seed=config.DEFAULT_MAP_SEED)
rng = random.Random(12345)
seen = set()

for i in range(500):
    env.reset(seed=config.DEFAULT_MAP_SEED, fire_seed=1000 + i)
    seen.add(small_state(env))
    while not env.done:
        env.step(rng.choice(env.get_valid_actions()))
        seen.add(small_state(env))

print("states:", len(seen))
