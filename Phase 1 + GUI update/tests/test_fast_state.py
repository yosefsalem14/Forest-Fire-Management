import random
import unittest

import config
from env import ForestFireEnv


class FastStateTests(unittest.TestCase):
    def test_fast_state_matches_reference(self):
        original = config.FIRE_HIDDEN
        try:
            for hidden in (False, True):
                config.FIRE_HIDDEN = hidden
                env = ForestFireEnv(seed=config.DEFAULT_MAP_SEED)
                rng = random.Random(1)
                for fire_seed in range(40):
                    env.reset(seed=config.DEFAULT_MAP_SEED, fire_seed=fire_seed)
                    while True:
                        self.assertEqual(env.get_state(), env._get_state_reference())
                        if env.done:
                            break
                        env.step(rng.choice(env.get_valid_actions()))
        finally:
            config.FIRE_HIDDEN = original


if __name__ == "__main__":
    unittest.main()
