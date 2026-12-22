import random
import unittest

import config
from env import BURNING, FOREST, FireTile
from plane_env import PLANE_ACTION_TO_ID, PlaneFireEnv
from plane_policies import plane_rule_agent, random_plane_agent


class PlanePolicyTests(unittest.TestCase):
    def setUp(self):
        self.env = PlaneFireEnv(
            seed=config.DEFAULT_MAP_SEED,
            fixed_layout=True,
            fixed_fire=True,
        )
        self.env.reset(seed=config.DEFAULT_MAP_SEED)

    def test_random_policy_only_returns_a_valid_action(self):
        action = random_plane_agent(self.env, random.Random(12))
        self.assertIn(action, self.env.get_valid_actions())

    def test_rule_refills_when_below_three_units_over_water(self):
        self.env.agent_pos = (2, 1)
        self.env.bucket_units = 2
        self.assertEqual(
            plane_rule_agent(self.env),
            PLANE_ACTION_TO_ID["FILL"],
        )

    def test_rule_flies_to_nearest_source_when_low_on_water(self):
        self.env.bucket_units = 0
        self.assertEqual(
            plane_rule_agent(self.env),
            PLANE_ACTION_TO_ID["MOVE_E"],
        )

    def test_rule_drops_at_center_covering_most_burning_tiles(self):
        for pos in tuple(self.env.fire_tiles):
            self.env._terrain[pos] = FOREST
            del self.env._fire_data[pos]
        self.env.fire_tiles.clear()
        cluster = ((3, 3), (3, 4), (4, 3))
        for pos in cluster:
            self.env.fire_tiles.add(pos)
            self.env._terrain[pos] = BURNING
            self.env._fire_data[pos] = FireTile()
        self.env.bucket_units = 3
        self.env.agent_pos = (3, 3)

        self.assertEqual(
            plane_rule_agent(self.env),
            PLANE_ACTION_TO_ID["DROP"],
        )


if __name__ == "__main__":
    unittest.main()
