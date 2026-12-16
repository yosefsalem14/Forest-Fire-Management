import unittest

import config
from env import ForestFireEnv
from renderer import (
    BRIDGE_COLOR,
    HEALTHY_FOREST_COLOR,
    WATER_COLOR,
    forest_color,
    tile_color,
)


class ForestGridRendererTests(unittest.TestCase):
    def setUp(self):
        seed = config.DEFAULT_MAP_SEED
        self.env = ForestFireEnv(seed=seed, fixed_layout=True, fixed_fire=True)
        self.env.reset(seed=seed)

    def test_forest_shade_darkens_with_health(self):
        healthy = forest_color(100)
        damaged = forest_color(50)
        destroyed = forest_color(0)

        self.assertEqual(healthy, HEALTHY_FOREST_COLOR)
        self.assertEqual(destroyed, "#000000")
        self.assertTrue(all(
            int(damaged[index:index + 2], 16)
            < int(healthy[index:index + 2], 16)
            for index in (1, 3, 5)
        ))

    def test_terrain_colors_and_damaged_tree_health(self):
        self.assertEqual(tile_color(self.env, (0, 0)), HEALTHY_FOREST_COLOR)
        self.assertEqual(tile_color(self.env, (2, 1)), WATER_COLOR)
        self.assertEqual(tile_color(self.env, (2, 2)), BRIDGE_COLOR)

        fire_pos = next(iter(self.env.fire_tiles))
        self.env._fire_data[fire_pos].health = 50
        self.assertEqual(tile_color(self.env, fire_pos), forest_color(50))


if __name__ == "__main__":
    unittest.main()
