"""Baseline policies for Phase 2.

Both policies take the environment and return one action id (0-9).
They only choose from env.get_valid_actions(), so they never break the action mask.
"""
import random

import config

MOVE_IDS = (
    config.ACTION_TO_ID["MOVE_N"],
    config.ACTION_TO_ID["MOVE_E"],
    config.ACTION_TO_ID["MOVE_S"],
    config.ACTION_TO_ID["MOVE_W"],
)
FILL_ID = config.ACTION_TO_ID["FILL"]
DROP_IDS = tuple(
    config.ACTION_TO_ID[name] for name in config.DROP_DELTAS
)
WAIT_ID = config.ACTION_TO_ID["WAIT"]

# Indices of the features in env.get_state() (see the Phase 1 README / env.py).
STATE_FIRE_DIRECTION = 1    # 0-3 = first move N/E/S/W towards nearest fire, 4 = none
STATE_SOURCE_DIRECTION = 3  # 0-3 = first move towards nearest source, 4 = none
STATE_SOURCE_LEVEL = 5      # 0 = empty, 1-3 = has water


class RandomPolicy:
    """Picks any valid action uniformly at random."""

    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, env, state):
        return self.rng.choice(env.get_valid_actions())


class RuleBasedPolicy:
    """Fixed priority rules:

    1. Drop water on an adjacent fire if carrying water.
    2. Fill if next to a non-empty source and the bucket is not full.
    3. If the bucket is empty and a source with water is reachable, walk to it.
    4. Otherwise walk towards the nearest fire.
    5. Otherwise wait, or pick any valid action as a last resort.
    """

    name = "rule_based"

    def act(self, env, state):
        valid = set(env.get_valid_actions())
        carrying = env.bucket_units > 0

        # 1. Drop on an adjacent burning tile.
        if carrying:
            for drop_id in DROP_IDS:
                if drop_id in valid:
                    return drop_id

        # 2. Fill up when next to a source.
        if FILL_ID in valid and env.bucket_units < config.BUCKET_CAPACITY_UNITS:
            return FILL_ID

        # 3. Empty bucket: go to a source that still has water.
        source_dir = state[STATE_SOURCE_DIRECTION]
        if not carrying and state[STATE_SOURCE_LEVEL] > 0 and source_dir < 4:
            if MOVE_IDS[source_dir] in valid:
                return MOVE_IDS[source_dir]

        # 4. Head for the fire.
        fire_dir = state[STATE_FIRE_DIRECTION]
        if fire_dir < 4 and MOVE_IDS[fire_dir] in valid:
            return MOVE_IDS[fire_dir]

        # 5. Fallbacks.
        if WAIT_ID in valid:
            return WAIT_ID
        return min(valid)
