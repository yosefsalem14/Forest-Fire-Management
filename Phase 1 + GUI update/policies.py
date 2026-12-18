import random
import config

# action numbers (same order as config.py)
# 0 = up, 1 = right, 2 = down, 3 = left
# 4 = fill, 5-8 = drop up/right/down/left, 9 = wait


def random_agent(env, rng):
    valid = env.get_valid_actions()
    return rng.choice(valid)


def rule_agent(env, state):
    valid = env.get_valid_actions()
    has_water = env.bucket_units > 0

    # rule 1: if I have water and I am next to fire, drop it
    if has_water:
        for action in [5, 6, 7, 8]:
            if action in valid:
                return action

    # rule 2: if I am next to a water tank and the bucket is not full, fill
    if 4 in valid and env.bucket_units < config.BUCKET_CAPACITY_UNITS:
        return 4

    # rule 3: if the bucket is empty, go to the nearest tank that has water
    # state[3] = direction to tank, state[5] = tank level (0 means empty)
    if not has_water and state[5] > 0 and state[3] < 4:
        if state[3] in valid:
            return state[3]

    # rule 4: go to the nearest fire
    # state[1] = direction to fire
    if state[1] < 4 and state[1] in valid:
        return state[1]

    # rule 5: nothing to do, wait
    if 9 in valid:
        return 9
    return valid[0]
