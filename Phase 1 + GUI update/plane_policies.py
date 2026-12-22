import random

from plane_env import (
    PLANE_ACTION_TO_ID,
    PLANE_MOVE_DELTAS,
)


def random_plane_agent(env, rng):
    return rng.choice(env.get_valid_actions())


def plane_rule_agent(env, state=None):
    valid = set(env.get_valid_actions())
    fill_action = PLANE_ACTION_TO_ID["FILL"]
    drop_action = PLANE_ACTION_TO_ID["DROP"]

    if env.bucket_units < env.drop_action_units:
        if fill_action in valid:
            return fill_action
        sources = tuple(
            pos
            for pos, units in env.water_sources.items()
            if units > 0
        )
        if sources:
            target = env._nearest_by_distance(sources)
            return _move_toward(env, target, valid)

    target = _best_drop_center(env)
    if target is not None:
        if target == env.agent_pos and drop_action in valid:
            return drop_action
        move = _move_toward(env, target, valid)
        if move is not None:
            return move

    return min(valid)


def _best_drop_center(env):
    fire_positions = tuple(sorted(env.fire_tiles))
    if not fire_positions:
        return None

    centers = (
        (row, col)
        for row in range(env.size)
        for col in range(env.size)
    )
    return min(
        centers,
        key=lambda center: (
            -sum(
                abs(center[0] - fire[0]) + abs(center[1] - fire[1]) <= 1
                and (
                    center[0] == fire[0]
                    or center[1] == fire[1]
                )
                for fire in fire_positions
            ),
            abs(center[0] - env.agent_pos[0])
            + abs(center[1] - env.agent_pos[1]),
            center[0],
            center[1],
        ),
    )


def _move_toward(env, target, valid):
    if target is None:
        return None
    current_distance = (
        abs(target[0] - env.agent_pos[0])
        + abs(target[1] - env.agent_pos[1])
    )
    for action_id, (row_delta, col_delta) in enumerate(PLANE_MOVE_DELTAS):
        next_pos = (
            env.agent_pos[0] + row_delta,
            env.agent_pos[1] + col_delta,
        )
        if (
            action_id in valid
            and abs(target[0] - next_pos[0])
            + abs(target[1] - next_pos[1])
            < current_distance
        ):
            return action_id
    return None
