# drop the 3x3 window (index 7), keep the other 8 values
def small_state(env):
    s = env.get_state()
    return s[:7] + s[8:]


def small_from_full(state):
    return state[:7] + state[8:]
