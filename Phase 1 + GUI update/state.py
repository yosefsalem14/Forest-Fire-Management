import config


def small_state(env):
    s = env.get_state()
    if config.VIEW_MODE == "full":
        return s[:7] + s[8:]
    if config.VIEW_MODE == "full_window":
        return s[:7] + s[7:]
    if config.VIEW_MODE == "local":
        return s[:7] + (s[9],) + s[7:8] + (s[8],)
    if config.VIEW_MODE == "local_no_window":
        return s[:7] + (s[9],) + (s[8],)
    raise ValueError("Unknown VIEW_MODE: {}".format(config.VIEW_MODE))


def small_from_full(state):
    if config.VIEW_MODE == "full":
        return state[:7] + state[8:]
    if config.VIEW_MODE == "full_window":
        return state[:7] + state[7:]
    if config.VIEW_MODE == "local":
        return state[:7] + (state[9],) + state[7:8] + (state[8],)
    if config.VIEW_MODE == "local_no_window":
        return state[:7] + (state[9],) + (state[8],)
    raise ValueError("Unknown VIEW_MODE: {}".format(config.VIEW_MODE))
