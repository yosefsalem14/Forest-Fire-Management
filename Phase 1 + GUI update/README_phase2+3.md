# Phase 2 and Phase 3

## Files

Put these in the `Phase 1 + GUI update` folder, next to `config.py` and `env.py`.

Phase 2 (baselines):
- `policies.py`: `random_agent` picks a random legal move. `rule_agent` follows 5 simple rules.
- `run_baselines.py`: plays the requested number of test-seed games with each agent and saves `results/phase2_baselines.csv`.

Phase 3 (state and reward):
- `state.py`: `small_state(env)` removes the 3x3 window (index 7) from `get_state()`.
- `reward_table.py`: lists the reward values in one dictionary.
- `count_random.py`: plays 500 random games and counts unique states.

## How to run

Open a terminal in `Phase 1 + GUI update` and run:

    python run_baselines.py 500
    python reward_table.py
    python count_random.py

## Results

Phase 2 (500 games each, fire seeds 1000 to 1499, corrected fire-spread timing):
- Random: average score 6.35, average saved 0.279595.
- Rule-based: average score 80.57, average saved 0.850522.

Phase 3:
- Unique states, random games, without window: 2595.
- 2595 states x 10 actions = 25,950 table values, small enough for a Q-table.

## Decisions

- The window is removed in Tier 1, because the agent sees the whole map.
- The agent's position is not in the state. It always starts at (0, 0).
- The reward is kept as it is: -0.01 per point of forest lost, 100 x fraction saved at the end, 0 per step.
