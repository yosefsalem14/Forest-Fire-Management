# Phase 2: Baselines and metrics

## What this phase does

Phase 2 builds two fixed comparison agents and records how well they do.
The learning agents in Phase 3 must beat these baselines.

- **Random policy** (`RandomPolicy` in `policies.py`): picks any valid action at random.
- **Rule-based policy** (`RuleBasedPolicy` in `policies.py`): follows five priority rules:
  1. Drop water on an adjacent fire if carrying water.
  2. Fill up when next to a water source and the bucket is not full.
  3. If the bucket is empty, walk to a source that still has water.
  4. Otherwise, walk towards the nearest fire.
  5. Otherwise wait, or take any valid action.

## How to run

Put `policies.py` and `run_baselines.py` in the same folder as `config.py` and `env.py`
(the Phase 1 code). Then, from that folder, run:

```
python run_baselines.py          # 500 episodes per policy
python run_baselines.py 50       # quick check, 50 episodes per policy
```

The script prints one summary line per policy and writes one row per episode to
`results/phase2_baselines.csv`.

## Metrics

Each row of the CSV is one episode:

| Column | Meaning |
|---|---|
| `policy` | `random` or `rule_based` |
| `map_seed` | Map seed (2024, the default map) |
| `fire_seed` | Fire seed (fire start and spread) |
| `score` | Total episode reward, including the end bonus |
| `saved_fraction` | Share of starting forest health left at the end |
| `steps` | Actions taken until the fire went out |
| `drops` | Number of DROP actions |
| `fills` | Number of FILL actions |

## Results (500 episodes per policy, fire seeds 1000–1499, map seed 2024)

| Policy | Score (mean, SD) | Forest saved (mean, SD) | Steps (mean) | Episodes with no forest saved |
|---|---|---|---|---|
| Random | 7.8 (38.2) | 0.291 (0.294) | 52.5 | 83 of 500 |
| Rule-based | 82.2 (23.6) | 0.863 (0.181) | 17.3 | 0 of 500 |

The rule-based agent scored negative in 7 episodes, where it ran out of water
(for example, fire seed 1127: 29 drops, 85 steps).

## Done when

The rule-based agent clearly beats the random policy. This is met.
