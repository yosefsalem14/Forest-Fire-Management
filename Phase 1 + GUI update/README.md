# Forest Fire Management with Reinforcement Learning

## Phase 1: Environment

Phase 1 implements the 6x6 fire environment, damage-based fire spread, firefighter
actions, action masking, an interactive tile-grid renderer and unit tests.
The default map has five refill sources. Other seeds generate three to six
scattered or line-connected sources; a bridge appears only in a connected
straight line containing at least three water tiles. Forest remains connected
for fire spread, and a bridge's two approach tiles stay clear of water.
The settled water supply is 30 litres per source (3 units). Each source
provides exactly one bucket, so 15 units are available across five sources.

### Install

Use Python 3.10 or newer:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python .\calibrate.py
python .\play.py
```

`play.py` opens the interactive board. Trees darken as their health falls;
burning tiles show a flame (small and yellow when young, large and red when
mature) with a tag such as `mature 2u` (the units of water still needed) and a
health bar. Extinguished tiles get a cyan frame and keep their health bar, burnt
tiles are black, and the firefighter carries a three-pip bucket. Extinguished
forest can catch fire again; burnt tiles cannot. At 100 damage a burning tile
gets its final spread attempt before it burns out.

Controls (all also available as buttons or by clicking a neighbouring tile):

- Arrows or WASD move; Shift+arrows or IJKL drop water; F fills; Space waits.
- Clicking a burning neighbour drops water, a walkable neighbour moves, and a
  neighbouring water source fills.
- U or Ctrl+Z undoes (the random stream is restored too); R starts a new episode;
  P toggles random auto-play with a speed slider.
- Hints outline what is possible: dashed yellow = can move, blue = drop target,
  white = can fill. Untick **Hints** to hide them.
- The side panel shows the bucket, forest health left, burning tiles, actions,
  running return and a log of every move. When the fire is out the board gets a
  green frame and the panel shows the share of forest saved.

Use **Map seed** (Fixed, default `2024`, or Random) and **Fire seed** (blank =
random) to choose an episode, then **New episode**. The map seed fixes the
terrain; the fire seed fixes the fire start and spread, and the status panel
always shows both. **Restart same** replays the current episode from the start.
**Random fire start** off uses the fixed debug position at `(5, 5)`. Carrying
movement advances the fire by 1.5 ticks per move.

For reproducible episodes, call `reset(seed=map_seed, fire_seed=episode_seed)`.
Calling `reset(seed)` alone is now fully repeatable.
The optional `fire_seed` reproduces both the random fire start and the fire
spread. Spread rolls are assigned per tile and direction on each fire tick, so
skipped spread candidates do not shift later random outcomes.

`FIRE_HIDDEN = False` by default so initial learning runs get the fire's
direction, distance, and water need. Set it to `True` only after adding viewed
tile memory and a direction-to-nearest-unviewed feature; without those, the
agent forgets where it has searched. The GUI always shows the full map.
`calibrate.py`'s fire-only calibration advances fire ticks directly without
agent actions or an agent-protected tile.

### Environment API

- `reset(seed=None, fire_seed=None) -> state`
- `step(action) -> (state, reward, done, info)`
- `get_valid_actions() -> list[int]`
- `action_mask() -> tuple[int, ...]`
- `render() -> str`

The 10 actions are listed in `config.py`. Pass either an action name or an action
index to `step`.

The state direction features point to the first move of the shortest walkable
path. Its source-level feature is `0` when empty, `1` for 10-20 L left, `2` for
30-50 L, and `3` for 60 L or more.

## Phase 4: Tabular Learners

The learning state uses `small_state(env)`: it removes the 3x3 visual window,
keeps eight learning features, and always contains only hashable values.

The tabular implementation is in `agents.py`. It supports:

- Q-learning
- one-step SARSA
- n-step SARSA

Every exploration, greedy choice, and next-state Q-learning max uses the
environment's valid-action mask. Training and test fire seeds are disjoint:

- training: independent pools of 1,000 fire seeds per training seed, in the
  ranges `10000–10999`, `11000–11999`, `12000–12999`, `13000–13999`, and
  `14000–14999`
- validation: seeds `500` through `999`
- test: seeds `1000` through `1499`

Train a learner:

```powershell
python train.py --algorithm q_learning --episodes 10000 --alpha 0.05 --gamma 0.95 --epsilon-decay 0.9995 --training-seed 0
python train.py --algorithm sarsa --episodes 10000 --alpha 0.05 --gamma 0.95 --epsilon-decay 0.999 --training-seed 0
python train.py --algorithm n_step_sarsa --episodes 10000 --alpha 0.05 --gamma 0.95 --epsilon-decay 0.999 --n-step 3 --training-seed 0
```

Training writes a per-episode log CSV and a JSON Q-table in `results/`. The
logs contain episode score, saved fraction, steps, epsilon and states visited.
Plot smoothed learning curves from the five final training seeds:

```powershell
python plot_learning_curves.py --window 500
```

Evaluate a saved table greedily on the first 100 test fire seeds:

```powershell
python evaluate.py "results\q_learning_td_seed0_q.json" --number 100 --first-seed 1000
```

## Phase 5: Validation Sweep

The sweep uses validation fire seeds `500–999` only. Test fire seeds
`1000–1499` are not passed to the sweep.

```powershell
python sweep_phase5.py --episodes 10000 --validation-number 500 --training-seeds 3
```

Use `--output-dir` to keep sweep artifacts separate from the main results:

```powershell
python sweep_phase5.py --output-dir results\sweep
```

After seeds 0, 1 and 2 are trained for each algorithm, create the held-out
cross-seed summary:

```powershell
python summarize_phase4.py
```

### Sweep and report results

`run_sweep_parallel.py` produced the validation sweep artifacts in
`results\sweep\`. `sweep_phase5.py` is the sequential implementation kept for
small smoke sweeps and as a reference. Final sweep results are noisy: no setting
is a guaranteed optimum, and the top settings should be described as the best
of a noisy sweep. The top SARSA settings differ by only 0.004 saved, and the
top four Q-learning settings differ by less than 0.01. SARSA validation scores
also fell from about 0.66 to 0.61 on the held-out test set, so validation rank
is not stable evidence of an optimum.

Across the first 100 held-out test fire seeds (`1000–1099`), n-step-5 averages
0.690 saved across five training seeds, compared with 0.836 for the rule-based
baseline. Larger n improves the result up to n = 13: n = 7 saves 0.721,
n = 10 saves 0.755, and n = 13 saves 0.780. n = 20 and n = 30 do not improve
the test result: they save 0.755 and 0.749. n = 13 remains below the rule
baseline. n = 7, n = 10, n = 13, n = 20 and n = 30 were added after the
initial sweep and evaluated on validation seeds `500–999`; they save 0.748,
0.768, 0.794, 0.776 and 0.780 there. The 3-seed validation sweep scores are
0.736, 0.760, 0.787, 0.781 and 0.772 for n = 7, 10, 13, 20 and 30.
The larger-n trend is not monotonic: n = 13 is the best tested setting on
test and 5-seed validation. The mean values are cross-seed results, not the
score of one table. The gap is not explained by
missing information:
`rule_agent` has no map knowledge and uses the valid-action mask plus the same
state features relevant to the learner, including bucket level, source level,
and nearest-source and nearest-fire directions.

The episode traces identify the learned behavior behind the gap. For fire seed
1031, the rule finishes in 16 actions while all five n-step-10 tables need
39–61 actions. The rule wins by 0.348 saved. For 1091 the rule uses 15 actions
and wins by 0.327; for 1023 the rule uses 15 actions and wins by 0.297. These
agent traces repeatedly alternate movement directions, circle, and delay
successful drops. The learner has therefore learned a policy that is less
direct than the rule policy; this is not a missing-information failure.

The omitted agent position makes the learning state partially observable:
the same eight-feature tuple can occur at different positions, so one greedy
action cannot be correct everywhere. The trace evidence supports state
aliasing and poor policy learning as a plausible mechanism, but it does not
prove that aliasing is the only cause. `0.755` versus `0.836` should be
reported as observed performance, not as evidence of validation overfitting.
The sweep score differences remain consistent with selection noise.

Seed-matched episode comparisons run all five tables for the selected n-step
value over the specified test range:

```powershell
python compare_episodes.py --number 100 --first-seed 1000 --n-step 13
```
