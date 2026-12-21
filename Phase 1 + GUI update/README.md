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
  P toggles auto-play with a speed slider.
- Hints outline what is possible: dashed yellow = can move, blue = drop target,
  white = can fill. Untick **Hints** to hide them.
- The side panel shows the bucket, forest health left, burning tiles, actions,
  running return and a log of every move. When the fire is out the board gets a
  green frame and the panel shows the share of forest saved.

Use **Map seed** to choose **Trained 2024**, **Fixed**, or **Random**, then
press **New episode**. The bundled models were trained on map seed `2024`;
their training seeds vary the learner's RNG, not the map. **Fixed** lets you
enter another map seed, while **Random** generates a new map seed per episode.
The separate **Fire seed** field (blank = random) fixes the fire start and
spread; the status panel shows both seeds. **Restart same** replays the current
episode from the start. **Random fire start** off uses the fixed debug position
at `(5, 5)`. Carrying movement advances the fire by 1.5 ticks per move.

The **Policy** selector can choose random auto-play, the full-view trained
agent, or the local-view trained agent. The Q-table path defaults to the
Phase 5/6 seed-0 table for that mode. Use **Browse** to choose another table,
then **Load**. The local agent uses `VIEW_MODE = "local_no_window"` and the
full agent uses `VIEW_MODE = "full"`; mismatched table modes are rejected. The
local agent senses a 5x5 area to update its remembered map, while its learned
state omits the tile-window feature.
During local-agent autoplay, the GUI suppresses a move that would repeat an
already repeated two- or three-position cycle when another legal action exists.
This is a GUI-only guard; training and offline evaluations still use the raw
Q-table policy.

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

The final summary evaluates every saved table on all 500 test fire seeds
(`1000–1499`):

```powershell
python final_results.py
```

## Phase 5: Validation Sweep

The sweep uses validation fire seeds `500–999` only. Test fire seeds
`1000–1499` are not passed to the sweep. The n-step sweep tunes alpha, gamma
and epsilon decay independently for each n value; it no longer reuses SARSA's
best setting.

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
is a guaranteed optimum; describe the selected setting as the best of a noisy
sweep. The top two SARSA settings differ by only 0.004 saved and the top four
Q-learning settings by less than 0.01. These small margins are consistent with
selection noise and do not establish that one setting is truly better.

To reduce disk use after the completed sweep, per-setting Q-tables and training
logs were removed. The aggregate sweep results, per-seed validation summary,
and per-fire validation CSVs remain; rerunning the sweep recreates its
intermediate tables and logs.

The best validation setting in the completed sweep is n = 50, alpha 0.1,
gamma 0.9, epsilon decay 0.9995, trained for 10,000 episodes. It saved 0.846164
on the 500 validation fire seeds across three training seeds. On the held-out
test set (`1000–1499`), five separately trained n=50 tables saved an average
fraction of 0.843861. These are fresh results using the corrected fire-spread
timing; no 20,000- or 30,000-episode runs are included.

The refreshed Phase 2 rule baseline saved 0.850522 on the same 500 test fire
seeds, compared with 0.279595 for the random policy. Thus the selected n=50
learner is 0.006661 (about 0.67 percentage points) below the rule baseline.
This result measures the current policies; it does not diagnose why the learned
policy falls short. The rule has no map knowledge and uses the same state
features available to the learner, including bucket and source levels and the
nearest-source and nearest-fire directions, together with the valid-action
mask. The gap is therefore not due to missing map information.

Refresh the Phase 2 baselines, evaluate the final tables, and regenerate the
Phase 5 plot:

```powershell
python run_baselines.py 500
python final_results.py
python plot_learning_curves.py --phase 5 --seed-count 5 --window 500
```

The Phase 5 SVG shows the five-seed smoothed training curves and horizontal
random/rule score references calculated from the 500 test seeds. The curve CSV
and SVG are written to `results\phase5_learning_curves.csv` and
`results\phase5_learning_curves.svg`. The refreshed raw baseline episodes are in
`results\phase2_baselines.csv`.

Compare seed-matched episodes for the selected n-step value if trace-level
diagnosis is needed:

```powershell
python compare_episodes.py --number 100 --first-seed 1000 --n-step 50
```

For the local-view loop diagnosis, compare the seed-0 local table on all 500
test fire seeds and record the state and position at each decision:

```powershell
python compare_episodes.py --number 500 --first-seed 1000 --q-file results\n_step_sarsa_n50_local_no_window_5x5_10k_seed0_q.json --output-dir debugging\loop_analysis_5x5 --n-step 50 --view-mode local_no_window
```

The trace records the agent position, local view radius, tick remainder, state
key, legal actions, and greedy action set. On the same 500 test seeds in local
mode, the seed-0 learner saved 0.7989 on average and the local-mode rule
comparator saved 0.8517. This is a diagnostic comparison, not the Phase 2
full-view baseline. In the raw-policy learner trace, 2,317 of 6,200 adjacent
movement pairs were immediate reversals (37.4%). The rate was 43.9% when both
moves started with water in the bucket and 25.9% otherwise.

In this 5x5 run, 10 reversals (0.4% of all reversals) had the same state key
and tick remainder before both moves despite starting at different positions;
9 had a unique greedy action at both positions. This is substantially less
common than in the earlier radius-1 trace, though it does not rule out other
causes of reversals. Among 537 observed non-phase-state/legal-action contexts
seen in both remainder phases, 348 had different greedy action sets. All 1,740
reversals where both consecutive moves started with water also toggled the
remainder; that correlation alone does not establish phase as the cause.

The GUI-only cycle guard reduced episodes ending in a repeated short cycle
from 78 to 36 for this table on the same seeds. Mean saved fraction changed
from 0.7989 to 0.7976 and mean actions from 20.64 to 21.20. These are GUI
behavior measurements; the Phase 6 policy metrics remain unguarded.

## Phase 6: Partial Observability

Phase 6 uses the selected Phase 5 setting (n = 50, alpha `0.1`, gamma `0.9`,
epsilon decay `0.9995`) and compares full view with local 5x5 sensing. Both
modes use 10,000 training episodes and ten training seeds.
Set `VIEW_MODE = "local_no_window"` in `config.py` for the local-view mode.

The local environment updates remembered terrain and source levels from a 5x5
area around the agent. Its `local_no_window` learning state adds the direction
to the nearest unviewed tile, computes directions and distances from that
remembered map, and omits the 5x5 tile-window feature. Fire remains visible.
Local tables record their sensing radius; the earlier radius-1 tables are
rejected rather than loaded with the new state semantics. Full-view behavior
remains available with `VIEW_MODE = "full"`.

Each saved Q file records `view_mode`; local tables also record
`local_view_radius`. Loading rejects tables with a different local radius.
The new local tables use the `_local_no_window_5x5_` filename marker.
The obsolete radius-1 local Q-tables and training logs have been removed.

Train or reproduce all ten seeds for both modes:

```powershell
python train_phase6.py --episodes 10000 --seed-count 10 --output-dir results --view-mode full
python train_phase6.py --episodes 10000 --seed-count 10 --output-dir results --view-mode local_no_window
```

Evaluate both modes on all 500 test seeds, calculate fill statistics, and
regenerate the Phase 6 plot:

```powershell
python phase6_results.py
python phase6_fill_stats.py
python plot_learning_curves.py --phase 6 --seed-count 10 --window 500
```

Across ten training seeds and 500 test seeds per table, full view saved an
average 0.836252 (standard deviation 0.020633 across training seeds); local
5x5 local view saved 0.766312 (standard deviation 0.024737). The paired
full-minus-local difference was 0.069940, with a 95% interval of
0.053007–0.086872 across training seeds. Mean actions were 18.5746 for full
view and 23.4334 for local view.

The local GUI-only cycle guard reduced episodes ending in a repeated short
cycle from 78 to 36 for the seed-0 5x5 table on the same 500 test seeds. Mean
saved fraction changed from 0.7989 to 0.7976, and mean actions from 20.64 to
21.20. The guard affects GUI playback only; the Phase 6 policy metrics above
remain unguarded.

The full-view tables used at least one fill in 4,984 of 5,000 episodes and used
multiple fills in 1,944; 5x5 local view did so in 4,965 and 2,065 episodes,
respectively. These are counts of FILL actions and do not by themselves show
whether an agent returned to the same source. The Phase 6 curve and SVG are
written to `results\phase6_learning_curves.csv` and
`results\phase6_learning_curves.svg`.

## Step-cost experiment

As a focused alternative to rerunning the sweep, `run_step_cost_experiment.py`
trains the full-view n-step SARSA n=50 setting for 10,000 episodes at the
existing ten training seeds, changing only the per-action reward from 0 to
-0.02. Both the baseline and candidate are evaluated on the same 500 test fire
seeds using the original zero-cost task reward.

The baseline saved 0.836251 on average and took 18.5746 actions per episode;
the step-cost candidate saved 0.835707 and took 18.7614 actions. Immediate
movement reversals fell from 37.00% to 35.58%. Across the ten paired training
seeds, the candidate-minus-baseline saved-fraction difference was -0.000544
(95% paired t interval -0.012207 to 0.011119), and the reversal-rate difference
was -1.42 percentage points (95% interval -2.92 to +0.09 points). This
exploratory run does not show a reliable saved-fraction or action-count
improvement; the lower observed reversal rate is suggestive but uncertain, so
the current zero-cost model remains the baseline.

The Q-tables, per-seed evaluation summaries, paired differences, and experiment
settings are in `results\step_cost_minus_0_02\`. Reproduce the run with:

```powershell
python run_step_cost_experiment.py
```

## Fire-timing diagnostics

Run a quick, non-destructive check of saved Q-tables plus the random and rule
policies:

```powershell
python debugging\debug_quick_eval.py --number 10 --first-seed 1000 --output-dir debugging\current
```

This writes `debugging\current\quick_eval.csv` and does not overwrite the
current `results\` files. It reports and skips local Q-tables trained with a
different sensing radius. The pre-fix mode discards the leftover half-tick
after each action; the current mode carries it into the next action.

```powershell
python debugging\debug_quick_eval.py --number 10 --first-seed 1000 --output-dir debugging\pre_fix --tick-mode pre_fix
```

```powershell
python debugging\debug_plot.py --input debugging\current\quick_eval.csv --output-dir debugging\current
python debugging\debug_compare.py --previous debugging\pre_fix\quick_eval.csv --current debugging\current\quick_eval.csv --output-dir debugging
```

The debug scripts write their graphs and CSV reports under `debugging\`.
