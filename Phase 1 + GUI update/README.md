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

The **Mode** selector switches between **Firefighter** and **Plane** on the
same map and fire seed. Plane mode defaults to a rule policy with full-map
vision; the rule reads all active fires and water sources. The separate
n-step SARSA tables remain summary-state models and are labeled as such when
loaded; they are not full-vision models. Plane mode also offers random play
and 0.5- or 1.0-tick movement. It defaults to 0.5 and selects a matching
grid- and speed-specific trained table when the SARSA option is selected;
changing movement speed switches to the corresponding default table. Use the central **Drop
plus** button or Space to drop; click an adjacent tile to fly one step. The
status panel shows the plane's 12 state features, tank level, actions, elapsed
ticks, and water used. Undo and restart preserve the plane's half-tick timing
state.

The **Grid size** selector switches the firefighter environment between 6x6
and 8x8. The 8x8 mode uses randomized maps with 8–12 water sources and defaults
the trained policy to the 30,000-episode Phase 7 n=50, seed-0 table, which was
the stronger held-out follow-up than the 60,000-episode and 100-map tests.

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

The Phase 5 figure shows six selected five-seed curves; its shaded band is the
per-episode min-to-max across seeds. The SVG draws every tenth smoothed point
to keep the file small, while the curve CSV retains every episode. Training
curves retain 5% epsilon exploration: the n=50 training return ends near 74.5,
while its greedy test score is 79.7, so the two are not directly comparable.
The curve CSV and SVG are written to `results\phase5_learning_curves.csv` and
`results\plots\phase5_learning_curves.svg`. The refreshed raw baseline episodes are in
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
0.050398–0.089481 across training seeds. This is a paired Student's t interval
with 9 degrees of freedom (10 matched training seeds); the earlier 0.053007–
0.086872 interval used 1.96 and was too narrow. Mean actions were 18.5746 for
full view and 23.4334 for local view.
The local training curve is still rising at episode 10,000, so the measured
seven-point test gap is specific to this equal 10,000-episode budget. A longer
local-view run is needed to tell whether the gap shrinks.

The state chooses the nearest fire by minimum distance over `fire_tiles`, a
set. When multiple fires are equally close, the tie is not broken by a stable
tile-position order. A copy of the environment produced different states in
143 of 4,563 checked steps (3.1%) under the same seed trace, so GUI undo/replay
may show a different state in these ties. This is a reproducibility limitation,
not evidence that the reported seeded evaluations are invalid. Do not change
the tie-break without treating it as a state-definition change and retraining
the affected tables.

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
`results\plots\phase6_learning_curves.svg`.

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

## Phase 7: Generalization on unseen maps and starts

The environment already generates seeded 6x6 layouts. `reset` now also accepts
an `agent_start=(row, column)` forest tile; the fire start is selected from the
remaining forest, independently from the map layout. The first Phase 7 check
transfers the existing full-view n-step SARSA n=50 table (no retraining) to
unseen map seeds and multiple starts, with the rule policy evaluated on the
same episodes. The default run covers map seeds 2025-2044, five sampled forest
starts per map, and 50 fire seeds per start. These are exploratory transfer
results, not a new held-out training benchmark or evidence about 8x8 maps.

Run it with:

```powershell
python phase7_generalization.py
```

Episode-level results and map/start-level summaries are written separately to
`results\phase7_generalization.csv` and
`results\phase7_generalization_summary.csv`. Summary means are averaged across
map/start groups, with variation reported across those groups rather than
treating every fire episode as an independent map.

The first transfer test completed 5,000 episodes per policy over 20 maps, five
starts per map, and 50 fire seeds per start. The existing fixed-map table saved
0.599 on average across map/start group means (SD 0.157); the rule baseline
saved 0.843 (SD 0.099). This is weak transfer, not evidence that randomized
training cannot work. It motivates a controlled retraining experiment using
the selected n=50 SARSA setting, with no algorithm or reward change:

```powershell
python train_phase7.py
```

By default this trains five learner seeds for 10,000 episodes each, using map
seeds 3000-3019 and randomized forest starts. The evaluation maps (2025-2044)
and fire seeds (1500-1549) are separate from those training inputs. Evaluate
each resulting table using the same fixed map/start/fire test set:

```powershell
0..4 | ForEach-Object {
    python phase7_generalization.py `
        --q-file "results\phase7_training\phase7_n50_seed$($_)_q.json" `
        --output "results\phase7_generalization_seed$($_).csv"
}
```

On the same held-out evaluation, the five randomized-training models averaged
0.716 saved across map/start groups (SD 0.022 across training seeds; individual
means 0.692-0.736). This improves 11.7 percentage points over the fixed-map
table, but remains 12.7 points below the rule baseline at 0.843. The random
training used 6x6 maps only. The optional 8x8 run uses the same n=50 setting
and randomized starts. It uses map seeds 5000-5019 for training; the held-out
evaluation uses map seeds 2025-2044, five starts per map, and fire seeds
1500-1549 (5,000 episodes per model).

```powershell
python train_phase7.py --grid-size 8 --first-map-seed 5000 --map-count 20 --output-dir results\phase7_training_8x8
```

Once trained, evaluate each table on the held-out 8x8 maps:

```powershell
0..4 | ForEach-Object {
    python phase7_generalization.py --grid-size 8 `
        --q-file "results\phase7_training_8x8\phase7_n50_seed$($_)_q.json" `
        --output "results\phase7_generalization_8x8_seed$($_).csv"
}
```

These initial 8x8 runs used 3-6 water sources, the same count range as 6x6.
With gamma 0.9, the five models averaged 0.140 saved (SD 0.016 across training
seeds; individual means 0.119-0.162), against 0.603 for the rule baseline. A
focused discount-factor check trained another five models with gamma 0.99:

```powershell
python train_phase7.py --grid-size 8 --gamma 0.99 --first-map-seed 5000 --map-count 20 --output-dir results\phase7_training_8x8_g099

0..4 | ForEach-Object {
    python phase7_generalization.py --grid-size 8 `
        --q-file "results\phase7_training_8x8_g099\phase7_n50_seed$($_)_q.json" `
        --output "results\phase7_generalization_8x8_g099_seed$($_).csv"
}
```

Gamma 0.99 averaged 0.137 saved (SD 0.008 across training seeds; individual
means 0.127-0.148), again against the 0.603 rule baseline. Increasing gamma
therefore did not improve transfer under that water range.

To check whether the 8x8 setup was unusually water-scarce, randomized map
generation now uses 3-6 water sources on 6x6 and 8-12 on 8x8. The same size-based
rule is used for both training and evaluation. The 6x6 results above are
unchanged. Retrain the n=50 learner with gamma 0.9 using:

```powershell
python train_phase7.py --grid-size 8 --gamma 0.9 --first-map-seed 5000 --map-count 20 --output-dir results\phase7_training_8x8_water8_12

0..4 | ForEach-Object {
    python phase7_generalization.py --grid-size 8 `
        --q-file "results\phase7_training_8x8_water8_12\phase7_n50_seed$($_)_q.json" `
        --output "results\phase7_generalization_8x8_water8_12_seed$($_).csv"
}
```

On the same held-out maps, starts, and 50 fire seeds per start, the five
retrained models averaged 0.589 saved (SD 0.026 across training seeds;
individual means 0.553-0.615). The rule baseline averaged 0.829, leaving a
24.1-point gap. This setup change raised the rule baseline from 0.603 to 0.829,
showing that the earlier 8x8 configuration was much harder for the rule too.
Because adding water also reduces forest density, this experiment does not
isolate water scarcity as the cause. The held-out 8x8 maps still have about 84%
forest, above the guide's roughly 70% target.

Three follow-up runs changed one training factor at a time, retaining n=50,
alpha 0.1, gamma 0.9, epsilon decay 0.9995, five training seeds, and the same
held-out maps, starts, and fire seeds:

```powershell
python train_phase7.py --episodes 30000 --grid-size 8 --gamma 0.9 --first-map-seed 5000 --map-count 20 --output-dir results\phase7_training_8x8_water8_12_30k

0..4 | ForEach-Object {
    python phase7_generalization.py --grid-size 8 `
        --q-file "results\phase7_training_8x8_water8_12_30k\phase7_n50_seed$($_)_q.json" `
        --output "results\phase7_generalization_8x8_water8_12_30k_seed$($_).csv"
}

python train_phase7.py --episodes 60000 --grid-size 8 --gamma 0.9 --first-map-seed 5000 --map-count 20 --output-dir results\phase7_training_8x8_water8_12_60k

0..4 | ForEach-Object {
    python phase7_generalization.py --grid-size 8 `
        --q-file "results\phase7_training_8x8_water8_12_60k\phase7_n50_seed$($_)_q.json" `
        --output "results\phase7_generalization_8x8_water8_12_60k_seed$($_).csv"
}

python train_phase7.py --episodes 10000 --grid-size 8 --gamma 0.9 --first-map-seed 5000 --map-count 100 --output-dir results\phase7_training_8x8_water8_12_100maps

0..4 | ForEach-Object {
    python phase7_generalization.py --grid-size 8 `
        --q-file "results\phase7_training_8x8_water8_12_100maps\phase7_n50_seed$($_)_q.json" `
        --output "results\phase7_generalization_8x8_water8_12_100maps_seed$($_).csv"
}
```

| Training setup | Learner saved | SD across five training seeds | Rule | Gap to rule |
| --- | ---: | ---: | ---: | ---: |
| 10,000 episodes, 20 maps | 58.9% | 2.6 points | 82.9% | 24.1 points |
| 30,000 episodes, 20 maps | 69.6% | 1.2 points | 82.9% | 13.4 points |
| 60,000 episodes, 20 maps | 68.7% | 1.5 points | 82.9% | 14.3 points |
| 10,000 episodes, 100 maps | 58.1% | 2.6 points | 82.9% | 24.8 points |

Each learner score is the mean across 100 held-out map/start groups, with 50
fire episodes per group; the reported SD is across the five model-seed means.
Tripling training to 30,000 episodes improved the mean by 10.7 points, but the
60,000-episode mean was 0.9 points lower than the 30,000-episode result. Thus,
the longer run did not improve held-out generalization, and these final
checkpoints do not establish whether training returns have converged.
Increasing the training map pool from 20 to 100 while holding training at
10,000 episodes also did not improve the result; each map was visited less
often on average. These runs do not establish that either factor alone
explains the remaining gap. The evidence supports reporting 8x8 generalization
as a limitation, not claiming it is solved. Density, distance-bucket changes,
and state compression were not tested.

Plot the Phase 7 transfer results with:

```powershell
python plot_phase7_generalization.py
```

This writes `results\plots\phase7_generalization.svg`. It separates grid sizes and
labels the separate 8x8 water settings with their own rule baselines. Dots show
each learned model's mean saved fraction across held-out map/start groups;
diamonds show the mean across training seeds. The plot includes both follow-up
training tests. Each group averages 50 fire episodes, and each dashed baseline
is the rule policy evaluated on the same inputs as its corresponding setting.

![Phase 7 generalization results](results/plots/phase7_generalization.svg)

## Phase 8: Plane agent

Phase 8 adds an isolated airborne agent in `plane_env.py`; the firefighter
environment in `env.py` and its saved results remain unchanged. The plane uses
the same map, fire spread, water-source supply, rewards, and terminal
conditions. It starts at `(0, 0)`, can fly one tile in any cardinal direction
over any terrain, has no protection from fire beneath it, and has a six-unit
tank. Its seven actions are `MOVE_N`, `MOVE_E`, `MOVE_S`, `MOVE_W`, `FILL`,
`DROP`, and `WAIT`. FILL is available only over a non-bridge water source with
remaining water and tank capacity.

DROP requires at least three units and at least one burning tile in the plane's
plus-shaped footprint (the tile beneath it and its four cardinal neighbours).
One unit extinguishes each target. If more than three footprint tiles are
burning, the implementation extinguishes at most three in the fixed order
centre, north, east, south, west; this makes the three-unit drop rule
deterministic. A mature fire still needs two units to extinguish.

### Movement-speed gate

The proposed half-tick movement made the plane rule policy save 98.0% of
validation forest, so it was treated as near-saturation and weakened before
training. The Phase 8 experiments therefore use one tick per plane move
(`movement_tick_cost=1.0`); the environment class still allows the proposed
0.5-tick setting for reproducing the initial gate. At one tick, validation
results were 80.3% saved for the plane rule and 18.1% for the plane random
policy. The slower setting was kept for tuning, training, and test evaluation.

### Plane state and deterministic ties

The tabular state has 12 entries:

1. Water in the tank, bucketed as 0, 1, 2, 3, 4, 5, or 6.
2. Direction and Manhattan-distance bucket to the nearest fire.
3. Direction, distance bucket, and remaining level of the nearest available
   water source.
4. Burning-tile count under the plus (0, 1, 2, or 3+) and mature-fire count
   (0, 1, or 2+).
5. Fire count (0, 1, 2–3, 4–6, or 7+).
6. Direction to the fire centroid and maximum Manhattan spread from it
   (0, 1, 2, or 3+).
7. Whether a half-tick is pending.

Distance buckets are 0, 1, 2, and 3+; absent targets have a separate value.
Directions include `HERE` when the plane is on the target. Nearest-target ties
are broken by distance and then row/column; direction ties use north, east,
south, west. Fire spread processes positions in sorted order. The final
five learned tables visited 38,514–40,046 states each (38,993 on average), so
the centroid-direction feature was retained.

### Tuning and held-out test

The plane used n-step SARSA. Tuning ran 5,000 episodes for each of three
training seeds, with gamma 0.95 and epsilon decay 0.9995 fixed. The four
settings below were selected on the same 500 validation fire seeds; the best
validation mean, n=5 and alpha=0.1, was used for five final 10,000-episode
training runs.

| n-step | Alpha | Validation saved | SD across 3 training seeds |
| ---: | ---: | ---: | ---: |
| 5 | 0.1 | 45.6% | 6.3 points |
| 5 | 0.3 | 41.1% | 2.0 points |
| 13 | 0.1 | 44.0% | 3.9 points |
| 13 | 0.3 | 38.4% | 4.6 points |

Final evaluation used 500 common held-out fire seeds on the fixed 6x6 map.
The firefighter n-step SARSA comparison uses the five existing n=50
firefighter tables. Means for learned agents are across their five saved
models; random results average five independent random-policy seeds.

| Policy | Forest saved | Score | Actions | Ticks | Water used | Visited Q states |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plane random | 20.0% | -3.96 | 72.53 | 72.53 | 1.47 | — |
| Plane rule | 83.7% | 78.79 | 22.21 | 22.21 | 5.59 | — |
| Plane n-step SARSA | 58.4% | 45.97 | 43.67 | 43.67 | 3.52 | 38,993 |
| Firefighter rule | 85.1% | 80.57 | 18.47 | 21.49 | 5.02 | — |
| Firefighter n-step SARSA | 84.4% | 79.70 | 17.96 | 22.01 | 2.95 | 4,865 |

The test-set paired 95% t-interval across five seed-indexed run differences
(four degrees of freedom) puts the plane learner 38.4 percentage points above
random (33.1 to 43.7 points), and 25.9 points below the firefighter learner
(-31.3 to -20.6 points for plane minus firefighter). Each pair uses the same
held-out fire seeds; the random baseline uses five independent policy RNG
seeds. The plane beats random, but does not match the firefighter. Actions and
ticks are both reported: they are equal in this experiment because plane
movement was slowed to one tick.

This is a comparison of whole agents, not an ablation of any one feature:
movement, capacity, drop footprint, movement rules, and tile protection all
differ. The table and paired intervals are in
`results/phase8_final/phase8_test_summary.csv` and
`results/phase8_final/phase8_paired_comparison.csv`; per-episode data is in
`results/phase8_final/phase8_test_episodes.csv`. Tuning, final training, and
baseline outputs are kept under the corresponding `results/phase8_*` paths.

### Grid-specific plane models

The plane trainer accepts `--grid-size` and `--map-seeds`; each saved Q-table
records its grid size and movement speed, and the GUI rejects a table trained
for the other grid. The first grid-specific follow-up uses the selected n=5, alpha=0.1 setting and
30,000 episodes per model at one tick per plane move. The 6x6 models use the
fixed 2024 layout; the 8x8 models rotate across 20 generated maps (seeds
3000–3019). This is a longer, multi-map follow-up, not a separate
hyperparameter retune. The 8x8 validation and test map sets are kept disjoint
from training.

Reproduce the training runs with:

```powershell
python train_plane.py --episodes 30000 --training-seeds 3 --n-step 5 --alpha 0.1 --gamma 0.95 --epsilon-decay 0.9995 --movement-tick-cost 1.0 --grid-size 6 --map-seed 2024 --workers 3 --output-dir results/phase8_plane_6x6_30k_m1
python train_plane.py --episodes 30000 --training-seeds 3 --n-step 5 --alpha 0.1 --gamma 0.95 --epsilon-decay 0.9995 --movement-tick-cost 1.0 --grid-size 8 --first-map-seed 3000 --map-count 20 --workers 3 --output-dir results/phase8_plane_8x8_30k_20maps_m1
```

### Half-tick plane models

The proposed plane moves at 0.5 tick, whether loaded or not. This setting was
initially held back because the plane rule policy saved 98% of validation
forest, but the learned comparison above used only the slower 1.0-tick setting.
To test the proposed speed directly, three n=5, alpha=0.1, gamma=0.95 models
were trained for 30,000 episodes per grid at 0.5 tick. The 6x6 models trained
on the fixed 2024 map; 8x8 models rotated through maps 3000–3019. Validation
and test sets remained separate from training, and the evaluator now rejects
Q-tables whose saved movement speed does not match the requested test speed.
The plane's episode-duration guard also counts elapsed ticks, not raw action
count, so half-tick moves do not hit the old firefighter action limit early.

```powershell
python train_plane.py --episodes 30000 --training-seeds 3 --n-step 5 --alpha 0.1 --gamma 0.95 --epsilon-decay 0.9995 --movement-tick-cost 0.5 --grid-size 6 --map-seed 2024 --workers 3 --output-dir results/phase8_plane_6x6_30k_m05
python train_plane.py --episodes 30000 --training-seeds 3 --n-step 5 --alpha 0.1 --gamma 0.95 --epsilon-decay 0.9995 --movement-tick-cost 0.5 --grid-size 8 --first-map-seed 3000 --map-count 20 --workers 3 --output-dir results/phase8_plane_8x8_30k_20maps_m05
```

The 6x6 validation used fire seeds 500–999 on map 2024; its test used fire
seeds 1000–1499. The 8x8 validation used maps 8000–8019 with fire seeds
500–524; the held-out test used maps 9000–9019 with fire seeds 1000–1024.
Recreate the comparisons with:

```powershell
python phase8_compare.py --movement-tick-cost 0.5 --grid-size 6 --training-seeds 3 --first-fire-seed 500 --fire-count 500 --plane-dir results/phase8_plane_6x6_30k_m05 --output-dir results/phase8_plane_6x6_30k_m05_validation
python phase8_compare.py --movement-tick-cost 0.5 --grid-size 6 --training-seeds 3 --first-fire-seed 1000 --fire-count 500 --plane-dir results/phase8_plane_6x6_30k_m05 --output-dir results/phase8_plane_6x6_30k_m05_test

$validationMaps = 8000..8019
python phase8_compare.py --movement-tick-cost 0.5 --grid-size 8 --training-seeds 3 --first-fire-seed 500 --fire-count 25 --map-seeds $validationMaps --plane-dir results/phase8_plane_8x8_30k_20maps_m05 --output-dir results/phase8_plane_8x8_30k_m05_validation

$testMaps = 9000..9019
python phase8_compare.py --movement-tick-cost 0.5 --grid-size 8 --training-seeds 3 --first-fire-seed 1000 --fire-count 25 --map-seeds $testMaps --plane-dir results/phase8_plane_8x8_30k_20maps_m05 --output-dir results/phase8_plane_8x8_30k_m05_test
```

Validation selected seed 0 for 6x6 (96.8% saved) and seed 2 for 8x8 (68.1%).
On the held-out test, the three 6x6 models averaged 95.8% saved, compared
with 84.6% for the learned firefighter and 98.1% for the plane rule. The
selected seed-0 model saved 96.6%. The mean paired plane-minus-firefighter
difference was +11.2 percentage points (95% interval +9.9 to +12.6 across
three training-seed pairs).

On 8x8, the three plane models averaged 63.6% saved, compared with 53.1% for
the learned firefighter and 95.3% for the plane rule; the selected seed-2
model saved 68.9%. The mean paired difference was +10.5 points, but the 95%
interval was -6.6 to +27.7 across only three training-seed pairs, so this
small run does not establish a reliable 8x8 advantage. The point estimate is
positive for all three matched seed pairs. The state table is substantially
larger on 8x8, and it may need more training or additional tuning.

On identical held-out inputs and matched training-seed indices, the half-tick
plane models improved over the corresponding 1.0-tick models by 23.9 points
on 6x6 (95% paired t interval +14.5 to +33.2) and 18.2 points on 8x8
(+11.1 to +25.4). Each interval is based on three training-seed pairs, so
these are strong indications for this run, not broad guarantees.

The 0.5-tick results show the intended speed materially changes performance;
they should not be conflated with the 1.0-tick results above. At 0.5 tick, the
renderer defaults to the validation-selected model for each grid and
automatically switches between speed-matched defaults. These are comparisons
of complete policies, not isolated proofs that speed alone caused the gain.
The per-episode data, summaries, and paired comparisons are stored in the
corresponding `results\phase8_plane_{6x6,8x8}_30k_m05_{validation,test}\`
directories.

The 6x6 candidates were validated on the fixed 2024 map with fire seeds
500–999. The 8x8 candidates were validated on map seeds 8000–8019 and fire
seeds 500–524. The 8x8 test used separate map seeds 9000–9019 and fire seeds
1000–1024. Reproduce the comparisons with:

```powershell
python phase8_compare.py --grid-size 6 --training-seeds 3 --first-fire-seed 500 --fire-count 500 --plane-dir results/phase8_plane_6x6_30k_m1 --output-dir results/phase8_plane_6x6_30k_validation
python phase8_compare.py --grid-size 8 --training-seeds 3 --first-fire-seed 500 --fire-count 25 --map-seeds 8000 8001 8002 8003 8004 8005 8006 8007 8008 8009 8010 8011 8012 8013 8014 8015 8016 8017 8018 8019 --plane-dir results/phase8_plane_8x8_30k_20maps_m1 --output-dir results/phase8_plane_8x8_30k_validation
python phase8_compare.py --grid-size 6 --training-seeds 3 --first-fire-seed 1000 --fire-count 500 --plane-dir results/phase8_plane_6x6_30k_m1 --output-dir results/phase8_plane_6x6_30k_test
python phase8_compare.py --grid-size 8 --training-seeds 3 --first-fire-seed 1000 --fire-count 25 --map-seeds 9000 9001 9002 9003 9004 9005 9006 9007 9008 9009 9010 9011 9012 9013 9014 9015 9016 9017 9018 9019 --plane-dir results/phase8_plane_8x8_30k_20maps_m1 --output-dir results/phase8_plane_8x8_30k_test
```

The validation winner was seed 1 for 6x6 (74.6% saved) and seed 2 for 8x8
(50.5%). Those candidates are the GUI defaults for their respective grid sizes.
On the held-out tests, the three 6x6 models averaged 72.0% saved, versus 84.6%
for the firefighter learner; the selected seed-1 model saved 76.0%. The three
8x8 models averaged 45.4%, versus 53.1% for the firefighter learner; selected
seed 2 saved 47.4%. In both grids, the plane learners beat random. The paired
95% Student t interval across the three seed-indexed comparisons puts the
plane-minus-firefighter difference at -12.6 points (-21.2 to -4.0) on 6x6,
and -7.7 points (-17.9 to +2.5) on 8x8. The 8x8 interval includes zero, so
these three runs do not establish a reliable test-set gap. Comparisons across
grid sizes are not like-for-like: 6x6 uses one fixed map and 500 fires, while
8x8 uses 20 test maps and 25 fires per map. The plane Q tables visited about
51,400 states on 6x6 and 83,500 on 8x8.

The per-episode data, summaries, and paired comparisons are stored in the
corresponding `results\phase8_plane_{6x6,8x8}_30k_{validation,test}\`
directories. The GUI selects seed 1 for 6x6 and seed 2 for 8x8 from their
grid-specific model folders. These are best-of-three validation choices, not
proof that the settings or models are optimal.

### Updated one-tick models

The original one-tick models used 30,000 episodes. A 60,000-episode follow-up
kept the same n=5, alpha=0.1, gamma=0.95, epsilon decay, map pools, and
validation/test sets, changing only the training budget:

```powershell
python train_plane.py --episodes 60000 --training-seeds 3 --n-step 5 --alpha 0.1 --gamma 0.95 --epsilon-decay 0.9995 --movement-tick-cost 1.0 --grid-size 6 --map-seed 2024 --workers 3 --output-dir results/phase8_plane_6x6_60k_m1
python train_plane.py --episodes 60000 --training-seeds 3 --n-step 5 --alpha 0.1 --gamma 0.95 --epsilon-decay 0.9995 --movement-tick-cost 1.0 --grid-size 8 --first-map-seed 3000 --map-count 20 --workers 3 --output-dir results/phase8_plane_8x8_60k_20maps_m1
```

The validation and test comparisons use the same maps and fire seeds as the
30,000-episode one-tick runs:

```powershell
python phase8_compare.py --movement-tick-cost 1.0 --grid-size 6 --training-seeds 3 --first-fire-seed 500 --fire-count 500 --plane-dir results/phase8_plane_6x6_60k_m1 --output-dir results/phase8_plane_6x6_60k_m1_validation
python phase8_compare.py --movement-tick-cost 1.0 --grid-size 6 --training-seeds 3 --first-fire-seed 1000 --fire-count 500 --plane-dir results/phase8_plane_6x6_60k_m1 --output-dir results/phase8_plane_6x6_60k_m1_test

$validationMaps = 8000..8019
python phase8_compare.py --movement-tick-cost 1.0 --grid-size 8 --training-seeds 3 --first-fire-seed 500 --fire-count 25 --map-seeds $validationMaps --plane-dir results/phase8_plane_8x8_60k_20maps_m1 --output-dir results/phase8_plane_8x8_60k_m1_validation

$testMaps = 9000..9019
python phase8_compare.py --movement-tick-cost 1.0 --grid-size 8 --training-seeds 3 --first-fire-seed 1000 --fire-count 25 --map-seeds $testMaps --plane-dir results/phase8_plane_8x8_60k_20maps_m1 --output-dir results/phase8_plane_8x8_60k_m1_test
```

The validation winner was seed 1 on 6x6 (79.1% saved) and seed 2 on 8x8
(55.9%). On held-out test inputs, the three 6x6 models averaged 77.7% saved;
the selected seed-1 model saved 79.1%. This remains below the firefighter
learner's 84.6% mean (plane-minus-firefighter -6.8 points, 95% paired interval
-12.3 to -1.3). The three 8x8 models averaged 53.8%, with selected seed 2 at
54.5%, versus 53.1% for the firefighter learner. Its paired difference was
only +0.7 points (95% interval -5.3 to +6.7), so the 8x8 comparison does not
show a clear winner.

Relative to the 30,000-episode one-tick models on the same held-out inputs,
the 60,000-episode models improved by 5.8 points on 6x6 (95% paired interval
-1.7 to +13.3) and 8.4 points on 8x8 (+3.9 to +13.0). Each interval is based
on three matched training-seed pairs. The renderer now uses seed 1 from
`phase8_plane_6x6_60k_m1` and seed 2 from
`phase8_plane_8x8_60k_20maps_m1` when one-tick movement is selected.

### Extended 8x8 plane models

The 8x8 SARSA agents were still improving with more training, so both speeds
were extended while keeping n=5, alpha=0.1, gamma=0.95, epsilon decay 0.9995,
three training seeds, and the same 20 training maps (3000–3019). The half-tick
models ran for 60,000 episodes; the one-tick models ran for 120,000. Model
selection used the existing validation maps (8000–8019) and fire seeds
500–524. The GUI now selects seed 0 from
`phase8_plane_8x8_60k_20maps_m05` at 0.5 tick/move and seed 2 from
`phase8_plane_8x8_120k_20maps_m1` at 1.0 tick/move.

On the original held-out set (maps 9000–9019, fire seeds 1000–1024), the
selected half-tick model saved 73.9% versus 68.9% for the previous 30,000-episode
model. The one-tick model saved 58.5% versus 54.5% for the previous
60,000-episode model.

To check generalization beyond those 20 maps, both old and updated models were
also tested on 50 fresh maps (9100–9149), with the same 25 fire seeds per map.
The rule policy was evaluated on the same episodes:

| Movement | Previous SARSA | Updated SARSA | Rule policy | Updated vs previous |
| --- | ---: | ---: | ---: | ---: |
| 0.5 tick/move | 69.2% | 77.7% | 97.1% | +8.6 pp (95% map-cluster CI +5.8 to +11.4) |
| 1.0 tick/move | 54.3% | 61.7% | 80.9% | +7.5 pp (95% map-cluster CI +5.3 to +9.7) |

These updates improve both learned agents on the new held-out maps, but each
still trails the rule policy by about 19 percentage points. The comparison
plots are [the 8x8 improvement figure](results/plots/phase8_plane_8x8_improvement.png),
[the 0.5-tick GUI comparison](results/plots/phase8_plane_rule_vs_gui_agent.png), and
[the 1.0-tick GUI comparison](results/plots/phase8_plane_rule_vs_gui_agent_m1.png).
The fresh-map episode data is under
`results/phase8_plane_8x8_m05_extended_test/` and
`results/phase8_plane_8x8_m1_extended_test/`.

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
