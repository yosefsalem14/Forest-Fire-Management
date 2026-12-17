# Forest Fire Management with Reinforcement Learning

## Phase 1: Environment

Phase 1 implements the 6x6 fire environment, damage-based fire spread, firefighter
actions, action masking, an interactive tile-grid renderer and unit tests.
The default map has five refill sources. Other seeds generate three to six
scattered or line-connected sources; a bridge appears only in a connected
straight line containing at least three water tiles. Forest remains connected
for fire spread, and a bridge's two approach tiles stay clear of water.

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
