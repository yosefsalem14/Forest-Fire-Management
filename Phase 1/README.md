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

`play.py` opens a window with clickable valid actions. Forest tiles darken as
their health falls; water is blue, bridges are gray, burning tiles are marked,
and the firefighter is shown as a yellow point. The environment's `render()`
method remains available for text output. Active fire is marked with a red `!`;
extinguished tiles retain their remaining-health shade and can catch fire again
if a neighboring fire spreads to them. This intentionally differs from the
source guide's no-reignition rule; burnt tiles are black and cannot reignite.
At 100 damage, a burning tile gets its final spread attempt before it burns out.
Action buttons keep fixed positions between turns; unavailable actions are
disabled.
Use the seed selector to choose **Fixed** (default seed `2024`) or **Random**,
then click **Reset** to start a new episode. The seed fixes the terrain layout;
the **Random fire** checkbox independently chooses a random start or the fixed
debug position at `(5, 5)`. Carrying movement advances the fire by 1.5 ticks
per move.

For reproducible episodes, call `reset(seed=map_seed, fire_seed=episode_seed)`.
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
