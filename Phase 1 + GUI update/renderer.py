"""Interactive Tk grid for the forest-fire environment.

Board: trees, flames (size and colour show the fire's stage), health bars,
water-source levels and the selected firefighter or plane.
Panel: live status, D-pad action buttons, undo, auto-play, move log and the
episode (seed) controls.  Everything also works from the keyboard.

Pure helpers (colours, key/click mapping, summaries) sit at module level so
they can be unit-tested without opening a window.
"""


import random
import os

import config
from agents import TabularAgent
from env import BRIDGE, BURNING, BURNT, EXTINGUISHED, WATER, ForestFireEnv
from plane_agent import PlaneTabularAgent
from plane_env import (
    PLANE_ACTIONS,
    PLANE_ACTION_TO_ID,
    PLANE_MOVE_DELTAS,
    PlaneFireEnv,
)
from plane_policies import plane_rule_agent, random_plane_agent
from policies import rule_agent
from state import small_state


# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
WATER_COLOR = "#2585D8"
EMPTY_WATER_COLOR = "#8FBBE8"
BRIDGE_COLOR = "#808080"
HEALTHY_FOREST_COLOR = "#228B22"
BOARD_BACKGROUND = "#E5E7EB"
EXTINGUISHED_COLOR = "#22D3EE"
AGENT_COLOR = "#FDE047"
AGENT_OUTLINE = "#1E3A8A"

TILE_SIZE = 84
GRID_PADDING = 10
UNDO_LIMIT = 300

HINT_MOVE = "#FACC15"
HINT_DROP = "#2563EB"
HINT_FILL = "#FFFFFF"
FIRE_BORDER = "#DC2626"

PLANE_FULL_VISION_POLICY = "Rule policy (full-map vision)"
PLANE_SARSA_POLICY = "Plane SARSA agent"

MOVE_KEYS = {
    "Up": "MOVE_N", "w": "MOVE_N",
    "Right": "MOVE_E", "d": "MOVE_E",
    "Down": "MOVE_S", "s": "MOVE_S",
    "Left": "MOVE_W", "a": "MOVE_W",
}
DROP_KEYS = {"i": "DROP_N", "l": "DROP_E", "k": "DROP_S", "j": "DROP_W"}
SHIFT_DROP_KEYS = {
    "Up": "DROP_N", "Right": "DROP_E", "Down": "DROP_S", "Left": "DROP_W",
}
KEY_HELP = (
    "Arrows / WASD move   Shift+arrows or IJKL drop   F fill   "
    "Space wait   U undo   R new episode   P auto-play"
)

STAGE_SCALE = {"young": 0.62, "hit": 0.72, "mature": 0.95, "embers": 0.0}
# Flame outline, x in [-1, 1] across, y in [0, 1] from base to tip.
FLAME_SHAPE = (
    (0.00, 1.00), (0.18, 0.78), (0.42, 0.62), (0.55, 0.38), (0.48, 0.15),
    (0.25, 0.02), (0.00, 0.00), (-0.25, 0.02), (-0.48, 0.15), (-0.55, 0.38),
    (-0.38, 0.52), (-0.30, 0.70), (-0.12, 0.80),
)


# --------------------------------------------------------------------------
# Pure helpers (no Tk needed)
# --------------------------------------------------------------------------
def _hex(rgb):
    return "#{:02X}{:02X}{:02X}".format(*(max(0, min(255, round(v))) for v in rgb))


def _repeated_loop_targets(recent_positions):
    targets = set()
    for period in (2, 3):
        if len(recent_positions) < 2 * period + 1:
            continue
        repeated_cycle = all(
            recent_positions[-1 - offset]
            == recent_positions[-1 - period - offset]
            for offset in range(period)
        )
        if repeated_cycle:
            targets.add(recent_positions[-period])
    return targets


def auto_action(env, agent, rng, recent_positions=(), policy="trained"):
    valid_actions = tuple(sorted(env.get_valid_actions()))
    if isinstance(env, PlaneFireEnv):
        if policy == "rule":
            return plane_rule_agent(env, env.get_state())
        if policy == "random" or agent is None:
            return random_plane_agent(env, rng)
        return agent.greedy(agent.state_for(env), valid_actions)

    if policy == "rule":
        return rule_agent(env, small_state(env))
    if policy == "random":
        return rng.choice(valid_actions)
    if agent is None:
        return rng.choice(valid_actions)

    state = small_state(env)
    if config.VIEW_MODE == "local_no_window":
        loop_targets = _repeated_loop_targets(recent_positions)
        safe_actions = []
        for action in valid_actions:
            action_name = config.ACTIONS[action]
            if action_name in config.MOVE_DELTAS:
                row_delta, col_delta = config.MOVE_DELTAS[action_name]
                destination = (
                    env.agent_pos[0] + row_delta,
                    env.agent_pos[1] + col_delta,
                )
                if destination in loop_targets:
                    continue
            safe_actions.append(action)

        if safe_actions and len(safe_actions) < len(valid_actions):
            values = agent.values(state)
            best_value = max(values[action] for action in valid_actions)
            best_actions = [
                action for action in valid_actions
                if values[action] == best_value
            ]
            safe_best_actions = [
                action for action in best_actions
                if action in safe_actions
            ]
            if safe_best_actions:
                return agent.rng.choice(safe_best_actions)

            safe_best_value = max(values[action] for action in safe_actions)
            safe_best_actions = [
                action for action in safe_actions
                if values[action] == safe_best_value
            ]
            return agent.rng.choice(safe_best_actions)

    return agent.greedy(state, valid_actions)


def _rgb(color):
    return tuple(int(color[index:index + 2], 16) for index in (1, 3, 5))


def scale_color(color, factor):
    """Multiply every channel of a #RRGGBB colour by factor."""
    return _hex(tuple(channel * factor for channel in _rgb(color)))


def forest_color(health):
    """Return a forest-green shade that darkens to black as health falls."""
    health_fraction = max(0.0, min(1.0, health / config.INITIAL_FOREST_HEALTH))
    red, green, blue = (34, 139, 34)
    return "#{:02X}{:02X}{:02X}".format(
        round(red * health_fraction),
        round(green * health_fraction),
        round(blue * health_fraction),
    )


def tile_color(env, pos):
    terrain = env.terrain_at(pos)
    if terrain == WATER:
        return WATER_COLOR
    if terrain == BRIDGE:
        return BRIDGE_COLOR
    if terrain == BURNT:
        return forest_color(0)
    if terrain in (BURNING, EXTINGUISHED):
        fire_info = env.fire_info(pos)
        return forest_color(0 if fire_info is None else fire_info[0])
    return HEALTHY_FOREST_COLOR


def flame_color(damage):
    """Yellow-orange for a fresh fire, deepening to red as damage grows."""
    t = max(0.0, min(1.0, damage / config.INITIAL_FOREST_HEALTH))
    young, old = (251, 191, 36), (220, 38, 38)
    return _hex(tuple(a + (b - a) * t for a, b in zip(young, old)))


def health_bar_color(fraction):
    if fraction > 0.6:
        return "#22C55E"
    if fraction > 0.3:
        return "#F59E0B"
    return "#EF4444"


def fire_stage(env, pos):
    """'young', 'mature', 'hit' or 'embers' for a burning tile, else None."""
    fire_info = env.fire_info(pos)
    if fire_info is None or pos not in env.fire_tiles:
        return None
    health, _, hit = fire_info
    if health <= 0:
        return "embers"
    if hit:
        return "hit"
    damage = config.INITIAL_FOREST_HEALTH - health
    return "mature" if damage >= 50 else "young"


def water_units_needed(stage):
    """Units of water still needed to put a burning tile out."""
    if stage == "mature":
        return config.MATURE_FIRE_WATER_UNITS
    if stage in ("young", "hit"):
        return config.YOUNG_FIRE_WATER_UNITS
    return 0


def action_names(env):
    return PLANE_ACTIONS if isinstance(env, PlaneFireEnv) else config.ACTIONS


def action_for_key(keysym, shift=False, plane=False):
    """Map a Tk keysym to an action name, or None."""
    key = keysym if len(keysym) > 1 else keysym.lower()
    if plane:
        if key in MOVE_KEYS:
            return MOVE_KEYS[key]
        if key == "space":
            return "DROP"
        if key == "f":
            return "FILL"
        if key == "x":
            return "WAIT"
        return None
    if shift and key in SHIFT_DROP_KEYS:
        return SHIFT_DROP_KEYS[key]
    if key in MOVE_KEYS:
        return MOVE_KEYS[key]
    if key in DROP_KEYS:
        return DROP_KEYS[key]
    if key == "f":
        return "FILL"
    if key in ("space", "x"):
        return "WAIT"
    return None


def tile_from_click(x, y, size=None):
    """Grid (row, col) under canvas pixel (x, y), or None if outside."""
    size = config.GRID_SIZE if size is None else size
    col = (x - GRID_PADDING) // TILE_SIZE
    row = (y - GRID_PADDING) // TILE_SIZE
    if 0 <= row < size and 0 <= col < size:
        return int(row), int(col)
    return None


def action_for_click(env, pos):
    """Action id for a valid click target, else None.

    Firefighters can drop on or move to a neighbour and fill from a nearby
    source. Planes move to adjacent tiles and act on their current tile.
    Only currently valid actions count.
    """
    if pos is None or env.done:
        return None
    valid = set(env.get_valid_actions())
    row, col = env.agent_pos
    delta = (pos[0] - row, pos[1] - col)
    if isinstance(env, PlaneFireEnv):
        if delta == (0, 0):
            for name in ("DROP", "FILL", "WAIT"):
                action_id = PLANE_ACTION_TO_ID[name]
                if action_id in valid:
                    return action_id
            return None
        for action_id, step in enumerate(PLANE_MOVE_DELTAS):
            if step == delta and action_id in valid:
                return action_id
        return None
    for deltas in (config.DROP_DELTAS, config.MOVE_DELTAS):
        for name, step in deltas.items():
            if step == delta and config.ACTION_TO_ID[name] in valid:
                return config.ACTION_TO_ID[name]
    if (
        abs(delta[0]) + abs(delta[1]) == 1
        and pos in env.water_sources
        and config.ACTION_TO_ID["FILL"] in valid
    ):
        return config.ACTION_TO_ID["FILL"]
    return None


def episode_summary(env, total_reward, ticks_elapsed=None, water_used=None):
    """Numbers shown on the finished-episode card."""
    saved = env.health_left() / max(1, env.starting_forest_health)
    return {
        "saved_fraction": saved,
        "saved_percent": round(100 * saved),
        "return": total_reward,
        "actions": env.actions_taken,
        "ticks": (
            getattr(env, "ticks_elapsed", 0.0)
            if ticks_elapsed is None
            else ticks_elapsed
        ),
        "water_used": (
            getattr(env, "water_used", 0)
            if water_used is None
            else water_used
        ),
    }


def plane_state_summary(state):
    directions = ("N", "E", "S", "W", "here", "none")
    distances = ("0", "1", "2", "3+")
    fire_counts = ("0", "1", "2-3", "4-6", "7+")
    plus_counts = ("0", "1", "2", "3+")
    mature_counts = ("0", "1", "2+")
    water_distance = "none" if state[4] == 4 else distances[state[4]]
    fire_distance = "none" if state[2] == 4 else distances[state[2]]
    return (
        "State: tank {}/6 | fire {}, d{} | source {}, d{}, level {} | "
        "plus {} burning/{} mature | fires {} | centre {}, spread {} | "
        "half-tick {}".format(
            state[0],
            directions[state[1]],
            fire_distance,
            directions[state[3]],
            water_distance,
            state[5],
            plus_counts[state[6]],
            mature_counts[state[7]],
            fire_counts[state[8]],
            directions[state[9]],
            distances[state[10]],
            state[11],
        )
    )


def pick_font_family(root):
    from tkinter import font as tkfont

    families = set(tkfont.families(root))
    for name in ("Segoe UI", "Helvetica Neue", "DejaVu Sans", "Arial"):
        if name in families:
            return name
    return tkfont.nametofont("TkDefaultFont").actual("family")


def action_label(action_id, actions=None):
    actions = config.ACTIONS if actions is None else actions
    return actions[action_id].replace("_", " ").title()


# --------------------------------------------------------------------------
# The window
# --------------------------------------------------------------------------
class GridRenderer:
    def __init__(self, env):
        import tkinter as tk
        from tkinter import font as tkfont
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.env = env
        self._plane_movement_tick_cost = (
            env.movement_tick_cost
            if isinstance(env, PlaneFireEnv)
            else 0.5
        )
        self.current_seed = env.map_seed
        self.current_fire_seed = None
        self.total_reward = 0.0
        self.total_ticks = 0.0
        self.total_water_used = 0
        self.last_action = None
        self.history = []
        self.log_lines = []
        self._auto_job = None
        self._auto_rng = random.Random()
        self._auto_position_history = []
        self._policy_agent = None
        self._updating_controls = False

        self.root = tk.Tk()
        self.root.title(
            "Forest Fire Management - {}".format(
                "Plane" if isinstance(self.env, PlaneFireEnv) else "Firefighter"
            )
        )
        self.root.resizable(False, False)

        family = pick_font_family(self.root)
        self.font = tkfont.Font(family=family, size=10)
        self.bold = tkfont.Font(family=family, size=10, weight="bold")
        self.tag_font = tkfont.Font(family=family, size=8, weight="bold")
        self.big = tkfont.Font(family=family, size=15, weight="bold")
        self.mono = tkfont.nametofont("TkFixedFont")

        self._build_layout()
        self._bind_keys()
        self.reset_episode()

    # ---- layout ---------------------------------------------------------
    def _build_layout(self):
        tk, ttk = self.tk, self.ttk
        main = ttk.Frame(self.root, padding=12)
        main.grid(row=0, column=0)

        board = ttk.Frame(main)
        board.grid(row=0, column=0, sticky="n")
        side = self.env.size * TILE_SIZE + GRID_PADDING * 2
        self.canvas = tk.Canvas(
            board, width=side, height=side, highlightthickness=0,
            background=BOARD_BACKGROUND,
        )
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.key_help = ttk.Label(
            board, text=self._key_help_text(), wraplength=side, justify="center",
            foreground="#4B5563",
        )
        self.key_help.pack(pady=(6, 0))

        panel = ttk.Frame(main)
        panel.grid(row=0, column=1, padx=(14, 0), sticky="n")

        # status
        status = ttk.LabelFrame(panel, text="Status", padding=8)
        status.pack(fill="x")
        self.bucket_label = ttk.Label(
            status,
            text="Tank" if isinstance(self.env, PlaneFireEnv) else "Bucket",
        )
        self.bucket_label.grid(row=0, column=0, sticky="w")
        self.bucket_canvas = tk.Canvas(
            status, width=270, height=24, highlightthickness=0
        )
        self.bucket_canvas.grid(row=0, column=1, sticky="w", padx=6)
        ttk.Label(status, text="Forest left").grid(row=1, column=0, sticky="w")
        self.health_bar = ttk.Progressbar(
            status, length=150, maximum=100, mode="determinate"
        )
        self.health_bar.grid(row=1, column=1, sticky="w", padx=6, pady=2)
        self.health_text = tk.StringVar()
        ttk.Label(status, textvariable=self.health_text).grid(
            row=1, column=2, sticky="w"
        )
        self.info_text = tk.StringVar()
        ttk.Label(status, textvariable=self.info_text, justify="left").grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(4, 0)
        )
        self.state_text = tk.StringVar()
        ttk.Label(
            status,
            textvariable=self.state_text,
            justify="left",
            wraplength=430,
            foreground="#4B5563",
        ).grid(row=3, column=0, columnspan=3, sticky="w", pady=(3, 0))
        self.result_text = tk.StringVar()
        ttk.Label(
            status, textvariable=self.result_text, foreground="#15803D",
            font=self.bold,
        ).grid(row=4, column=0, columnspan=3, sticky="w")

        # actions
        actions = ttk.LabelFrame(panel, text="Actions", padding=8)
        actions.pack(fill="x", pady=(8, 0))
        self.action_buttons = {}
        move_pad = ttk.Frame(actions)
        move_pad.grid(row=0, column=0, padx=(0, 14))
        drop_pad = ttk.Frame(actions)
        drop_pad.grid(row=0, column=1)
        ttk.Label(move_pad, text="Move", foreground="#4B5563").grid(
            row=0, column=0, columnspan=3
        )
        self.drop_label = ttk.Label(
            drop_pad,
            text=(
                "Drop plus"
                if isinstance(self.env, PlaneFireEnv)
                else "Drop water"
            ),
            foreground="#4B5563",
        )
        self.drop_label.grid(row=0, column=0, columnspan=3)
        pad_layout = (
            ("N", "\u25B2", 1, 1), ("W", "\u25C0", 2, 0),
            ("E", "\u25B6", 2, 2), ("S", "\u25BC", 3, 1),
        )
        for letter, glyph, row, col in pad_layout:
            for frame, action_name in (
                (move_pad, "MOVE_" + letter),
                (drop_pad, "DROP_" + letter),
            ):
                button = ttk.Button(
                    frame, text=glyph, width=4, takefocus=False,
                    command=lambda name=action_name: self.take_action_by_name(name),
                )
                button.grid(row=row, column=col, padx=1, pady=1)
                self.action_buttons[action_name] = button
        self.action_buttons["DROP"] = ttk.Button(
            drop_pad,
            text="DROP +",
            width=7,
            takefocus=False,
            command=lambda: self.take_action_by_name("DROP"),
        )
        self.action_buttons["DROP"].grid(row=2, column=1, padx=1, pady=1)
        wide = ttk.Frame(actions)
        wide.grid(row=1, column=0, columnspan=2, pady=(8, 0), sticky="ew")
        for column, name in enumerate(("FILL", "WAIT")):
            button = ttk.Button(
                wide, text=name.title(), takefocus=False,
                command=lambda action_name=name: self.take_action_by_name(action_name),
            )
            button.grid(row=0, column=column, padx=2, sticky="ew")
            wide.columnconfigure(column, weight=1)
            self.action_buttons[name] = button

        # tools
        tools = ttk.Frame(panel)
        tools.pack(fill="x", pady=(8, 0))
        self.undo_button = ttk.Button(
            tools, text="Undo", takefocus=False, command=self.undo
        )
        self.undo_button.grid(row=0, column=0, padx=2, sticky="ew")
        ttk.Button(
            tools, text="Restart same", takefocus=False,
            command=lambda: self.reset_episode(replay=True),
        ).grid(row=0, column=1, padx=2, sticky="ew")
        ttk.Button(
            tools, text="New episode", takefocus=False,
            command=self.reset_episode,
        ).grid(row=0, column=2, padx=2, sticky="ew")
        for column in range(3):
            tools.columnconfigure(column, weight=1)
        self.auto = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            tools, text="Auto-play", variable=self.auto,
            takefocus=False, command=self.toggle_auto,
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.speed = tk.DoubleVar(value=4)
        speed_box = ttk.Frame(tools)
        speed_box.grid(row=1, column=2, sticky="e", pady=(6, 0))
        ttk.Label(speed_box, text="slow", foreground="#6B7280").pack(side="left")
        ttk.Scale(
            speed_box, from_=1, to=10, variable=self.speed, length=70,
        ).pack(side="left", padx=3)
        ttk.Label(speed_box, text="fast", foreground="#6B7280").pack(side="left")

        policy_box = ttk.Frame(tools)
        policy_box.grid(
            row=2,
            column=0,
            columnspan=3,
            sticky="ew",
            pady=(8, 0),
        )
        ttk.Label(policy_box, text="Policy").grid(row=0, column=0, sticky="w")
        is_plane = isinstance(self.env, PlaneFireEnv)
        self.policy = tk.StringVar(
            value=PLANE_FULL_VISION_POLICY if is_plane else "Random"
        )
        policy_values = (
            ("Random", PLANE_FULL_VISION_POLICY, PLANE_SARSA_POLICY)
            if is_plane
            else (
                "Random",
                "Rule policy",
                "Full trained agent",
                "Local trained agent",
            )
        )
        self.policy_combo = ttk.Combobox(
            policy_box,
            textvariable=self.policy,
            values=policy_values,
            state="readonly",
            width=21,
        )
        self.policy_combo.grid(row=0, column=1, padx=4, sticky="w")
        self.policy_box = policy_box
        self.policy_mode = tk.StringVar(
            value="plane" if isinstance(self.env, PlaneFireEnv) else "full"
        )
        self.policy_status = tk.StringVar(
            value=(
                "Plane rule policy (full-map vision)"
                if is_plane
                else "Random policy"
            )
        )
        ttk.Label(
            policy_box,
            textvariable=self.policy_status,
            foreground="#4B5563",
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 0))

        q_box = ttk.Frame(tools)
        q_box.grid(
            row=3,
            column=0,
            columnspan=3,
            sticky="ew",
            pady=(4, 0),
        )
        self.q_file = tk.StringVar(
            value=self._default_q_file()
        )
        ttk.Entry(q_box, textvariable=self.q_file, width=30).grid(
            row=0,
            column=0,
            padx=(0, 3),
            sticky="ew",
        )
        ttk.Button(
            q_box,
            text="Browse",
            takefocus=False,
            command=self.browse_q_file,
        ).grid(row=0, column=1, padx=2)
        ttk.Button(
            q_box,
            text="Load",
            takefocus=False,
            command=self.load_q_file,
        ).grid(row=0, column=2, padx=2)
        q_box.columnconfigure(0, weight=1)

        self.policy.trace_add("write", self.on_policy_changed)

        # log
        log_frame = ttk.LabelFrame(panel, text="Moves", padding=4)
        log_frame.pack(fill="x", pady=(8, 0))
        self.log = tk.Text(
            log_frame, height=7, width=42, state="disabled", wrap="none",
            font=self.mono, relief="flat", background="#F9FAFB",
        )
        scroll = ttk.Scrollbar(log_frame, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="x", expand=True)
        scroll.pack(side="right", fill="y")
        self.log.tag_configure("pos", foreground="#15803D")
        self.log.tag_configure("neg", foreground="#B91C1C")
        self.log.tag_configure("info", foreground="#1D4ED8")
        self.log.tag_configure("done", foreground="#15803D", font=self.bold)

        # episode setup
        setup = ttk.LabelFrame(panel, text="Episode", padding=8)
        setup.pack(fill="x", pady=(8, 0))
        ttk.Label(setup, text="Map seed").grid(row=0, column=0, sticky="w")
        self.trained_map_seeds = {
            "Trained {}".format(seed): seed
            for seed in config.TRAINED_MAP_SEEDS
        }
        self.seed_mode = tk.StringVar(
            value=next(iter(self.trained_map_seeds))
        )
        self.seed_mode_box = ttk.Combobox(
            setup,
            textvariable=self.seed_mode,
            values=tuple(self.trained_map_seeds) + ("Fixed", "Random"),
            state="readonly",
            width=12,
        )
        self.seed_mode_box.grid(row=0, column=1, padx=4)
        self.seed_mode_box.bind(
            "<<ComboboxSelected>>", self.update_seed_controls
        )
        self.seed_value = tk.StringVar(value=str(self.env.map_seed))
        self.seed_entry = ttk.Entry(setup, textvariable=self.seed_value, width=10)
        self.seed_entry.grid(row=0, column=2)
        self.update_seed_controls()
        ttk.Label(setup, text="Fire seed").grid(row=1, column=0, sticky="w")
        self.fire_seed_value = tk.StringVar()
        ttk.Entry(setup, textvariable=self.fire_seed_value, width=10).grid(
            row=1, column=2, pady=3
        )
        ttk.Label(setup, text="blank = random", foreground="#6B7280").grid(
            row=1, column=1, padx=4
        )
        self.random_fire = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            setup, text="Random fire start", variable=self.random_fire,
            takefocus=False,
        ).grid(row=2, column=0, columnspan=2, sticky="w")
        self.show_hints = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            setup, text="Hints", variable=self.show_hints, takefocus=False,
            command=self.refresh,
        ).grid(row=2, column=2, sticky="w")
        ttk.Label(setup, text="Mode").grid(row=3, column=0, sticky="w")
        self.vehicle_mode = tk.StringVar(
            value="Plane" if isinstance(self.env, PlaneFireEnv) else "Firefighter"
        )
        self.vehicle_mode_box = ttk.Combobox(
            setup,
            textvariable=self.vehicle_mode,
            values=("Firefighter", "Plane"),
            state="readonly",
            width=12,
        )
        self.vehicle_mode_box.grid(row=3, column=1, padx=4, sticky="w")
        self.vehicle_mode_box.bind(
            "<<ComboboxSelected>>", self.on_vehicle_changed
        )
        ttk.Label(setup, text="Move ticks").grid(row=4, column=0, sticky="w")
        self.movement_tick_cost = tk.StringVar(
            value=str(
                self.env.movement_tick_cost
                if isinstance(self.env, PlaneFireEnv)
                else 1.0
            )
        )
        self.movement_tick_box = ttk.Combobox(
            setup,
            textvariable=self.movement_tick_cost,
            values=("0.5", "1.0"),
            state="readonly",
            width=12,
        )
        self.movement_tick_box.grid(row=4, column=1, padx=4, sticky="w")
        self.movement_tick_box.bind(
            "<<ComboboxSelected>>", self.on_movement_tick_changed
        )
        if not isinstance(self.env, PlaneFireEnv):
            self.movement_tick_box.configure(state="disabled")

        ttk.Label(setup, text="Grid size").grid(row=5, column=0, sticky="w")
        self.grid_size = tk.StringVar(value=str(self.env.size))
        self.grid_size_box = ttk.Combobox(
            setup,
            textvariable=self.grid_size,
            values=("6", "8"),
            state="readonly",
            width=12,
        )
        self.grid_size_box.grid(row=5, column=1, padx=4, sticky="w")
        self.grid_size_box.bind(
            "<<ComboboxSelected>>", self.on_grid_size_changed
        )

        # legend (under the board)
        legend = ttk.LabelFrame(board, text="Legend", padding=6)
        legend.pack(fill="x", pady=(8, 0), before=self.key_help)
        items = (
            ("Forest", HEALTHY_FOREST_COLOR), ("Young fire", flame_color(20)),
            ("Mature fire", flame_color(85)), ("Extinguished", EXTINGUISHED_COLOR),
            ("Burnt", "#000000"), ("Water source", WATER_COLOR),
            ("Bridge", BRIDGE_COLOR), ("Agent", AGENT_COLOR),
        )
        for index, (label, color) in enumerate(items):
            cell = ttk.Frame(legend)
            cell.grid(row=index // 4, column=index % 4, sticky="w", padx=4)
            tk.Frame(cell, width=14, height=14, background=color).pack(
                side="left", padx=(0, 4)
            )
            ttk.Label(cell, text=label).pack(side="left")
        ttk.Label(
            legend,
            text=(
                "Nu = water units still needed; bar = tile health.  Hints: "
                "yellow dashed = can move, blue = drop target, white = can fill."
            ),
            foreground="#6B7280", wraplength=500, justify="left",
        ).grid(row=2, column=0, columnspan=4, sticky="w", pady=(4, 0))

    def _default_q_file(self):
        if isinstance(self.env, PlaneFireEnv):
            is_half_tick = self.env.movement_tick_cost == 0.5
            speed_suffix = "m05" if is_half_tick else "m1"
            training_budget = "30k" if is_half_tick else "60k"
            if self.env.size == 8:
                if is_half_tick:
                    directory = "phase8_plane_8x8_60k_20maps_m05"
                    training_seed = 0
                else:
                    directory = "phase8_plane_8x8_120k_20maps_m1"
                    training_seed = 2
            else:
                directory = "phase8_plane_6x6_{}_{}".format(
                    training_budget,
                    speed_suffix,
                )
                training_seed = 0 if is_half_tick else 1
            return os.path.join(
                os.path.dirname(__file__),
                "results",
                directory,
                "plane_n5_a0.1_m{}_seed{}_q.json".format(
                    format(self.env.movement_tick_cost, "g"),
                    training_seed,
                ),
            )
        if self.env.size == 8:
            return os.path.join(
                os.path.dirname(__file__),
                "results",
                "phase7_training_8x8_water8_12_30k",
                "phase7_n50_seed0_q.json",
            )
        return os.path.join(
            os.path.dirname(__file__),
            "results",
            "n_step_sarsa_n50_full_10k_seed0_q.json",
        )

    def _key_help_text(self):
        if isinstance(self.env, PlaneFireEnv):
            return (
                "Arrows / WASD move   Space drop on plus   F fill   X wait   "
                "U undo   R new episode   P auto-play"
            )
        return KEY_HELP

    def _bind_keys(self):
        self.root.bind("<Key>", self.on_key)

    # ---- episode control --------------------------------------------------
    def update_seed_controls(self, event=None):
        mode = self.seed_mode.get()
        trained_seed = self.trained_map_seeds.get(mode)
        if trained_seed is not None:
            self.seed_value.set(str(trained_seed))
        state = (
            "disabled"
            if mode == "Random" or trained_seed is not None
            else "normal"
        )
        self.seed_entry.configure(state=state)

    def on_grid_size_changed(self, event=None):
        selected_size = int(self.grid_size.get())
        if selected_size == self.env.size:
            return

        selected_policy = self.policy.get()
        self._cancel_auto()
        fixed_layout = (
            selected_size == 6
            and self.env.fixed_layout
        )
        if isinstance(self.env, PlaneFireEnv):
            self.env = PlaneFireEnv(
                seed=self.current_seed,
                fixed_layout=fixed_layout,
                fixed_fire=not self.random_fire.get(),
                size=selected_size,
                movement_tick_cost=float(self.movement_tick_cost.get()),
            )
        else:
            self.env = ForestFireEnv(
                seed=self.current_seed,
                fixed_layout=fixed_layout,
                fixed_fire=not self.random_fire.get(),
                size=selected_size,
            )

        side = self.env.size * TILE_SIZE + GRID_PADDING * 2
        self.canvas.configure(width=side, height=side)
        self.key_help.configure(text=self._key_help_text(), wraplength=side)
        self.grid_size.set(str(selected_size))
        self.q_file.set(self._default_q_file())
        self._policy_agent = None

        if isinstance(self.env, PlaneFireEnv):
            self.policy_mode.set("plane")
            if selected_policy == PLANE_SARSA_POLICY:
                self.load_q_file()
            else:
                self.policy_status.set(
                    "Random plane policy"
                    if selected_policy == "Random"
                    else "Plane rule policy (full-map vision)"
                )
        else:
            if selected_size == 8 and selected_policy == "Local trained agent":
                selected_policy = "Full trained agent"
                self._updating_controls = True
                self.policy.set(selected_policy)
                self._updating_controls = False

            if selected_policy == "Full trained agent":
                config.VIEW_MODE = "full"
                self.policy_mode.set("full")
                self.load_q_file()
            elif selected_policy == "Local trained agent":
                config.VIEW_MODE = "local_no_window"
                self.policy_mode.set("local_no_window")
                self.q_file.set(
                    os.path.join(
                        os.path.dirname(__file__),
                        "results",
                        "n_step_sarsa_n50_local_no_window_5x5_10k_seed0_q.json",
                    )
                )
                self.load_q_file()
            else:
                config.VIEW_MODE = "full"
                self.policy_mode.set("full")
                self.policy_status.set(
                    "Rule policy"
                    if selected_policy == "Rule policy"
                    else "Random policy"
                )
        self.reset_episode(replay=True)

    def on_vehicle_changed(self, event=None):
        selected_mode = self.vehicle_mode.get()
        if (selected_mode == "Plane") == isinstance(self.env, PlaneFireEnv):
            return

        self._cancel_auto()
        size = self.env.size
        fixed_layout = self.env.fixed_layout
        if selected_mode == "Plane":
            tick_cost = self._plane_movement_tick_cost
            self.movement_tick_cost.set(str(tick_cost))
            self.env = PlaneFireEnv(
                seed=self.current_seed,
                fixed_layout=fixed_layout,
                fixed_fire=not self.random_fire.get(),
                size=size,
                movement_tick_cost=tick_cost,
            )
            policy_values = (
                "Random",
                PLANE_FULL_VISION_POLICY,
                PLANE_SARSA_POLICY,
            )
        else:
            self._plane_movement_tick_cost = self.env.movement_tick_cost
            self.movement_tick_cost.set("1.0")
            self.env = ForestFireEnv(
                seed=self.current_seed,
                fixed_layout=fixed_layout,
                fixed_fire=not self.random_fire.get(),
                size=size,
            )
            policy_values = (
                "Random",
                "Rule policy",
                "Full trained agent",
                "Local trained agent",
            )

        side = self.env.size * TILE_SIZE + GRID_PADDING * 2
        self.canvas.configure(width=side, height=side)
        self.key_help.configure(text=self._key_help_text(), wraplength=side)
        self.bucket_label.configure(
            text="Tank" if isinstance(self.env, PlaneFireEnv) else "Bucket"
        )
        self.root.title(
            "Forest Fire Management - {}".format(selected_mode)
        )
        self.drop_label.configure(
            text="Drop plus" if isinstance(self.env, PlaneFireEnv) else "Drop water"
        )
        self.vehicle_mode.set(selected_mode)
        self.movement_tick_box.configure(
            state="readonly" if isinstance(self.env, PlaneFireEnv) else "disabled"
        )
        self.policy_combo.configure(values=policy_values)
        self.q_file.set(self._default_q_file())
        self._updating_controls = True
        self.policy.set(
            PLANE_FULL_VISION_POLICY
            if isinstance(self.env, PlaneFireEnv)
            else "Random"
        )
        self._updating_controls = False
        self._policy_agent = None
        self.policy_status.set(
            "Plane rule policy (full-map vision)"
            if isinstance(self.env, PlaneFireEnv)
            else "Random policy"
        )
        if isinstance(self.env, PlaneFireEnv):
            self.policy_mode.set("plane")
        else:
            config.VIEW_MODE = "full"
            self.policy_mode.set("full")
        self.reset_episode(replay=True)

    def on_movement_tick_changed(self, event=None):
        if not isinstance(self.env, PlaneFireEnv):
            return
        tick_cost = float(self.movement_tick_cost.get())
        if tick_cost == self.env.movement_tick_cost:
            return
        self._plane_movement_tick_cost = tick_cost
        was_default_q_file = os.path.normcase(os.path.abspath(
            self.q_file.get()
        )) == os.path.normcase(os.path.abspath(self._default_q_file()))
        self._cancel_auto()
        self.env = PlaneFireEnv(
            seed=self.current_seed,
            fixed_layout=self.env.fixed_layout,
            fixed_fire=not self.random_fire.get(),
            size=self.env.size,
            movement_tick_cost=tick_cost,
        )
        if was_default_q_file:
            self.q_file.set(self._default_q_file())
        if self.policy.get() == PLANE_SARSA_POLICY:
            if was_default_q_file:
                self.load_q_file()
            elif self._policy_agent is not None:
                status = "{} loaded".format(os.path.basename(self.q_file.get()))
                if (
                    self._policy_agent.movement_tick_cost is not None
                    and tick_cost
                    != self._policy_agent.movement_tick_cost
                ):
                    status += " (trained at {} tick/move)".format(
                        self._policy_agent.movement_tick_cost
                    )
                self.policy_status.set(status)
        self.reset_episode(replay=True)

    def _read_seed(self, text, label):
        try:
            return int(text.strip())
        except ValueError:
            from tkinter import messagebox

            messagebox.showerror(
                "Invalid seed", "Enter an integer for the {}.".format(label)
            )
            return None

    def reset_episode(self, replay=False):
        if replay and self.current_fire_seed is not None:
            seed, fire_seed = self.current_seed, self.current_fire_seed
        else:
            map_mode = self.seed_mode.get()
            trained_seed = self.trained_map_seeds.get(map_mode)
            if map_mode == "Random":
                seed = random.SystemRandom().randrange(0, 2 ** 32)
            elif trained_seed is not None:
                seed = trained_seed
            else:
                seed = self._read_seed(self.seed_value.get(), "map seed")
                if seed is None:
                    return
            if self.fire_seed_value.get().strip():
                fire_seed = self._read_seed(self.fire_seed_value.get(), "fire seed")
                if fire_seed is None:
                    return
            else:
                fire_seed = random.SystemRandom().randrange(0, 2 ** 32)

        self._cancel_auto()
        self.env.fixed_fire = not self.random_fire.get()
        self.env.reset(seed=seed, fire_seed=fire_seed)
        self._auto_position_history = [self.env.agent_pos]
        self.current_seed = seed
        self.current_fire_seed = fire_seed
        self.total_reward = 0.0
        self.total_ticks = 0.0
        self.total_water_used = 0
        self.last_action = None
        self.history = []
        self.log_lines = [
            ("New episode: map seed {}, fire seed {}".format(seed, fire_seed), "info")
        ]
        self.refresh()

    # ---- acting -------------------------------------------------------------
    def _action_id_for_name(self, name):
        try:
            return action_names(self.env).index(name)
        except ValueError:
            return None

    def take_action_by_name(self, name):
        action_id = self._action_id_for_name(name)
        if action_id is not None:
            self.take_action(action_id)

    def take_action(self, action_id):
        env = self.env
        if env.done or action_id not in set(env.get_valid_actions()):
            return
        name = action_names(env)[action_id]
        snapshot = (
            env.snapshot(), self.total_reward, self.last_action,
            len(self.log_lines), self.total_ticks, self.total_water_used,
        )
        bucket_before = env.bucket_units
        plane_drop_targets = (
            env._burning_plus_targets()
            if isinstance(env, PlaneFireEnv) and name == "DROP"
            else ()
        )
        _, reward, done, info = env.step(action_id)
        self.history.append(snapshot)
        if len(self.history) > UNDO_LIMIT:
            self.history.pop(0)
        self.total_reward += reward
        if isinstance(env, PlaneFireEnv):
            self.total_ticks = info["ticks_elapsed"]
            self.total_water_used = info["water_used"]
        else:
            self.total_ticks += (
                1.5
                if name in config.MOVE_DELTAS and bucket_before > 0
                else 1.0
            )
            if name.startswith("DROP_"):
                self.total_water_used += 1
        label = action_label(action_id, action_names(env))
        self.last_action = "{} ({:+.2f})".format(label, reward)

        detail = ""
        if name == "FILL":
            detail = "water {} -> {}".format(bucket_before, env.bucket_units)
        elif name == "DROP":
            affected_tiles = min(
                len(plane_drop_targets),
                env.drop_action_units,
            )
            detail = "dropped on {} tile(s)".format(affected_tiles)
        elif name.startswith("DROP_"):
            dr, dc = config.DROP_DELTAS[name]
            target = (snapshot[0]["agent"][0] + dr, snapshot[0]["agent"][1] + dc)
            detail = "put out" if target not in env.fire_tiles else "hit, still burning"
        elif name.startswith("MOVE_") and isinstance(env, PlaneFireEnv):
            detail = "{} tick(s)".format(self.env.movement_tick_cost)
        elif name in config.MOVE_DELTAS and bucket_before > 0:
            detail = "loaded: slower"
        tag = "pos" if reward > 0.001 else "neg" if reward < -1.0 else ""
        self.log_lines.append((
            "{:>3} {:<8} {:+7.2f}  {}".format(
                env.actions_taken, label, reward, detail
            ),
            tag,
        ))
        if done:
            summary = episode_summary(
                env,
                self.total_reward,
                self.total_ticks,
                self.total_water_used,
            )
            self.log_lines.append((
                "Done: {}% saved, {} actions, {:.1f} ticks, {} water".format(
                    summary["saved_percent"],
                    summary["actions"],
                    summary["ticks"],
                    summary["water_used"],
                ),
                "done",
            ))
            self._cancel_auto()
        self.refresh()

    def undo(self):
        if not self.history:
            return
        self._cancel_auto()
        snapshot, total, last, log_len, ticks, water_used = self.history.pop()
        self.env.restore(snapshot)
        self._auto_position_history = [self.env.agent_pos]
        self.total_reward = total
        self.total_ticks = ticks
        self.total_water_used = water_used
        self.last_action = last
        del self.log_lines[log_len:]
        self.refresh()

    def on_key(self, event):
        focus = self.root.focus_get()
        if isinstance(focus, (self.tk.Entry, self.ttk.Entry)):
            return
        key = event.keysym
        ctrl = bool(event.state & 0x4)
        shift = bool(event.state & 0x1)
        lowered = key.lower()
        if lowered == "u" or (ctrl and lowered == "z"):
            self.undo()
        elif lowered == "r" and not ctrl:
            self.reset_episode()
        elif lowered == "p":
            self.auto.set(not self.auto.get())
            self.toggle_auto()
        else:
            name = action_for_key(
                key,
                shift,
                plane=isinstance(self.env, PlaneFireEnv),
            )
            if name is not None:
                self.take_action_by_name(name)

    def on_canvas_click(self, event):
        self.canvas.focus_set()
        action_id = action_for_click(self.env, tile_from_click(event.x, event.y, self.env.size))
        if action_id is not None:
            self.take_action(action_id)

    # ---- auto-play ------------------------------------------------------------
    def toggle_auto(self):
        self._cancel_auto(keep_flag=True)
        if self.auto.get() and not self.env.done:
            self._auto_position_history = [self.env.agent_pos]
            self._auto_tick()
        else:
            self.auto.set(False)

    def on_policy_changed(self, *_):
        if self._updating_controls:
            return
        selected = self.policy.get()
        self._cancel_auto()
        if isinstance(self.env, PlaneFireEnv):
            self.policy_mode.set("plane")
            if selected == "Random":
                self._policy_agent = None
                self.policy_status.set("Random plane policy")
            elif selected == PLANE_FULL_VISION_POLICY:
                self._policy_agent = None
                self.policy_status.set(
                    "Plane rule policy (full-map vision)"
                )
            else:
                self.load_q_file()
        elif selected == "Random":
            config.VIEW_MODE = "full"
            self._policy_agent = None
            self.policy_mode.set("full")
            self.policy_status.set("Random policy")
        elif selected == "Rule policy":
            config.VIEW_MODE = "full"
            self._policy_agent = None
            self.policy_mode.set("full")
            self.policy_status.set("Rule policy")
        elif selected == "Full trained agent":
            config.VIEW_MODE = "full"
            self.policy_mode.set("full")
            self.q_file.set(self._default_q_file())
            self.load_q_file()
        else:
            if self.env.size == 8:
                config.VIEW_MODE = "full"
                self.policy_mode.set("full")
                self.q_file.set(self._default_q_file())
                self.load_q_file()
                self.reset_episode()
                return
            config.VIEW_MODE = "local_no_window"
            self.policy_mode.set("local_no_window")
            self.q_file.set(
                os.path.join(
                    os.path.dirname(__file__),
                    "results",
                    "n_step_sarsa_n50_local_no_window_5x5_10k_seed0_q.json",
                )
            )
            self.load_q_file()
        self.reset_episode()

    def browse_q_file(self):
        from tkinter import filedialog

        path = filedialog.askopenfilename(
            parent=self.root,
            title="Choose a Q-table",
            filetypes=(("Q-table JSON", "*.json"), ("All files", "*.*")),
        )
        if path:
            self.q_file.set(path)

    def load_q_file(self):
        from tkinter import messagebox

        path = self.q_file.get()
        mode = self.policy_mode.get()
        self._policy_agent = None
        try:
            if isinstance(self.env, PlaneFireEnv):
                agent = PlaneTabularAgent(
                    algorithm="n_step_sarsa",
                    epsilon=0.0,
                    seed=0,
                )
                payload = agent.load(
                    path,
                    expected_grid_size=self.env.size,
                )
                expected_actions = PLANE_ACTIONS
            else:
                agent = TabularAgent(
                    algorithm="n_step_sarsa",
                    epsilon=0.0,
                    seed=0,
                )
                payload = agent.load(path, expected_view_mode=mode)
                expected_actions = config.ACTIONS
            if payload.get("algorithm") != "n_step_sarsa":
                raise ValueError("This renderer expects an n-step SARSA Q-table")
            if any(
                len(values) != len(expected_actions)
                for values in agent.q.values()
            ):
                raise ValueError(
                    "Q-table action count does not match the selected vehicle"
                )
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.policy_status.set("Q-table not loaded")
            messagebox.showerror(
                "Could not load Q-table",
                str(error),
                parent=self.root,
            )
            return
        agent.epsilon = 0.0
        self._policy_agent = agent
        status = "{} loaded".format(os.path.basename(path))
        if isinstance(self.env, PlaneFireEnv):
            observation_label = (
                "full-map"
                if agent.observation_mode == "full_map"
                else "summary"
            )
            status += " ({} observations)".format(observation_label)
            if (
                self._policy_agent.movement_tick_cost is not None
                and self.env.movement_tick_cost
                != self._policy_agent.movement_tick_cost
            ):
                status += " (trained at {} tick/move)".format(
                    self._policy_agent.movement_tick_cost
                )
        else:
            status += " ({})".format(mode)
        self.policy_status.set(status)

    def _cancel_auto(self, keep_flag=False):
        if self._auto_job is not None:
            self.root.after_cancel(self._auto_job)
            self._auto_job = None
        if not keep_flag:
            self.auto.set(False)

    def _auto_tick(self):
        if not self.auto.get() or self.env.done:
            self.auto.set(False)
            self._auto_job = None
            return
        selected_policy = self.policy.get()
        policy_kind = (
            "random"
            if selected_policy == "Random"
            else "rule"
            if selected_policy in ("Rule policy", PLANE_FULL_VISION_POLICY)
            else "trained"
        )
        if policy_kind == "trained" and self._policy_agent is None:
            self.auto.set(False)
            self._auto_job = None
            return
        self.take_action(
            auto_action(
                self.env,
                self._policy_agent if policy_kind == "trained" else None,
                self._auto_rng,
                self._auto_position_history,
                policy=policy_kind,
            )
        )
        self._auto_position_history.append(self.env.agent_pos)
        if len(self._auto_position_history) > 7:
            del self._auto_position_history[:-7]
        if self.auto.get() and not self.env.done:
            self._auto_job = self.root.after(
                int(1100 / max(1.0, self.speed.get())), self._auto_tick
            )
        else:
            self.auto.set(False)
            self._auto_job = None

    # ---- drawing ------------------------------------------------------------
    def _box(self, pos):
        x1 = GRID_PADDING + pos[1] * TILE_SIZE
        y1 = GRID_PADDING + pos[0] * TILE_SIZE
        return x1, y1, x1 + TILE_SIZE, y1 + TILE_SIZE

    def _shadow_text(self, x, y, text, anchor, font, fill="white"):
        self.canvas.create_text(x + 1, y + 1, text=text, anchor=anchor, font=font, fill="#111827")
        self.canvas.create_text(x, y, text=text, anchor=anchor, font=font, fill=fill)

    def _draw_tree(self, box, color):
        x1, y1, x2, y2 = box
        s = TILE_SIZE
        cx = (x1 + x2) / 2
        top = y1 + 0.14 * s
        tree = scale_color(color, 0.62)
        self.canvas.create_rectangle(
            cx - 0.04 * s, top + 0.50 * s, cx + 0.04 * s, top + 0.62 * s,
            fill="#6B4423", outline="",
        )
        for lift, half, height in ((0.18, 0.30, 0.36), (0.0, 0.23, 0.32)):
            self.canvas.create_polygon(
                cx, top + lift * s,
                cx - half * s, top + (lift + height) * s,
                cx + half * s, top + (lift + height) * s,
                fill=tree, outline="",
            )

    def _draw_flame(self, box, stage, damage):
        x1, y1, x2, y2 = box
        s = TILE_SIZE
        cx = (x1 + x2) / 2
        base = y2 - 0.16 * s
        scale = STAGE_SCALE[stage]
        if scale == 0:
            for dx, dy in ((-10, 0), (3, -4), (14, 1)):
                self.canvas.create_oval(
                    cx + dx - 3, base + dy - 3, cx + dx + 3, base + dy + 3,
                    fill="#EA580C", outline="",
                )
            return
        for factor, color in ((1.0, flame_color(damage)), (0.55, "#FDE68A")):
            points = []
            for x, y in FLAME_SHAPE:
                points += [cx + x * 0.34 * s * scale * factor,
                           base - y * 0.62 * s * scale * factor]
            self.canvas.create_polygon(points, fill=color, outline="", smooth=True)

    def _draw_tag(self, box, text):
        x1, y1 = box[0], box[1]
        width = self.tag_font.measure(text) + 8
        self.canvas.create_rectangle(
            x1 + 3, y1 + 3, x1 + 3 + width, y1 + 17, fill="#111827", outline=""
        )
        self.canvas.create_text(
            x1 + 7, y1 + 10, text=text, anchor="w", font=self.tag_font, fill="white"
        )

    def _draw_health_bar(self, box, health):
        x1, y1, x2, y2 = box
        fraction = max(0.0, min(1.0, health / config.INITIAL_FOREST_HEALTH))
        left, right, top, bottom = x1 + 6, x2 - 6, y2 - 11, y2 - 5
        self.canvas.create_rectangle(left, top, right, bottom, fill="#111827", outline="")
        if fraction > 0:
            self.canvas.create_rectangle(
                left, top, left + (right - left) * fraction, bottom,
                fill=health_bar_color(fraction), outline="",
            )
        self._shadow_text(x1 + 6, y2 - 13, "{:g}".format(health), "sw", self.tag_font)

    def _draw_water(self, pos, box):
        x1, y1, x2, y2 = box
        units = self.env.water_sources.get(pos)
        empty = units is not None and units <= 0
        self.canvas.create_rectangle(
            x1, y1, x2, y2,
            fill=EMPTY_WATER_COLOR if empty else WATER_COLOR,
            outline="#E5E7EB", width=2,
        )
        wave = "#7DB8EE" if empty else "#5AA5E8"
        for fraction in (0.28, 0.5, 0.72):
            y = y1 + fraction * TILE_SIZE
            self.canvas.create_line(
                x1 + 8, y, x1 + 22, y - 4, x1 + 36, y, x1 + 50, y - 4,
                x1 + 64, y, fill=wave, width=2, smooth=True,
            )
        if units is None:
            return
        if empty:
            self._shadow_text((x1 + x2) / 2, (y1 + y2) / 2, "empty", "center", self.bold)
            return
        bar_top, bar_bottom = y1 + 10, y2 - 12
        self.canvas.create_rectangle(
            x2 - 15, bar_top, x2 - 7, bar_bottom, outline="white", width=1
        )
        fill_height = (bar_bottom - bar_top) * min(
            1.0, units / config.WATER_SOURCE_INITIAL_UNITS
        )
        self.canvas.create_rectangle(
            x2 - 15, bar_bottom - fill_height, x2 - 7, bar_bottom,
            fill="#BAE6FD", outline="",
        )
        self._shadow_text((x1 + x2) / 2 - 6, (y1 + y2) / 2, "S", "center", self.big)
        self._shadow_text(
            (x1 + x2) / 2 - 6, y2 - 11,
            "{}L".format(units * config.WATER_UNIT_LITERS), "center", self.tag_font,
        )

    def _draw_bridge(self, box):
        x1, y1, x2, y2 = box
        self.canvas.create_rectangle(
            x1, y1, x2, y2, fill=BRIDGE_COLOR, outline="#E5E7EB", width=2
        )
        for fraction in (0.2, 0.4, 0.6, 0.8):
            y = y1 + fraction * TILE_SIZE
            self.canvas.create_line(x1 + 6, y, x2 - 6, y, fill="#9CA3AF", width=3)

    def _draw_tile(self, pos, hints):
        env = self.env
        box = self._box(pos)
        x1, y1, x2, y2 = box
        terrain = env.terrain_at(pos)

        if terrain == WATER:
            self._draw_water(pos, box)
        elif terrain == BRIDGE:
            self._draw_bridge(box)
        else:
            color = tile_color(env, pos)
            self.canvas.create_rectangle(
                x1, y1, x2, y2, fill=color, outline="#E5E7EB", width=2
            )
            if terrain == BURNT:
                for dx, dy in ((0.25, 0.3), (0.6, 0.2), (0.45, 0.55), (0.7, 0.7), (0.3, 0.75)):
                    self.canvas.create_oval(
                        x1 + dx * TILE_SIZE - 2, y1 + dy * TILE_SIZE - 2,
                        x1 + dx * TILE_SIZE + 2, y1 + dy * TILE_SIZE + 2,
                        fill="#374151", outline="",
                    )
            else:
                self._draw_tree(box, color)
            if terrain == BURNING:
                stage = fire_stage(env, pos)
                fire_info = env.fire_info(pos)
                self.canvas.create_rectangle(
                    x1 + 2, y1 + 2, x2 - 2, y2 - 2, outline=FIRE_BORDER, width=3
                )
                self._draw_flame(
                    box, stage, config.INITIAL_FOREST_HEALTH - fire_info[0]
                )
                need = water_units_needed(stage)
                self._draw_tag(
                    box, stage if stage == "embers" else "{} {}u".format(stage, need)
                )
                self._draw_health_bar(box, fire_info[0])
            elif terrain == EXTINGUISHED:
                fire_info = env.fire_info(pos)
                health = 0 if fire_info is None else fire_info[0]
                self.canvas.create_rectangle(
                    x1 + 2, y1 + 2, x2 - 2, y2 - 2,
                    outline=EXTINGUISHED_COLOR, width=3,
                )
                self._draw_tag(box, "out")
                self._draw_health_bar(box, health)

        if hints:
            move, drop, fill = hints
            if pos in drop:
                self.canvas.create_rectangle(
                    x1 + 7, y1 + 7, x2 - 7, y2 - 7, outline=HINT_DROP, width=4
                )
            elif pos in move:
                self.canvas.create_rectangle(
                    x1 + 4, y1 + 4, x2 - 4, y2 - 4, outline=HINT_MOVE, width=2,
                    dash=(5, 3),
                )
            elif pos in fill:
                self.canvas.create_rectangle(
                    x1 + 3, y1 + 3, x2 - 3, y2 - 3, outline=HINT_FILL, width=4
                )

        if pos == env.agent_pos:
            self._draw_agent(box)

    def _draw_agent(self, box):
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, y1 + 36
        is_plane = isinstance(self.env, PlaneFireEnv)
        self.canvas.create_oval(
            cx - 16, cy - 16, cx + 16, cy + 16,
            fill=AGENT_COLOR, outline=AGENT_OUTLINE, width=3,
        )
        self.canvas.create_text(
            cx, cy, text="P" if is_plane else "F",
            fill=AGENT_OUTLINE, font=self.bold,
        )
        capacity = getattr(
            self.env,
            "bucket_capacity_units",
            config.BUCKET_CAPACITY_UNITS,
        )
        for index in range(capacity):
            px = cx + (index - (capacity - 1) / 2) * 13
            filled = index < self.env.bucket_units
            self.canvas.create_rectangle(
                px - 5, cy + 19, px + 5, cy + 28,
                fill="#38BDF8" if filled else "white",
                outline=AGENT_OUTLINE, width=2,
            )

    def _hint_sets(self, valid):
        env = self.env
        row, col = env.agent_pos
        move, drop, fill = set(), set(), set()
        if isinstance(env, PlaneFireEnv):
            for action_id, (dr, dc) in enumerate(PLANE_MOVE_DELTAS):
                if action_id in valid:
                    move.add((row + dr, col + dc))
            if PLANE_ACTION_TO_ID["DROP"] in valid:
                drop.update(
                    env._burning_plus_targets()[:env.drop_action_units]
                )
            if PLANE_ACTION_TO_ID["FILL"] in valid:
                fill.add(env.agent_pos)
            return move, drop, fill
        for name, (dr, dc) in config.MOVE_DELTAS.items():
            if config.ACTION_TO_ID[name] in valid:
                move.add((row + dr, col + dc))
        for name, (dr, dc) in config.DROP_DELTAS.items():
            if config.ACTION_TO_ID[name] in valid:
                drop.add((row + dr, col + dc))
        if config.ACTION_TO_ID["FILL"] in valid:
            for pos in env.water_sources:
                if abs(pos[0] - row) + abs(pos[1] - col) == 1 and env.water_sources[pos] > 0:
                    fill.add(pos)
        return move, drop, fill

    def _draw_bucket_pips(self):
        canvas = self.bucket_canvas
        canvas.delete("all")
        capacity = getattr(
            self.env,
            "bucket_capacity_units",
            config.BUCKET_CAPACITY_UNITS,
        )
        for index in range(capacity):
            x = 2 + index * 28
            filled = index < self.env.bucket_units
            canvas.create_rectangle(
                x, 3, x + 24, 21, fill="#38BDF8" if filled else "white",
                outline=AGENT_OUTLINE, width=2,
            )
        canvas.create_text(
            2 + capacity * 28 + 4, 12, anchor="w", font=self.font,
            text="{}/{}  ({} L)".format(
                self.env.bucket_units, capacity,
                self.env.bucket_units * config.WATER_UNIT_LITERS,
            ),
        )

    def _draw_done_frame(self):
        side = self.env.size * TILE_SIZE + GRID_PADDING * 2
        self.canvas.create_rectangle(
            2, 2, side - 2, side - 2, outline="#16A34A", width=5
        )

    def _render_log(self):
        log = self.log
        log.configure(state="normal")
        log.delete("1.0", "end")
        for text, tag in self.log_lines:
            log.insert("end", text + "\n", tag)
        log.see("end")
        log.configure(state="disabled")

    def refresh(self):
        env = self.env
        valid = set() if env.done else set(env.get_valid_actions())
        hints = self._hint_sets(valid) if self.show_hints.get() and not env.done else None

        self.canvas.delete("all")
        for row in range(env.size):
            for col in range(env.size):
                self._draw_tile((row, col), hints)
        if env.done:
            self._draw_done_frame()

        self._draw_bucket_pips()
        if env.done:
            summary = episode_summary(
                env,
                self.total_reward,
                self.total_ticks,
                self.total_water_used,
            )
            self.result_text.set(
                "Fire out: {}% saved in {:.1f} ticks; water used {}".format(
                    summary["saved_percent"],
                    summary["ticks"],
                    summary["water_used"],
                )
            )
        else:
            self.result_text.set("")
        left = env.health_left() / max(1, env.starting_forest_health) * 100
        self.health_bar["value"] = left
        self.health_text.set("{:.0f}%".format(left))
        self.state_text.set(
            plane_state_summary(env.get_state())
            if isinstance(env, PlaneFireEnv)
            else ""
        )
        self.info_text.set(
            "Burning: {}    Actions: {}    Ticks: {:.1f}    Water used: {}\n"
            "Return: {:+.2f}\n"
            "Map seed {}   Fire seed {}".format(
                len(env.fire_tiles),
                env.actions_taken,
                self.total_ticks,
                self.total_water_used,
                self.total_reward,
                self.current_seed,
                self.current_fire_seed,
            )
        )
        for action_name, button in self.action_buttons.items():
            action_id = self._action_id_for_name(action_name)
            if action_id is None:
                button.grid_remove()
                continue
            if not button.winfo_manager():
                button.grid()
            button.configure(state="normal" if action_id in valid else "disabled")
        self.undo_button.configure(state="normal" if self.history else "disabled")
        self._render_log()

    def run(self):
        self.root.mainloop()


def render(env):
    """Open the interactive grid for an environment."""
    GridRenderer(env).run()
