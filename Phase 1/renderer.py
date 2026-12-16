import random

import config
from env import BRIDGE, BURNING, BURNT, EXTINGUISHED, WATER


WATER_COLOR = "#2585D8"
BRIDGE_COLOR = "#808080"
HEALTHY_FOREST_COLOR = "#228B22"
TILE_SIZE = 72
GRID_PADDING = 8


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
    terrain = env._terrain_at(pos)
    if terrain == WATER:
        return WATER_COLOR
    if terrain == BRIDGE:
        return BRIDGE_COLOR
    if terrain == BURNT:
        return forest_color(0)
    if terrain in (BURNING, EXTINGUISHED):
        fire = env._fire_data.get(pos)
        return forest_color(0 if fire is None else fire.health)
    return HEALTHY_FOREST_COLOR


class GridRenderer:
    def __init__(self, env):
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.env = env
        self.current_seed = config.DEFAULT_MAP_SEED
        self.root = tk.Tk()
        self.root.title("Forest Fire Management - Phase 1")
        self.root.resizable(False, False)

        self.canvas = tk.Canvas(
            self.root,
            width=env.size * TILE_SIZE + GRID_PADDING * 2,
            height=env.size * TILE_SIZE + GRID_PADDING * 2,
            highlightthickness=0,
            background="#F3F4F6",
        )
        self.canvas.pack(padx=12, pady=(12, 4))

        self.status = tk.StringVar()
        ttk.Label(self.root, textvariable=self.status).pack(pady=4)

        legend = ttk.Frame(self.root)
        legend.pack(pady=4)
        for label, color in (
            ("Forest / healthy", HEALTHY_FOREST_COLOR),
            ("Water", WATER_COLOR),
            ("Refill source (S)", WATER_COLOR),
            ("Bridge", BRIDGE_COLOR),
            ("Burning", "#EF4444"),
            ("Firefighter", "#FDE047"),
            ("Low health", "#174617"),
        ):
            tk.Label(
                legend,
                text=" " + label + " ",
                background=color,
                foreground="white" if label in ("Burning", "Low health") else "black",
                padx=3,
                pady=3,
            ).pack(side="left", padx=2)

        ttk.Label(
            self.root,
            text=(
                "Red ! = active fire; black = burnt. "
                "Extinguished forest keeps its remaining-health shade."
            ),
        ).pack(pady=4)
        seed_controls = ttk.Frame(self.root)
        seed_controls.pack(pady=(4, 8))
        ttk.Label(seed_controls, text="Seed mode:").grid(
            row=0, column=0, padx=4
        )
        self.seed_mode = tk.StringVar(value="Fixed")
        self.seed_mode_box = ttk.Combobox(
            seed_controls,
            textvariable=self.seed_mode,
            values=("Fixed", "Random"),
            state="readonly",
            width=9,
        )
        self.seed_mode_box.grid(row=0, column=1, padx=4)
        self.seed_mode_box.bind(
            "<<ComboboxSelected>>", self.update_seed_controls
        )
        self.seed_value = tk.StringVar(value=str(config.DEFAULT_MAP_SEED))
        self.seed_entry = ttk.Entry(
            seed_controls, textvariable=self.seed_value, width=12
        )
        self.seed_entry.grid(row=0, column=2, padx=4)
        ttk.Button(
            seed_controls, text="Reset", command=self.reset_episode
        ).grid(row=0, column=3, padx=4)
        self.random_fire = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            seed_controls,
            text="Random fire",
            variable=self.random_fire,
        ).grid(row=0, column=4, padx=4)
        ttk.Label(self.root, text="Choose a valid action:").pack(pady=(8, 2))
        self.action_frame = ttk.Frame(self.root)
        self.action_frame.pack(padx=12, pady=(0, 12))

        self.last_action = None
        self.refresh()

    def update_seed_controls(self, event=None):
        state = "disabled" if self.seed_mode.get() == "Random" else "normal"
        self.seed_entry.configure(state=state)

    def reset_episode(self):
        if self.seed_mode.get() == "Random":
            seed = random.SystemRandom().randrange(0, 2 ** 32)
        else:
            try:
                seed = int(self.seed_value.get().strip())
            except ValueError:
                from tkinter import messagebox

                messagebox.showerror(
                    "Invalid seed", "Enter an integer for the fixed seed."
                )
                return

        self.env.fixed_fire = not self.random_fire.get()
        self.env.reset(seed=seed)
        self.current_seed = seed
        self.last_action = None
        self.refresh()

    def refresh(self):
        tk = self.tk
        self.canvas.delete("all")

        for row in range(self.env.size):
            for col in range(self.env.size):
                pos = (row, col)
                x1 = GRID_PADDING + col * TILE_SIZE
                y1 = GRID_PADDING + row * TILE_SIZE
                x2 = x1 + TILE_SIZE
                y2 = y1 + TILE_SIZE
                terrain = self.env._terrain_at(pos)
                color = tile_color(self.env, pos)
                self.canvas.create_rectangle(
                    x1, y1, x2, y2, fill=color, outline="#E5E7EB", width=2
                )

                if terrain == BURNING:
                    self.canvas.create_oval(
                        x2 - 25, y1 + 6, x2 - 7, y1 + 24,
                        fill="#EF4444", outline="#FDE047", width=2,
                    )
                    self.canvas.create_text(
                        x2 - 16, y1 + 15, text="!", fill="white",
                        font=("Segoe UI", 10, "bold"),
                    )
                if pos in self.env.water_sources:
                    source_units = self.env.water_sources[pos]
                    self.canvas.create_text(
                        (x1 + x2) / 2,
                        (y1 + y2) / 2,
                        text="S\n{}L".format(source_units * config.WATER_UNIT_LITERS),
                        fill="white",
                        font=("Segoe UI", 10, "bold"),
                    )

                if terrain in (BURNING, EXTINGUISHED):
                    fire = self.env._fire_data.get(pos)
                    health = 0 if fire is None else fire.health
                    if health < config.INITIAL_FOREST_HEALTH:
                        self.canvas.create_text(
                            x1 + 5, y2 - 5, text="{:g}".format(health), anchor="sw",
                            fill="white" if health < 45 else "#111827",
                            font=("Segoe UI", 9, "bold"),
                        )

                if pos == self.env.agent_pos:
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    self.canvas.create_oval(
                        center_x - 9, center_y - 9, center_x + 9, center_y + 9,
                        fill="#FDE047", outline="#1E3A8A", width=2,
                    )
                    self.canvas.create_text(
                        center_x, center_y, text="A", fill="#1E3A8A",
                        font=("Segoe UI", 8, "bold"),
                    )

        last_action = (
            "" if self.last_action is None else " | Last: " + self.last_action
        )
        self.status.set(
            "Seed: {}   Bucket: {}/{}   Burning: {}   Actions: {}{}".format(
                self.current_seed,
                self.env.bucket_units,
                config.BUCKET_CAPACITY_UNITS,
                len(self.env.fire_tiles),
                self.env.actions_taken,
                last_action,
            )
        )

        for child in self.action_frame.winfo_children():
            child.destroy()

        if self.env.done:
            tk.Label(self.action_frame, text="Episode finished").grid(
                row=0, column=0, padx=4, pady=4
            )
            return

        from tkinter import ttk

        valid_actions = set(self.env.get_valid_actions())
        for action_id, action_name in enumerate(config.ACTIONS):
            ttk.Button(
                self.action_frame,
                text=action_name.replace("_", " ").title(),
                state="normal" if action_id in valid_actions else "disabled",
                command=lambda selected=action_id: self.take_action(selected),
            ).grid(
                row=action_id // 3,
                column=action_id % 3,
                padx=3,
                pady=3,
                sticky="ew",
            )

    def take_action(self, action_id):
        _, reward, _, _ = self.env.step(action_id)
        self.last_action = "{} ({:+.2f})".format(
            config.ACTIONS[action_id].replace("_", " ").title(), reward
        )
        self.refresh()

    def run(self):
        self.root.mainloop()


def render(env):
    """Open the interactive grid for an environment."""
    GridRenderer(env).run()
