import argparse
import csv
import glob
import json
import os
import random
import re
import statistics
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import config
from env import ForestFireEnv
from evaluate import evaluate_q_file
from policies import random_agent, rule_agent


def infer_view_mode(q_path, payload):
    saved_mode = payload.get("view_mode")
    if saved_mode:
        return saved_mode
    name = os.path.basename(q_path).lower()
    if "local_no_window" in name:
        return "local_no_window"
    if "full_window" in name:
        return "full_window"
    if "local" in name:
        return "local"
    return "full"


def training_seed(q_path):
    match = re.search(r"_seed(\d+)_q\.json$", os.path.basename(q_path))
    return int(match.group(1)) if match else 0


def evaluate_q_table(q_path, fire_seeds):
    with open(q_path, "r", encoding="utf-8") as source:
        payload = json.load(source)
    mode = infer_view_mode(q_path, payload)
    config.VIEW_MODE = mode
    seed = training_seed(q_path)
    _, summary = evaluate_q_file(
        q_path,
        fire_seeds,
        seed=seed,
    )
    return {
        "kind": "q_table",
        "q_file": os.path.relpath(q_path, PROJECT_DIR),
        "algorithm": payload.get("algorithm", ""),
        "view_mode": mode,
        "n_step": payload.get("n_step", 1),
        "training_seed": seed,
        "mean_score": round(summary["mean_score"], 6),
        "mean_saved": round(summary["mean_saved"], 6),
        "mean_steps": round(summary["mean_steps"], 6),
        "episodes": len(fire_seeds),
    }


def evaluate_policy(policy_name, fire_seeds):
    env = ForestFireEnv(
        seed=config.DEFAULT_MAP_SEED,
        fixed_layout=True,
        fixed_fire=False,
    )
    rng = random.Random(12345)
    scores = []
    saved = []
    steps = []

    for fire_seed in fire_seeds:
        state = env.reset(
            seed=config.DEFAULT_MAP_SEED,
            fire_seed=fire_seed,
        )
        score = 0.0
        while not env.done:
            if policy_name == "random":
                action = random_agent(env, rng)
            else:
                action = rule_agent(env, state)
            state, reward, done, info = env.step(action)
            score += reward
        scores.append(score)
        saved.append(info.get("health_saved_fraction", 0.0))
        steps.append(info["actions_taken"])

    return {
        "kind": policy_name,
        "q_file": "",
        "algorithm": policy_name,
        "view_mode": "full",
        "n_step": "",
        "training_seed": "",
        "mean_score": round(statistics.mean(scores), 6),
        "mean_saved": round(statistics.mean(saved), 6),
        "mean_steps": round(statistics.mean(steps), 6),
        "episodes": len(fire_seeds),
    }


def apply_tick_mode(tick_mode):
    if tick_mode == "current":
        return
    if tick_mode != "pre_fix":
        raise ValueError("Unknown tick mode: {}".format(tick_mode))

    original_step = ForestFireEnv.step

    def pre_fix_step(self, action):
        result = original_step(self, action)
        self._fire_tick_remainder = 0
        return result

    ForestFireEnv.step = pre_fix_step


def quick_eval(
    number=10,
    first_seed=1000,
    output_dir="debugging",
    tick_mode="current",
):
    apply_tick_mode(tick_mode)
    q_paths = sorted(
        glob.glob(
            os.path.join(PROJECT_DIR, "results", "**", "*_q.json"),
            recursive=True,
        )
    )
    compatible_q_paths = []
    incompatible_q_paths = []
    for q_path in q_paths:
        with open(q_path, "r", encoding="utf-8") as source:
            payload = json.load(source)
        mode = infer_view_mode(q_path, payload)
        if (
            mode in ("local", "local_no_window")
            and payload.get("local_view_radius") != config.LOCAL_VIEW_RADIUS
        ):
            incompatible_q_paths.append(q_path)
        else:
            compatible_q_paths.append(q_path)

    fire_seeds = tuple(
        range(first_seed, first_seed + number)
    )
    rows = []
    for q_path in compatible_q_paths:
        rows.append(evaluate_q_table(q_path, fire_seeds))
    rows.append(evaluate_policy("random", fire_seeds))
    rows.append(evaluate_policy("rule", fire_seeds))

    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_DIR, output_dir)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "quick_eval.csv")
    fieldnames = [
        "kind",
        "q_file",
        "algorithm",
        "view_mode",
        "n_step",
        "training_seed",
        "mean_score",
        "mean_saved",
        "mean_steps",
        "episodes",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(
        "Evaluated {} compatible Q-tables and 2 policies on {} seeds".format(
            len(compatible_q_paths),
            number,
        )
    )
    if incompatible_q_paths:
        print(
            "Skipped {} local Q-tables with incompatible sensing radius:".format(
                len(incompatible_q_paths)
            )
        )
        for q_path in incompatible_q_paths:
            print(os.path.relpath(q_path, PROJECT_DIR))
    print("Wrote", output_path)
    return output_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--number", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--output-dir", default="debugging")
    parser.add_argument(
        "--tick-mode",
        choices=("current", "pre_fix"),
        default="current",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    quick_eval(
        args.number,
        args.first_seed,
        args.output_dir,
        args.tick_mode,
    )
