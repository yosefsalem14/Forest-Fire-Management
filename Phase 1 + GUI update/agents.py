import json
import random
from collections import deque

import config


def _deserialize_state(state_key):
    values = json.loads(state_key)
    return tuple(
        tuple(value) if isinstance(value, list) else value
        for value in values
    )


class TabularAgent:
    def __init__(
        self,
        algorithm,
        alpha=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.999,
        n_step=1,
        seed=0,
        view_mode=None,
    ):
        if algorithm not in ("q_learning", "sarsa", "n_step_sarsa"):
            raise ValueError("Unknown algorithm: {}".format(algorithm))
        if not (
            0.0 <= epsilon <= 1.0
            and 0.0 <= epsilon_end <= 1.0
        ):
            raise ValueError("Invalid epsilon range")

        self.algorithm = algorithm
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.n_step = n_step
        self.view_mode = view_mode
        self.rng = random.Random(seed)
        self.q = {}
        self.states_seen = set()
        self._n_step_history = deque()

    def reset_episode(self):
        self._n_step_history.clear()

    def values(self, state):
        self.states_seen.add(state)
        if state not in self.q:
            self.q[state] = [0.0] * len(config.ACTIONS)
        return self.q[state]

    def epsilon_greedy(self, state, valid_actions):
        valid_actions = tuple(sorted(valid_actions))
        if not valid_actions:
            raise ValueError("epsilon_greedy received no valid actions")

        if self.rng.random() < self.epsilon:
            return self.rng.choice(valid_actions)

        values = self.values(state)
        best_value = max(values[action] for action in valid_actions)
        best_actions = [
            action for action in valid_actions
            if values[action] == best_value
        ]
        return self.rng.choice(best_actions)

    def greedy(self, state, valid_actions):
        valid_actions = tuple(sorted(valid_actions))
        if not valid_actions:
            raise ValueError("greedy received no valid actions")
        values = self.values(state)
        best_value = max(values[action] for action in valid_actions)
        best_actions = [
            action for action in valid_actions
            if values[action] == best_value
        ]
        return self.rng.choice(best_actions)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def update(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_action=None,
        valid_next_actions=None,
    ):
        if self.algorithm == "q_learning":
            self.update_q_learning(
                state,
                action,
                reward,
                next_state,
                done,
                valid_next_actions,
            )
        elif self.algorithm == "sarsa":
            self.update_sarsa(
                state,
                action,
                reward,
                next_state,
                done,
                next_action,
            )
        else:
            self.update_n_step_sarsa(
                state,
                action,
                reward,
                next_state,
                done,
                next_action,
            )

    def update_q_learning(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        valid_next_actions,
    ):
        values = self.values(state)
        if done:
            target = reward
        else:
            if not valid_next_actions:
                raise ValueError("Q-learning requires valid next actions")
            next_values = self.values(next_state)
            target = reward + self.gamma * max(
                next_values[next_action]
                for next_action in valid_next_actions
            )
        values[action] += self.alpha * (target - values[action])

    def update_sarsa(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_action,
    ):
        values = self.values(state)
        if done:
            target = reward
        else:
            if next_action is None:
                raise ValueError("SARSA requires next_action")
            target = (
                reward
                + self.gamma * self.values(next_state)[next_action]
            )
        values[action] += self.alpha * (target - values[action])

    def update_n_step_sarsa(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_action,
    ):
        self._n_step_history.append(
            {
                "state": state,
                "action": action,
                "reward": reward,
                "next_state": next_state,
                "done": done,
                "next_action": next_action,
            }
        )

        if len(self._n_step_history) >= self.n_step:
            self._apply_n_step_transition()

    def _apply_n_step_transition(self, flush=False):
        if not self._n_step_history:
            return

        transitions = list(self._n_step_history)
        target_transition_count = len(transitions) if flush else self.n_step
        if target_transition_count == 0:
            return

        target_transitions = transitions[:target_transition_count]
        target = 0.0
        bootstrap_state = None
        bootstrap_action = None
        terminal = False

        for offset, transition in enumerate(target_transitions):
            target += (self.gamma ** offset) * transition["reward"]
            if transition["done"]:
                terminal = True
                break

        if not terminal:
            bootstrap_transition = target_transitions[-1]
            bootstrap_state = bootstrap_transition["next_state"]
            bootstrap_action = bootstrap_transition["next_action"]

        first = target_transitions[0]
        values = self.values(first["state"])
        if bootstrap_state is not None:
            target += (
                self.gamma ** len(target_transitions)
                * self.values(bootstrap_state)[bootstrap_action]
            )
        values[first["action"]] += self.alpha * (target - values[first["action"]])

        self._n_step_history.popleft()

    def finish_episode(self):
        while self._n_step_history:
            self._apply_n_step_transition(flush=True)

    def set_next_valid_actions(self, valid_actions):
        self._next_valid_actions = tuple(sorted(valid_actions))

    def clear_next_valid_actions(self):
        self._next_valid_actions = None

    def save(self, path):
        serializable = {
            json.dumps(list(state)): values
            for state, values in self.q.items()
        }
        payload = {
            "algorithm": self.algorithm,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay": self.epsilon_decay,
            "states_seen": sorted(
                json.dumps(list(state))
                for state in self.states_seen
            ),
            "q": serializable,
        }
        if self.algorithm == "n_step_sarsa":
            payload["n_step"] = self.n_step
        if self.view_mode is not None:
            payload["view_mode"] = self.view_mode
            if self.view_mode in ("local", "local_no_window"):
                payload["local_view_radius"] = config.LOCAL_VIEW_RADIUS
        with open(path, "w", encoding="utf-8") as output:
            json.dump(payload, output, sort_keys=True)

    def load(self, path, expected_view_mode=None):
        with open(path, "r", encoding="utf-8") as source:
            payload = json.load(source)
        saved_view_mode = payload.get("view_mode")
        if expected_view_mode is not None:
            if (
                saved_view_mode is not None
                and saved_view_mode != expected_view_mode
            ):
                raise ValueError(
                    "Q-table view mode {} does not match {}".format(
                        saved_view_mode,
                        expected_view_mode,
                    )
                )
            self.view_mode = expected_view_mode
        else:
            self.view_mode = saved_view_mode
        resolved_view_mode = expected_view_mode or saved_view_mode
        if resolved_view_mode in ("local", "local_no_window"):
            saved_radius = payload.get("local_view_radius")
            if saved_radius != config.LOCAL_VIEW_RADIUS:
                raise ValueError(
                    "Q-table local view radius {} does not match {}".format(
                        saved_radius,
                        config.LOCAL_VIEW_RADIUS,
                    )
                )
        self.q = {
            _deserialize_state(state_key): values
            for state_key, values in payload["q"].items()
        }
        self.states_seen = {
            _deserialize_state(state_key)
            for state_key in payload.get("states_seen", [])
        }
        return payload

