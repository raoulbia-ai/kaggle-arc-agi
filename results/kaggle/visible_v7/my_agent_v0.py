"""arc-action-economy submission agent v0 (D4 pipeline validation).

Model-free heuristic: cycles through available actions, never repeats an
action that provably did nothing in the exact same state (border-trimmed
frame hash), clicks only on non-background cells. Purpose: validate the
submission pipeline end-to-end. Not a serious agent.
"""

import hashlib
import random
from typing import Any

import numpy as np
from arcengine import FrameData, GameAction, GameState

from agents.agent import Agent


class MyAgent(Agent):
    MAX_ACTIONS = float("inf")
    BORDER = 3

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.rng = random.Random(hash(self.game_id) % (2**32))
        self.failed: dict[str, set[str]] = {}
        self.last_key: tuple[str, str] | None = None
        self.counter = 0
        self.last_grid: np.ndarray | None = None
        self.last_levels = 0

    # ---- helpers ----

    def _grid(self, frame: FrameData) -> np.ndarray | None:
        try:
            return np.asarray(frame.frame[-1])
        except (IndexError, TypeError, ValueError):
            return None

    def _hash(self, grid: np.ndarray) -> str:
        b = self.BORDER
        t = grid[b:-b, b:-b] if min(grid.shape) > 2 * b else grid
        return hashlib.sha1(t.tobytes()).hexdigest()

    def _click_xy(self, grid: np.ndarray, state_hash: str) -> tuple[int, int]:
        vals, counts = np.unique(grid, return_counts=True)
        bg = vals[counts.argmax()]
        ys, xs = np.nonzero(grid != bg)
        bad = self.failed.get(state_hash, set())
        order = list(range(len(xs)))
        self.rng.shuffle(order)
        for i in order[:64]:
            x, y = int(xs[i]), int(ys[i])
            if f"click@{x},{y}" not in bad:
                return x, y
        return self.rng.randint(0, 63), self.rng.randint(0, 63)

    # ---- Agent interface ----

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        return latest_frame.state is GameState.WIN

    def choose_action(self, frames: list[FrameData], latest_frame: FrameData) -> GameAction:
        grid = self._grid(latest_frame)

        # Record whether the previous action was a no-op in its state.
        if grid is not None and self.last_grid is not None and self.last_key:
            level_delta = latest_frame.levels_completed - self.last_levels
            if grid.shape == self.last_grid.shape:
                b = self.BORDER
                if min(grid.shape) > 2 * b:
                    changed = int((grid[b:-b, b:-b] != self.last_grid[b:-b, b:-b]).sum())
                else:
                    changed = int((grid != self.last_grid).sum())
            else:
                changed = 1
            if changed == 0 and level_delta == 0:
                state_hash, key = self.last_key
                self.failed.setdefault(state_hash, set()).add(key)
        self.last_grid = grid
        self.last_levels = latest_frame.levels_completed

        if latest_frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            self.last_key = None
            return GameAction.RESET

        available = [a for a in GameAction if a is not GameAction.RESET]
        try:
            ids = set(int(a) for a in latest_frame.available_actions)
            avail = [a for a in available if a.value in ids] if ids else available
            available = avail or available
        except (AttributeError, TypeError, ValueError):
            pass

        state_hash = self._hash(grid) if grid is not None else "none"
        bad = self.failed.get(state_hash, set())

        for _ in range(len(available) * 2):
            self.counter += 1
            action = available[self.counter % len(available)]
            if action.is_complex():
                if grid is None:
                    x = y = self.rng.randint(0, 63)
                else:
                    x, y = self._click_xy(grid, state_hash)
                key = f"click@{x},{y}"
                if key in bad:
                    continue
                action.set_data({"x": x, "y": y})
                action.reasoning = {"policy": "heuristic-cycle-v0", "target": key}
                self.last_key = (state_hash, key)
                return action
            key = action.name
            if key in bad:
                continue
            action.reasoning = f"heuristic-cycle-v0 {key}"
            self.last_key = (state_hash, key)
            return action

        # Everything known-ineffective: fall back to pure random.
        action = self.rng.choice(available)
        if action.is_complex():
            action.set_data({"x": self.rng.randint(0, 63), "y": self.rng.randint(0, 63)})
        self.last_key = None
        return action
