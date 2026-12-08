"""CONS-C click-channel validation mock.

ClickGate: a remote actuator reachable ONLY through the click channel - the
value-9 tile at (2,2) is walled in (visible, untouchable by walking);
clicking it toggles the far mode cell (1,1) between 3 and 4; the wall gate
(4,6)=10 is enterable iff mode==4; target (4,9)=6.  2 levels -> WIN.
Advertises actions (1,2,3,4,6).  Generic mechanics; deterministic.
"""
from __future__ import annotations

import numpy as np

from .mocks import MF

MOVES = {1: (-1, 0), 2: (0, 1), 3: (1, 0), 4: (0, -1)}


class ClickGate:
    H, W = 9, 12
    START = (5, 2)
    TIMEOUT = 200
    WIN_LEVELS = 2

    def __init__(self):
        self.levels = 0
        self._init()

    def _init(self):
        self.pos = self.START
        self.steps = 0
        self.mode = 3

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[:, 6] = 1
        G[4, 6] = 10
        # walled-in click tile
        G[1, 1:4] = 1
        G[3, 1:4] = 1
        G[2, 3] = 1
        G[2, 2] = 9
        G[1, 1] = 1
        G[2, 1] = 1
        # mode indicator (far, unreachable corner display)
        G[7, 1] = self.mode
        G[4, 9] = 6
        G[self.pos] = 7
        return G

    def _frame(self, state="NOT_FINISHED"):
        return MF(self._grid(), state=state, levels=self.levels,
                  avail=(1, 2, 3, 4, 6))

    def reset(self):
        self._init()
        return self._frame()

    def _level_up(self):
        self.levels += 1
        self._init()
        if self.levels >= self.WIN_LEVELS:
            return self._frame("WIN")
        return None

    def step(self, aid, data=None):
        self.steps += 1
        if aid == 6 and data is not None:
            y, x = int(data.get("y", 0)), int(data.get("x", 0))
            if (y, x) == (2, 2):
                self.mode = 7 - self.mode
        elif aid in MOVES:
            dy, dx = MOVES[aid]
            r = self._interact((self.pos[0] + dy, self.pos[1] + dx))
            if r is not None:
                return r
        if self.steps >= self.TIMEOUT:
            return self._frame("GAME_OVER")
        return self._frame()

    def _walk(self, tgt):
        y, x = tgt
        if not (1 <= y <= self.H - 2 and 1 <= x <= self.W - 2):
            return False
        G = self._grid()
        return int(G[tgt]) in (0, 6, 10)

    def _interact(self, tgt):
        if tgt == (4, 6):
            if self.mode == 4:
                self.pos = tgt
        elif tgt == (4, 9):
            return self._level_up()
        elif int(self._grid()[tgt]) == 0:
            self.pos = tgt
        return None
