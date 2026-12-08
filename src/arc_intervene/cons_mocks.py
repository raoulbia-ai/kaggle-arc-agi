"""Phase CONS falsification mocks (docs/iv/phase-cons-prereg.md U1-U5).

Generic mechanics only; deterministic (episode-step clocks); arcengine-shaped
frames via mocks.MF.  U5 guards reuse contr_mocks/actv_mocks directly.
"""
from __future__ import annotations

import numpy as np

from .mocks import MF

MOVES = {1: (-1, 0), 2: (0, 1), 3: (1, 0), 4: (0, -1)}


class _Base:
    H, W = 9, 11
    START = (4, 2)
    TIMEOUT = 200
    WIN_LEVELS = 2

    def __init__(self):
        self.levels = 0
        self._init()

    def _init(self):
        self.pos = self.START
        self.steps = 0

    def reset(self):
        self._init()
        return MF(self._grid(), levels=self.levels)

    def _walk(self, tgt):
        y, x = tgt
        return 1 <= y <= self.H - 2 and 1 <= x <= self.W - 2

    def _frame(self, state="NOT_FINISHED"):
        return MF(self._grid(), state=state, levels=self.levels)

    def _level_up(self):
        self.levels += 1
        self._init()
        if self.levels >= self.WIN_LEVELS:
            return self._frame("WIN")
        return None

    def step(self, aid, data=None):
        self.steps += 1
        if aid in MOVES:
            dy, dx = MOVES[aid]
            r = self._interact((self.pos[0] + dy, self.pos[1] + dx))
            if r is not None:
                return r
        if self.steps >= self.TIMEOUT:
            return self._frame("GAME_OVER")
        return self._frame()


class RemoteToggle(_Base):
    """U1: tile 13 at (6,3) toggles the FAR mode cell (1,1) between 3 and 4
    (remote actuator; the tile itself never changes).  Gate (4,6)=10 in a
    wall column is enterable iff mode==4; target (4,9)=6 behind it.
    2 levels -> WIN."""

    H, W = 9, 12

    def _init(self):
        super()._init()
        self.mode = 3

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[:, 6] = 1
        G[4, 6] = 10
        G[1, 1] = self.mode
        G[6, 3] = 13
        G[4, 9] = 6
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        if tgt == (6, 3):
            self.mode = 7 - self.mode
        elif tgt == (4, 6):
            if self.mode == 4:
                self.pos = tgt
        elif tgt == (4, 9):
            return self._level_up()
        elif tgt == (1, 1):
            pass
        elif tgt[1] == 6:
            pass
        elif self._walk(tgt) and tgt not in ((6, 3), (4, 9), (1, 1)):
            self.pos = tgt
        return None


class ScreenConjunction(_Base):
    """U2 (V9 MARK replica): beacon (1,1) is a per-step 6-phase counter
    (1,2,3,4,8,9); toggle (1,5) is bumpable 16<->17; device (5,5) writes
    14->15 on bump iff beacon==4 AND toggle==17 (palette disjoint from the
    beacon, as in V9).  Passive play stores refuting nulls for the singles;
    the pair must be adopted without trials on screened singles.
    Target (4,9)=6 iff device==15.  2 levels -> WIN."""

    TIMEOUT = 250

    def _init(self):
        super()._init()
        self.tog = 16
        self.dev = 14

    def _beacon(self):
        return (1, 2, 3, 4, 8, 9)[self.steps % 6]

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[1, 1] = self._beacon()
        G[1, 5] = self.tog
        G[5, 5] = self.dev
        G[4, 9] = 6
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        if tgt == (1, 5):
            self.tog = 33 - self.tog
        elif tgt == (5, 5):
            # gate on the PRE-step display (what the agent saw)
            if (1, 2, 3, 4, 8, 9)[(self.steps - 1) % 6] == 4 and self.tog == 17:
                self.dev = 15
        elif tgt == (4, 9):
            if self.dev == 15:
                return self._level_up()
        elif tgt == (1, 1):
            pass
        elif self._walk(tgt) and tgt not in ((1, 5), (5, 5), (4, 9), (1, 1)):
            self.pos = tgt
        return None


class SetWindow(_Base):
    """U3: beacon (1,1) 6-phase per-step counter; TWO serial gates (4,4) and
    (4,6), both value 10, enterable iff the displayed beacon is in {2,3} -
    consecutive entries land on consecutive phases, so crossing evidence
    necessarily spans BOTH window values.  Target (4,9)=6 behind them.
    3 levels -> WIN."""

    H, W = 9, 12
    WIN_LEVELS = 3
    TIMEOUT = 250

    def _beacon(self, s=None):
        return (1, 2, 3, 4, 8, 9)[(self.steps if s is None else s) % 6]

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[:, 4] = 1
        G[:, 6] = 1
        G[4, 4] = 10
        G[4, 6] = 10
        G[1, 1] = self._beacon()
        G[4, 9] = 6
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        if tgt in ((4, 4), (4, 6)):
            if self._beacon(self.steps - 1) in (2, 3):
                self.pos = tgt
        elif tgt == (4, 9):
            return self._level_up()
        elif tgt == (1, 1):
            pass
        elif tgt[1] in (4, 6):
            pass
        elif self._walk(tgt) and tgt not in ((4, 9), (1, 1)):
            self.pos = tgt
        return None


class ChainLevel(_Base):
    """U4 (V9 level-1 replica): beacon (1,1) 6-phase; mode (1,2) 10<->11
    toggled by entering EITHER colour-6 tile ((7,2) left, (2,8) middle);
    gate (8,5)=12 passable iff mode==11; MARK (3,7) 14->15 on visit iff
    mode==11 AND beacon==4; gate (4,9)=13 passable iff beacon in {2,3};
    LATCH (6,11) 16->17 on visit iff MARK==15 AND mode==10; exit (2,12)=20
    levels up iff LATCH==17.  1 level -> WIN.  Timeout 150 (V9-like).
    (A 2-level variant demanding deliberate cross-level chain REASSEMBLY is
    deferred: it requires phase-aligned firing under deterministic parity
    lock - documented as the next frontier in the journal.)"""

    H, W = 10, 15
    START = (5, 2)
    WIN_LEVELS = 1
    TIMEOUT = 150

    def _init(self):
        super()._init()
        self.mode = 10
        self.mark = 14
        self.latch = 16

    def _beacon(self, s=None):
        return (1, 2, 3, 4, 8, 9)[(self.steps if s is None else s) % 6]

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[:, 5] = 1
        G[:, 9] = 1
        G[8, 5] = 12
        G[4, 9] = 13
        G[1, 1] = self._beacon()
        G[1, 2] = self.mode
        G[7, 2] = 6
        G[2, 8] = 6
        G[3, 7] = self.mark
        G[6, 11] = self.latch
        G[2, 12] = 20
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        if tgt in ((7, 2), (2, 8)):
            self.mode = 21 - self.mode
            self.pos = tgt
        elif tgt == (8, 5):
            if self.mode == 11:
                self.pos = tgt
        elif tgt == (4, 9):
            if self._beacon(self.steps - 1) in (2, 3):
                self.pos = tgt
        elif tgt == (3, 7):
            if self.mode == 11 and self._beacon(self.steps - 1) == 4:
                self.mark = 15
            self.pos = tgt
        elif tgt == (6, 11):
            if self.mark == 15 and self.mode == 10:
                self.latch = 17
            self.pos = tgt
        elif tgt == (2, 12):
            if self.latch == 17:
                return self._level_up()
        elif tgt in ((1, 1), (1, 2)):
            pass
        elif tgt[1] in (5, 9):
            pass
        elif self._walk(tgt):
            self.pos = tgt
        return None
