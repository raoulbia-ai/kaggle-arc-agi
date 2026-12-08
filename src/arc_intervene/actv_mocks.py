"""Phase ACTV invariant mocks (docs/iv/phase-actv-prereg.md).

Generic mechanics only; deterministic; arcengine-shaped frames via mocks.MF.
"""
from __future__ import annotations

import numpy as np

from .mocks import MF

MOVES = {1: (-1, 0), 2: (0, 1), 3: (1, 0), 4: (0, -1)}


class _Base:
    H, W = 9, 11
    START = (4, 2)
    TIMEOUT = 120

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


class RareCondToggle(_Base):
    """T1a: device (5,5) writes 8->9 on bump ONLY when toggle (1,5) is 4;
    target (4,9)=6 levels up iff device==9.  2 levels -> WIN."""

    def _init(self):
        super()._init()
        self.tog = 3
        self.dev = 8

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[1, 5] = self.tog
        G[5, 5] = self.dev
        G[4, 9] = 6
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        if tgt == (1, 5):
            self.tog = 7 - self.tog
        elif tgt == (5, 5):
            if self.tog == 4:
                self.dev = 9
        elif tgt == (4, 9):
            if self.dev == 9:
                self.levels += 1
                self._init()
                if self.levels >= 3:
                    return self._frame("WIN")
        elif self._walk(tgt) and tgt not in ((1, 5), (5, 5), (4, 9)):
            self.pos = tgt
        return None


class RareCondClock(_Base):
    """T1b: device (5,5) writes 8->9 on bump only while the autonomous clock
    (1,1) shows 2 - a 3-step window in an 18-step cycle.  Target as T1a.
    2 levels -> WIN."""

    TIMEOUT = 140

    def _init(self):
        super()._init()
        self.t = 0
        self.dev = 8

    def _clock(self):
        return 2 if (self.t % 18) in (12, 13, 14) else 1

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[1, 1] = self._clock()
        G[5, 5] = self.dev
        G[4, 9] = 6
        G[self.pos] = 7
        return G

    def step(self, aid, data=None):
        self.t += 1
        return super().step(aid, data)

    def _interact(self, tgt):
        if tgt == (5, 5):
            if self._clock() == 2:
                self.dev = 9
        elif tgt == (4, 9):
            if self.dev == 9:
                self.levels += 1
                self._init()
                if self.levels >= 3:
                    return self._frame("WIN")
        elif self._walk(tgt) and tgt not in ((5, 5), (4, 9), (1, 1)):
            self.pos = tgt
        return None


class RareCondClockShort(RareCondClock):
    """T4: T1b with a short timeout forcing resets mid-confirmation (denser
    clock window so first discovery stays feasible within short episodes)."""

    TIMEOUT = 60

    def _clock(self):
        return 2 if (self.t % 12) in (7, 8, 9) else 1


class FalseCorr(_Base):
    """T2: device (5,5) writes 8->9 on every 3rd bump (hidden counter); the
    visible toggle (1,5) is irrelevant.  Passive coincidence must not become
    an adopted enabling context.  2 levels -> WIN."""

    def _init(self):
        super()._init()
        self.tog = 3
        self.dev = 8
        self.k = 0

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[1, 5] = self.tog
        G[5, 5] = self.dev
        G[4, 9] = 6
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        if tgt == (1, 5):
            self.tog = 7 - self.tog
        elif tgt == (5, 5):
            self.k += 1
            if self.k % 3 == 0:
                self.dev = 9
        elif tgt == (4, 9):
            if self.dev == 9:
                self.levels += 1
                self._init()
                if self.levels >= 3:
                    return self._frame("WIN")
        elif self._walk(tgt) and tgt not in ((1, 5), (5, 5), (4, 9)):
            self.pos = tgt
        return None


class CondPassage(_Base):
    """T3: gate cell (4,6)=10 in a full wall column is enterable ONLY while
    toggle (1,2) is 4; the target (4,9)=6 lies behind it.  1 level -> WIN."""

    H, W = 8, 12
    START = (4, 2)
    TIMEOUT = 150

    def __init__(self, decoy=False):
        self.decoy = decoy
        super().__init__()

    def _init(self):
        super()._init()
        self.tog = 3
        self.dec = 11
        self.deck = 0

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[:, 6] = 1
        G[4, 6] = 10
        G[1, 2] = self.tog
        G[4, 9] = 6
        if self.decoy:
            G[6, 2] = self.dec
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        if tgt == (1, 2):
            self.tog = 7 - self.tog
        elif self.decoy and tgt == (6, 2):
            self.deck += 1
            if self.deck % 5 == 0:
                self.dec = 12                    # rare, no downstream effect
        elif tgt == (4, 6):
            if self.tog == 4:
                self.pos = tgt
        elif tgt == (4, 9):
            self.levels += 1
            return self._frame("WIN")
        elif tgt[1] == 6:
            pass                                 # wall column
        elif self._walk(tgt) and tgt not in ((1, 2), (4, 9), (6, 2)):
            self.pos = tgt
        return None


def DecoyRare():
    """T6: CondPassage plus a rare decoy write with no downstream references."""
    return CondPassage(decoy=True)
