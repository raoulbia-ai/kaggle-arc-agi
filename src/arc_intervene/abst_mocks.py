"""Phase ABST invariant mocks (docs/iv/phase-abst-prereg.md, pre-freeze bars).

Generic mechanics only - no semantics shared with any heldout game's source
(V6 is used solely as a frozen diagnostic trace elsewhere).  All deterministic;
arcengine-shaped frames via mocks.MF.
"""
from __future__ import annotations

import numpy as np

from .mocks import MF

MOVES = {1: (-1, 0), 2: (0, 1), 3: (1, 0), 4: (0, -1)}


class ResetRestore:
    """G1: one REVERSIBLE variable (cell (1,4): 3<->4 on bump) and one
    RESET-RESTORED PERSISTENT variable (cell (5,4): 8->9 on bump, no in-episode
    inverse, restored by reset/level).  Bumping target (3,7)=6 levels up iff
    persistent==9 AND reversible==4.  2 levels -> WIN.  100-step timeout."""

    def __init__(self):
        self.levels = 0
        self._init()

    def _init(self):
        self.pos = (3, 1)
        self.rev = 3
        self.per = 8
        self.steps = 0

    def _grid(self):
        G = np.zeros((7, 9), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[1, 4] = self.rev
        G[5, 4] = self.per
        G[3, 7] = 6
        G[self.pos] = 7
        return G

    def reset(self):
        self._init()
        return MF(self._grid(), levels=self.levels)

    def step(self, aid, data=None):
        self.steps += 1
        if aid in MOVES:
            dy, dx = MOVES[aid]
            ny, nx = self.pos[0] + dy, self.pos[1] + dx
            tgt = (ny, nx)
            if tgt == (1, 4):
                self.rev = 7 - self.rev          # 3 <-> 4
            elif tgt == (5, 4):
                self.per = 9                     # one-way within episode
            elif tgt == (3, 7):
                if self.per == 9 and self.rev == 4:
                    self.levels += 1
                    self._init()
                    if self.levels >= 2:
                        return MF(self._grid(), state="WIN", levels=self.levels)
            elif 1 <= ny <= 5 and 1 <= nx <= 7:
                self.pos = tgt
        if self.steps >= 100:
            return MF(self._grid(), state="GAME_OVER", levels=self.levels)
        return MF(self._grid(), levels=self.levels)


class PosFlood:
    """G2: a large open arena (many mover positions) around a tiny control space:
    one toggle (2,2): 3<->4 on bump; bump target (9,11)=6 wins iff toggle==4.
    1 level -> WIN.  Tests raw-vs-abstract compression."""

    def __init__(self, decoy=False):
        self.levels = 0
        self.decoy = decoy
        self._init()

    def _init(self):
        self.pos = (6, 6)
        self.tog = 3
        self.dec = 11
        self.steps = 0

    def _grid(self):
        G = np.zeros((12, 14), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[2, 2] = self.tog
        G[9, 11] = 6
        if self.decoy:
            G[10, 2] = self.dec
        G[self.pos] = 7
        return G

    def reset(self):
        self._init()
        return MF(self._grid(), levels=self.levels)

    def step(self, aid, data=None):
        self.steps += 1
        if aid in MOVES:
            dy, dx = MOVES[aid]
            ny, nx = self.pos[0] + dy, self.pos[1] + dx
            tgt = (ny, nx)
            if tgt == (2, 2):
                self.tog = 7 - self.tog
            elif self.decoy and tgt == (10, 2):
                self.dec = 12                    # permanent, irrelevant
            elif tgt == (9, 11):
                if self.tog == 4:
                    self.levels += 1
                    return MF(self._grid(), state="WIN", levels=self.levels)
            elif 1 <= ny <= 10 and 1 <= nx <= 12 and tgt != (10, 2):
                self.pos = tgt
        if self.steps >= 400:
            return MF(self._grid(), state="GAME_OVER", levels=self.levels)
        return MF(self._grid(), levels=self.levels)


def DecoyPersist():
    """G4: PosFlood plus an irrelevant permanent decoration."""
    return PosFlood(decoy=True)


class ModeGate:
    """G3: mode-typed avatar and a visit-written persistent prerequisite.
    Avatar starts colour 7; ENTERING tile (2,2)=3 transforms it to colour 2
    (one-way; tile remains).  The divider gate (4,6)=10 admits only mode-2.
    Standing on seal (2,9)=8 writes it to 9 on departure (persistent within
    episode; reset restores 8).  Bumping exit (6,9)=6 levels up iff seal==9
    (only mode-2 can be there).  2 levels -> WIN (level 2 forces deliberate
    reconstruction of mode + seal: the composition test).  120-step timeout."""

    def __init__(self):
        self.levels = 0
        self._init()

    def _init(self):
        self.pos = (5, 2)
        self.mode = 7
        self.seal = 8
        self.steps = 0

    def _grid(self):
        G = np.zeros((8, 12), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[:, 6] = 1
        G[4, 6] = 10
        G[2, 2] = 3
        G[2, 9] = self.seal
        G[6, 9] = 6
        G[self.pos] = self.mode
        return G

    def reset(self):
        self._init()
        return MF(self._grid(), levels=self.levels)

    def _enterable(self, tgt):
        y, x = tgt
        if not (1 <= y <= 6 and 1 <= x <= 10):
            return False
        if x == 6:
            return tgt == (4, 6) and self.mode == 2
        if tgt == (2, 2):
            return True
        if tgt == (2, 9):
            return True
        if tgt == (6, 9):
            return False
        return True

    def step(self, aid, data=None):
        self.steps += 1
        if aid in MOVES:
            dy, dx = MOVES[aid]
            tgt = (self.pos[0] + dy, self.pos[1] + dx)
            if tgt == (6, 9):
                if self.seal == 9 and self.mode == 2:
                    self.levels += 1
                    self._init()
                    if self.levels >= 2:
                        return MF(self._grid(), state="WIN", levels=self.levels)
            elif self._enterable(tgt):
                if self.pos == (2, 9):
                    self.seal = 9                # departure-revealed write
                self.pos = tgt
                if tgt == (2, 2) and self.mode == 7:
                    self.mode = 2                # one-way transform
        if self.steps >= 120:
            return MF(self._grid(), state="GAME_OVER", levels=self.levels)
        return MF(self._grid(), levels=self.levels)
