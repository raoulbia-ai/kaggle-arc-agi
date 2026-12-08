"""Hybrid-phase diagnostics (docs/iv/hybrid-prereg.md).

D1 ChainLevel2: the recorded open CONS failure (deliberate cross-level
reassembly; parity-locked at 8,000 in the CONS journal entry).
D2 DecoyForest: goal-judgement stress - five look-alike rare-write tiles,
one of which (the latch) opens a never-entered gate; nothing distinguishes
them cheaply except judgement about which mechanism is progress-relevant.
"""
from __future__ import annotations

import numpy as np

from .cons_mocks import ChainLevel, _Base
from .mocks import MF


class ChainLevel2(ChainLevel):
    WIN_LEVELS = 2


class DecoyForest(_Base):
    """Five tiles (values 8, 9, 11, 14 decoys; 12 latch) each 'light up' only
    on every 5th bump: decoys flash value->2->value with no downstream
    effect; the latch writes 12->13 persistently (reset restores).  Gate
    (5,10)=10 in the wall is enterable iff latch==13; target (5,12)=6 behind
    it.  2 levels -> WIN."""

    H, W = 10, 14
    START = (5, 2)
    WIN_LEVELS = 2
    TIMEOUT = 250

    def _init(self):
        super()._init()
        self.k = {c: 0 for c in ((2, 2), (2, 7), (7, 2), (7, 7), (4, 5))}
        self.lit = {c: False for c in ((2, 2), (2, 7), (7, 2), (7, 7))}
        self.latch = 12

    BASE = {(2, 2): 8, (2, 7): 9, (7, 2): 11, (7, 7): 14}

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[:, 10] = 1
        G[5, 10] = 10
        for c, v in self.BASE.items():
            G[c] = 2 if self.lit[c] else v
        G[4, 5] = self.latch
        G[5, 12] = 6
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        if tgt in self.BASE:
            self.k[tgt] += 1
            if self.k[tgt] % 5 == 0:
                self.lit[tgt] = not self.lit[tgt]
        elif tgt == (4, 5):
            self.k[tgt] += 1
            if self.k[tgt] % 5 == 0:
                self.latch = 13
        elif tgt == (5, 10):
            if self.latch == 13:
                self.pos = tgt
        elif tgt == (5, 12):
            return self._level_up()
        elif tgt[1] == 10:
            pass
        elif self._walk(tgt) and tgt not in ((4, 5), (5, 12)):
            self.pos = tgt
        return None
