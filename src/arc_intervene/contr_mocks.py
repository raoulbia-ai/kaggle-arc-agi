"""Phase CONTR falsification mocks (docs/iv/phase-contr-prereg.md T1-T8).

Generic mechanics only; deterministic; arcengine-shaped frames via mocks.MF.
T2 reuses actv_mocks.FalseCorr (hidden modulo device + coincidental toggle).
"""
from __future__ import annotations

import numpy as np

from .mocks import MF

MOVES = {1: (-1, 0), 2: (0, 1), 3: (1, 0), 4: (0, -1)}


class _Base:
    H, W = 9, 11
    START = (4, 2)
    TIMEOUT = 150
    WIN_LEVELS = 3

    def __init__(self):
        self.levels = 0
        self.t = 0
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

    def _specials(self):
        return ()

    def _level_up(self):
        self.levels += 1
        self._init()
        if self.levels >= self.WIN_LEVELS:
            return self._frame("WIN")
        return None

    def step(self, aid, data=None):
        self.steps += 1
        self.t += 1
        self._tick()
        if aid in MOVES:
            dy, dx = MOVES[aid]
            r = self._interact((self.pos[0] + dy, self.pos[1] + dx))
            if r is not None:
                return r
        if self.steps >= self.TIMEOUT:
            return self._frame("GAME_OVER")
        return self._frame()

    def _tick(self):
        pass


class CleanContrast(_Base):
    """T1: device (4,5) 8->9 on bump ONLY when toggle (1,8) is 4.  The device
    sits on the natural path so a null bump precedes any success.  Target
    (4,9)=6 levels up iff device==9.  3 levels -> WIN."""

    def _init(self):
        super()._init()
        self.tog = 3
        self.dev = 8

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[1, 8] = self.tog
        G[4, 5] = self.dev
        G[4, 9] = 6
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        if tgt == (1, 8):
            self.tog = 7 - self.tog
        elif tgt == (4, 5):
            if self.tog == 4:
                self.dev = 9
        elif tgt == (4, 9):
            if self.dev == 9:
                return self._level_up()
        elif self._walk(tgt) and tgt not in ((1, 8), (4, 5), (4, 9)):
            self.pos = tgt
        return None


class Actuator(_Base):
    """T3: phase z at (1,1) advances 1->2->4->1 ONLY when tile 13 at (5,2) is
    bumped.  Gate (4,6)=10 in a wall column is enterable iff z==2; target
    (4,9)=6 behind it.  2 levels -> WIN."""

    H, W = 9, 12
    WIN_LEVELS = 2
    TIMEOUT = 200

    def _init(self):
        super()._init()
        self.z = 1

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[:, 6] = 1
        G[4, 6] = 10
        G[1, 1] = self.z
        G[5, 2] = 13
        G[4, 9] = 6
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        if tgt == (5, 2):
            self.z = {1: 2, 2: 4, 4: 1}[self.z]
        elif tgt == (4, 6):
            if self.z == 2:
                self.pos = tgt
        elif tgt == (4, 9):
            return self._level_up()
        elif tgt == (1, 1):
            pass
        elif tgt[1] == 6:
            pass
        elif self._walk(tgt) and tgt not in ((5, 2), (4, 9), (1, 1)):
            self.pos = tgt
        return None


class TrueAutonomous(_Base):
    """T4: phase z at (1,1) is a genuine clock (rare 3-of-24-step window).
    Gate (4,6)=10 enterable iff z==2; target (4,9)=6 behind it.  No actuator
    exists.  4 levels -> WIN (repeated crossings make passive luck expensive;
    the exploit path must wait for the window deliberately)."""

    H, W = 9, 12
    WIN_LEVELS = 4
    TIMEOUT = 200

    def _init(self):
        super()._init()

    def _zval(self, s):
        # rare window: z==2 only 3 steps out of every 24
        ph = s % 24
        return 2 if ph in (12, 13, 14) else (1 if ph < 12 else 4)

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[:, 6] = 1
        G[4, 6] = 10
        G[1, 1] = self._zval(self.steps)
        G[4, 9] = 6
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        # the gate honours the phase the agent SAW before acting
        if tgt == (4, 6):
            if self._zval(self.steps - 1) == 2:
                self.pos = tgt
        elif tgt == (4, 9):
            return self._level_up()
        elif tgt == (1, 1):
            pass
        elif tgt[1] == 6:
            pass
        elif self._walk(tgt) and tgt not in ((4, 9), (1, 1)):
            self.pos = tgt
        return None


class Conjunction(_Base):
    """T5: device (4,5) 8->9 on bump iff toggle A (1,3)==4 AND toggle B
    (1,7)==4.  Target (4,9)=6 iff device==9.  2 levels -> WIN."""

    WIN_LEVELS = 2
    TIMEOUT = 200

    def _init(self):
        super()._init()
        self.ta = 3
        self.tb = 3
        self.dev = 8

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[1, 3] = self.ta
        G[1, 7] = self.tb
        G[4, 5] = self.dev
        G[4, 9] = 6
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        if tgt == (1, 3):
            self.ta = 7 - self.ta
        elif tgt == (1, 7):
            self.tb = 7 - self.tb
        elif tgt == (4, 5):
            if self.ta == 4 and self.tb == 4:
                self.dev = 9
        elif tgt == (4, 9):
            if self.dev == 9:
                return self._level_up()
        elif self._walk(tgt) and tgt not in ((1, 3), (1, 7), (4, 5), (4, 9)):
            self.pos = tgt
        return None


class ExpensiveIrrelevant(_Base):
    """T6: the relevant chain (toggle (1,3) -> device (4,5) -> target (4,9))
    plus a COSTLY decoy: cell (7,9)=11 in a far corner writes 11->12 on every
    5th bump, with no downstream references.  3 levels -> WIN."""

    def _init(self):
        super()._init()
        self.tog = 3
        self.dev = 8
        self.deck = 0
        self.dec = 11

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[1, 3] = self.tog
        G[4, 5] = self.dev
        G[4, 9] = 6
        G[7, 9] = self.dec
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        if tgt == (1, 3):
            self.tog = 7 - self.tog
        elif tgt == (4, 5):
            if self.tog == 4:
                self.dev = 9
        elif tgt == (7, 9):
            self.deck += 1
            if self.deck % 5 == 0:
                self.dec = 12
        elif tgt == (4, 9):
            if self.dev == 9:
                return self._level_up()
        elif self._walk(tgt) and tgt not in ((1, 3), (4, 5), (4, 9), (7, 9)):
            self.pos = tgt
        return None


class PersistentProgress(_Base):
    """T7: latch (2,2) 8->9 on bump (persistent in-episode, reset clears);
    device (5,5) 12->13 on bump iff latch==9; target (4,9)=6 iff device==13.
    Counts resets that wasted a standing latch.  2 levels -> WIN."""

    WIN_LEVELS = 2
    TIMEOUT = 250

    def __init__(self):
        self.wasted_resets = 0
        super().__init__()

    def _init(self):
        super()._init()
        self.latch = 8
        self.dev = 12

    def reset(self):
        if getattr(self, "latch", 8) == 9 and self.dev != 13:
            self.wasted_resets += 1
        return super().reset()

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[2, 2] = self.latch
        G[5, 5] = self.dev
        G[4, 9] = 6
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        if tgt == (2, 2):
            self.latch = 9
        elif tgt == (5, 5):
            if self.latch == 9:
                self.dev = 13
        elif tgt == (4, 9):
            if self.dev == 13:
                return self._level_up()
        elif self._walk(tgt) and tgt not in ((2, 2), (5, 5), (4, 9)):
            self.pos = tgt
        return None


class AccountingLivelock(_Base):
    """T8 (V8 replica): a middle chamber behind gate (4,4)=10 holds device
    (2,6) 8->9 (write on visit-style bump).  At global t>=150 the gate seals
    (becomes wall) FOREVER - the device candidate turns permanently
    unreachable.  The win chain stays in the left chamber: toggle (7,2)
    3<->4, device2 (6,2) 14->15 iff toggle==4, target (2,1)=6 iff 15.
    Episode timeout 120 forces one GAME_OVER.  2 levels -> WIN."""

    H, W = 9, 9
    START = (4, 2)
    WIN_LEVELS = 2
    TIMEOUT = 120

    def _init(self):
        super()._init()
        self.dev = 8
        self.tog = 3
        self.dev2 = 14

    def _sealed(self):
        return self.t >= 150

    def _grid(self):
        G = np.zeros((self.H, self.W), np.uint8)
        G[0, :] = G[-1, :] = 1
        G[:, 0] = G[:, -1] = 1
        G[:, 4] = 1
        G[4, 4] = 1 if self._sealed() else 10
        G[2, 6] = self.dev
        G[7, 2] = self.tog
        G[6, 2] = self.dev2
        G[2, 1] = 6
        G[self.pos] = 7
        return G

    def _interact(self, tgt):
        if tgt == (4, 4):
            if not self._sealed():
                self.pos = tgt
        elif tgt == (2, 6):
            self.dev = 9
        elif tgt == (7, 2):
            self.tog = 7 - self.tog
        elif tgt == (6, 2):
            if self.tog == 4:
                self.dev2 = 15
        elif tgt == (2, 1):
            if self.dev2 == 15:
                return self._level_up()
        elif tgt[1] == 4:
            pass
        elif self._walk(tgt) and tgt not in ((2, 6), (7, 2), (6, 2), (2, 1)):
            self.pos = tgt
        return None
