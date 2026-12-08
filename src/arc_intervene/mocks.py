"""IV-1 mock environments (design-spec section 8) + primitive selftest.

All mocks expose the arcengine-shaped surface consumed by MockIVEnv:
reset() -> frame, step(aid_int_or_6, data) -> frame, frame.state / .levels_completed /
.frame (list of grids, last = current) / .available_actions (ints).
"""
from __future__ import annotations

import numpy as np


class MF:
    def __init__(self, G, state="NOT_FINISHED", levels=0, avail=(1, 2, 3, 4), reward=None):
        self.frame = [G.tolist()]
        self.state = state
        self.levels_completed = levels
        self.available_actions = list(avail)
        self.reward = reward


class MockOneWayIV:
    """One-way counter: ACTION1 increments a 3-cell counter; full counter = level up.
    Two levels then WIN.  ACTION2/3/4 inert.  Deterministic; RESET restarts the level."""

    def __init__(self):
        self.levels = 0
        self.count = 0

    def _grid(self):
        G = np.zeros((10, 10), np.uint8)
        G[9, :] = 8                                  # static furniture
        for i in range(self.count):
            G[0, i * 2:i * 2 + 2] = 3                # counter pips (2px each)
        G[5, 5] = 7 + self.levels                    # level marker
        return G

    def reset(self):
        self.count = 0
        return MF(self._grid(), levels=self.levels)

    def step(self, aid, data=None):
        if aid == 1:
            self.count += 1
            if self.count >= 3:
                self.levels += 1
                self.count = 0
                if self.levels >= 2:
                    return MF(self._grid(), state="WIN", levels=self.levels)
        return MF(self._grid(), levels=self.levels)


class F60Dilemma:
    """Controlled 2x2 colour-4 mover (ACTION1: +1 column) and an autonomous 1x1 colour-4
    drifter that moves down every step regardless of the action.  Colour-level attribution
    (v1) provably conflates them; twin diffs must credit only the controlled square."""

    def __init__(self):
        self.levels = 0
        self._init()

    def _init(self):
        self.mx = 2          # mover top-left column (row 5)
        self.dy = 1          # drifter row (col 8)

    def _grid(self):
        G = np.zeros((16, 16), np.uint8)
        G[15, :] = 8
        G[5:7, self.mx:self.mx + 2] = 4
        G[self.dy % 14, 8] = 4
        return G

    def reset(self):
        self._init()
        return MF(self._grid())

    def step(self, aid, data=None):
        self.dy += 1                                  # autonomous, unconditional
        if aid == 1 and self.mx < 6:
            self.mx += 1
        return MF(self._grid())


class CondToggle:
    """State-conditioned mechanism (the F62 coverage gap):
    ACTION2 toggles a colour-9 'key' pixel; ACTION1 toggles the colour-5 door ONLY when
    the key pixel is present; ACTION3 inert.  With the door open AND the key stowed, ACTION4 -> LEVEL UP
    (five levels then WIN) - operators must TRANSFER: per-level play is too fast for the
    8-per-side scope bar, so adoption needs evidence accumulated across levels."""

    def __init__(self):
        self.levels = 0
        self._init()

    def _init(self):
        self.key = False
        self.door = False

    def _grid(self):
        G = np.zeros((12, 12), np.uint8)
        G[11, :] = 8
        if self.key:
            G[0, 10:12] = 9
        if self.door:
            G[5:8, 5:7] = 5
        G[2, 2] = 6 + self.levels                     # level marker
        return G

    def reset(self):
        self._init()
        return MF(self._grid(), levels=self.levels)

    def step(self, aid, data=None):
        if aid == 2:
            self.key = not self.key
        elif aid == 1 and self.key:
            self.door = not self.door
        elif aid == 4 and self.door and not self.key:
            self.levels += 1
            self._init()
            if self.levels >= 20:
                return MF(self._grid(), state="WIN", levels=self.levels)
        return MF(self._grid(), levels=self.levels)


class AdjPhase:
    """IV-2 gate mock (the F65 failure shape): avatar (1) moves in 4 directions; a clock
    cell cycles colours 2->3->10->11; ACTION5 'fires' ONLY when the avatar is adjacent
    to an object AND the clock shows that object's required phase (obj 4 needs phase 3,
    obj 5 needs phase 11); a fired object turns colour 7.  Both objects fired -> LEVEL UP
    (two levels then WIN).  Movement into border/objects is blocked."""

    NEED = {4: 3, 5: 11}
    PHASES = [2, 3, 10, 11]

    def __init__(self):
        self.levels = 0
        self._init()

    def _init(self):
        self.pos = [10, 2]
        self.t = 0
        self.done = {4: False, 5: False}
        self.obj = {4: (2, 3), 5: (9, 9)}

    def _grid(self):
        G = np.zeros((13, 13), np.uint8)
        G[0, :] = G[-1, :] = G[:, 0] = G[:, -1] = 9
        G[1, 11] = self.PHASES[self.t % 4]
        for c, (y, x) in self.obj.items():
            G[y, x] = 7 if self.done[c] else c
        G[self.pos[0], self.pos[1]] = 1
        return G

    def reset(self):
        self._init()
        return MF(self._grid(), levels=self.levels, avail=(1, 2, 3, 4, 5))

    def step(self, aid, data=None):
        self.t += 1
        y, x = self.pos
        moves = {1: (-1, 0), 2: (0, 1), 3: (1, 0), 4: (0, -1)}
        if aid in moves:
            ny, nx = y + moves[aid][0], x + moves[aid][1]
            blocked = not (1 <= ny <= 11 and 1 <= nx <= 11) or \
                any((ny, nx) == p for p in self.obj.values())
            if not blocked:
                self.pos = [ny, nx]
        elif aid == 5:
            phase = self.PHASES[self.t % 4]     # phase visible AFTER this step's tick
            for c, p in self.obj.items():
                if not self.done[c] and abs(y - p[0]) + abs(x - p[1]) == 1 \
                        and phase == self.NEED[c]:
                    self.done[c] = True
            if all(self.done.values()):
                self.levels += 1
                self._init()
                if self.levels >= 2:
                    return MF(self._grid(), state="WIN", levels=self.levels,
                              avail=(1, 2, 3, 4, 5))
        return MF(self._grid(), levels=self.levels, avail=(1, 2, 3, 4, 5))


class PushPhase:
    """IV-3 gate mock (heldout#2's shape): player (2) moves with a1-a4 (up/down/left/
    right), a5 waits; every action ticks a period-4 colour clock (cell cycles colours
    11,12,13,14).  3 and 4 are PUSHABLE: moving into one shifts it one cell (if free)
    and pays +0.05 - but 3 only at clock phases 0-1 (pre-tick colours 11/12), 4 only at
    phases 2-3 (13/14).  Pushing 3 onto pad 5 / 4 onto pad 6 LOCKS it (colour 9/10, +1).
    Both locked -> +5 and LEVEL UP (2 levels then WIN).  Episodes time out at 80 actions
    (GAME_OVER).  No death, autonomy, consumption or randomness."""


    def __init__(self):
        self.levels = 0
        self._init()

    def _init(self):
        self.t = 0
        self.pos = [7, 4]
        self.obj = {3: [4, 3], 4: [4, 5]}
        self.locked = {3: False, 4: False}
        self.steps = 0

    def _grid(self):
        G = np.zeros((9, 9), np.uint8)
        G[0, :] = G[-1, :] = G[:, 0] = G[:, -1] = 1
        G[1, 2:6] = 8
        G[1, 2 + self.t % 4] = 7
        G[2, 3] = 5 if not self.locked[3] else 0
        G[6, 5] = 6 if not self.locked[4] else 0
        for c, p in self.obj.items():
            G[p[0], p[1]] = (9 if c == 3 else 10) if self.locked[c] else c
        G[self.pos[0], self.pos[1]] = 2
        return G

    def reset(self):
        self._init()
        return MF(self._grid(), levels=self.levels, avail=(1, 2, 3, 4, 5))

    def _free(self, y, x):
        if not (1 <= y <= 7 and 1 <= x <= 7):
            return False
        return [y, x] not in self.obj.values()

    def step(self, aid, data=None):
        phase = self.t % 4
        self.t += 1
        self.steps += 1
        reward = 0.0
        moves = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}
        if aid in moves:
            dy, dx = moves[aid]
            ny, nx = self.pos[0] + dy, self.pos[1] + dx
            hit = next((c for c, p in self.obj.items() if p == [ny, nx]), None)
            if hit is not None and not self.locked[hit]:
                window = phase in ((0, 1) if hit == 3 else (2, 3))
                oy, ox = ny + dy, nx + dx
                if window and self._free(oy, ox):
                    self.obj[hit] = [oy, ox]
                    self.pos = [ny, nx]
                    reward = 0.05
                    pad = (2, 3) if hit == 3 else (6, 5)
                    if (oy, ox) == pad:
                        self.locked[hit] = True
                        reward = 1.0
                        if all(self.locked.values()):
                            reward = 5.0
                            self.levels += 1
                            self._init()
                            if self.levels >= 2:
                                return MF(self._grid(), state="WIN",
                                          levels=self.levels, avail=(1, 2, 3, 4, 5),
                                          reward=reward)
            elif hit is None and self._free(ny, nx):
                self.pos = [ny, nx]
        if self.steps >= 80:
            return MF(self._grid(), state="GAME_OVER", levels=self.levels,
                      avail=(1, 2, 3, 4, 5), reward=reward)
        return MF(self._grid(), levels=self.levels, avail=(1, 2, 3, 4, 5), reward=reward)


class TwoLatch:
    """IV-4 dev mock = V3 mechanics rebuilt (V3 is development material post-grading):
    player 7; actions a1 left, a2 INTERACT, a3 down, a4 right, a5 up; movement blocked
    by walls(5)+devices; 3-bit binary lamp clock (colours 2 on / 1 off) advanced ONLY by
    successful movement, period 8, initial phase 3; INTERACT adjacent to device 3 at
    phase 6 latches it (->4); adjacent to device 8 at phase 2 latches it (->6); both
    latched -> +1 reward and LEVEL UP (2 levels then WIN); 120-step episode timeout
    (GAME_OVER, reward 0)."""

    def __init__(self):
        self.levels = 0
        self._init()

    def _init(self):
        self.steps = 0
        self.phase = 3
        self.pos = (7, 5)
        self.la = False
        self.lb = False
        self.da = (2, 2)
        self.db = (2, 8)
        self.walls = set()
        for r in range(10):
            self.walls |= {(r, 0), (r, 10)}
        for c in range(11):
            self.walls |= {(0, c), (9, c)}
        self.walls |= {(2, 5), (3, 5), (4, 2), (4, 3), (4, 7), (4, 8), (6, 5),
                       (7, 2), (7, 8)}

    def _grid(self):
        G = np.zeros((10, 11), np.uint8)
        for r, c in self.walls:
            G[r, c] = 5
        bits = ((self.phase >> 2) & 1, (self.phase >> 1) & 1, self.phase & 1)
        for cell, bit in zip(((2, 9), (4, 9), (6, 9)), bits):
            G[cell] = 2 if bit else 1
        G[self.da] = 4 if self.la else 3
        G[self.db] = 6 if self.lb else 8
        G[self.pos] = 7
        return G

    def reset(self):
        self._init()
        return MF(self._grid(), levels=self.levels, avail=(1, 2, 3, 4, 5))

    def step(self, aid, data=None):
        moves = {1: (0, -1), 3: (1, 0), 4: (0, 1), 5: (-1, 0)}
        reward = 0.0
        if aid == 2:
            if not self.la and abs(self.pos[0] - self.da[0]) + abs(self.pos[1] - self.da[1]) == 1 \
                    and self.phase == 6:
                self.la = True
            elif not self.lb and abs(self.pos[0] - self.db[0]) + abs(self.pos[1] - self.db[1]) == 1 \
                    and self.phase == 2:
                self.lb = True
        elif aid in moves:
            dy, dx = moves[aid]
            nxt = (self.pos[0] + dy, self.pos[1] + dx)
            if nxt not in self.walls and nxt not in (self.da, self.db):
                self.pos = nxt
                self.phase = (self.phase + 1) % 8
        self.steps += 1
        if self.la and self.lb:
            reward = 1.0
            self.levels += 1
            self._init()
            if self.levels >= 2:
                return MF(self._grid(), state="WIN", levels=self.levels,
                          avail=(1, 2, 3, 4, 5), reward=reward)
            return MF(self._grid(), levels=self.levels, avail=(1, 2, 3, 4, 5),
                      reward=reward)
        if self.steps >= 120:
            return MF(self._grid(), state="GAME_OVER", levels=self.levels,
                      avail=(1, 2, 3, 4, 5), reward=reward)
        return MF(self._grid(), levels=self.levels, avail=(1, 2, 3, 4, 5), reward=reward)


class NonDetMock:
    """Hidden RNG not reset by RESET: preflight must FAIL this game (exclusion path)."""

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.levels = 0
        self.px = (3, 3)

    def _grid(self):
        G = np.zeros((8, 8), np.uint8)
        G[8 - 1, :] = 8
        G[self.px] = 4
        return G

    def reset(self):
        self.px = (int(self.rng.integers(0, 7)), int(self.rng.integers(0, 7)))
        return MF(self._grid())

    def step(self, aid, data=None):
        self.px = (int(self.rng.integers(0, 7)), int(self.rng.integers(0, 7)))
        return MF(self._grid())


# ------------------------------------------------------------------ primitive selftest
def selftest():
    """Deterministic checks of the twin primitive itself (no learner)."""
    from .twins import MockIVEnv, TwinLab, rollout_effect, ReplayDivergence

    ok = True

    def chk(name, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    # 1. caching: identical request costs zero further actions
    env = MockIVEnv(F60Dilemma(), 10_000)
    lab = TwinLab(env)
    pad = ("a", 3)
    r1 = lab.twin((), ("a", 1), 3, pad)
    used = env.actions
    r2 = lab.twin((), ("a", 1), 3, pad)
    chk("rollout cache is free on repeat", env.actions == used and r1 is r2)

    # 2. F60 dilemma: drifter cancels; only the controlled mover is attributed
    rp = lab.twin((), pad, 3, pad)
    eff = rollout_effect(r1, rp)
    moved = [e for e in eff if len(e) == 4 and e[1] == "moved"]
    chk("dilemma: ACTION1 vs pad attributes exactly one colour-4 move",
        len(moved) == 1 and moved[0][0] == 4 and moved[0][2:] == (0, 1))
    r3 = lab.twin((), ("a", 2), 3, pad)
    chk("dilemma: inert action == pad (drifter fully cancels)",
        rollout_effect(r3, rp) == ())

    # 3. replay verification counts frames and passes on a deterministic env
    lab2 = TwinLab(MockIVEnv(F60Dilemma(), 10_000))
    p = (("a", 1), ("a", 2))
    lab2.twin(p, ("a", 1), 2, pad)
    lab2.twin(p, ("a", 3), 2, pad)          # second twin replays + verifies the prefix
    chk("replay byte-verification exercised", lab2.replay_verified_frames >= len(p))

    # 4. nondeterminism is caught, not absorbed
    lab3 = TwinLab(MockIVEnv(NonDetMock(), 10_000))
    caught = False
    try:
        for aid in (2, 3, 4, 2, 3):
            lab3.twin((("a", 1),), ("a", aid), 1, ("a", 3))
    except ReplayDivergence:
        caught = True
    chk("nondet mock raises ReplayDivergence", caught)

    # 5. terminal effects surface (counter mock levels up inside a twin)
    env5 = MockIVEnv(MockOneWayIV(), 10_000)
    lab5 = TwinLab(env5)
    p3 = (("a", 1), ("a", 1))
    r_up = lab5.twin(p3, ("a", 1), 2, ("a", 2))
    chk("level-up inside a twin is a TERMINAL effect", r_up.terminal == "LEVELUP")
    chk("env level advanced and lab invalidated prefixes",
        env5.levels == 1 and lab5.level in (None, 1) and not lab5.prefix_frames)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if selftest() else 1)
