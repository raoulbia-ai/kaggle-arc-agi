"""IV-1 twin-rollout primitive (docs/iv/design-spec.md section 3).

A twin T(P, a, h) is: RESET -> replay prefix P (byte-verified against the recorded
frames) -> execute a -> h padding steps -> return the h+1 observed grids.  Because the
environment is deterministic (preflight-gated, and re-verified on every replay), any
difference between two twins of the same prefix is caused by the varied action.

Every environment action - RESET included - increments the one budget counter
(prereg accounting invariant).  Rollouts are cached: determinism means a repeated
(level, prefix, action, h) request is free.
"""
from __future__ import annotations

import collections
import math

import numpy as np


class Done(Exception):
    """WIN or BUDGET - ends the run for this game."""


class ReplayDivergence(Exception):
    """A replayed prefix produced a different frame: determinism violated mid-run."""


# ------------------------------------------------------------------ grid utilities
# copied (trimmed) from the frozen v1 Executor; the frozen tree is never imported.
def bg_colour(G):
    vals, counts = np.unique(G, return_counts=True)
    return int(vals[np.argmax(counts)])


def comps(G):
    bg = bg_colour(G)
    seen = np.zeros_like(G, bool)
    out = []
    for (y, x) in np.argwhere(G != bg):
        if seen[y, x]:
            continue
        c = int(G[y, x])
        stack = [(y, x)]; seen[y, x] = True; cells = []
        while stack:
            cy, cx = stack.pop(); cells.append((cy, cx))
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < G.shape[0] and 0 <= nx < G.shape[1] and not seen[ny, nx] \
                        and int(G[ny, nx]) == c:
                    seen[ny, nx] = True; stack.append((ny, nx))
        a = np.array(cells)
        out.append({"colour": c, "size": len(cells),
                    "bbox": (int(a[:, 0].min()), int(a[:, 1].min()),
                             int(a[:, 0].max()), int(a[:, 1].max())),
                    "centroid": (int(a[:, 0].mean()), int(a[:, 1].mean()))})
    out.sort(key=lambda o: -o["size"])
    return out


def cf_diff(Ga, Gb):
    """Counterfactual diff between two same-timestep twin grids: canonical, coordinate-free
    event set usable as an effect signature across states.
    Events: (colour, 'moved', dy, dx) exact vectors / (colour, 'size', log-bucket) /
    (colour, 'appeared'|'vanished', log-bucket of px)."""
    if Ga.shape == Gb.shape and (Ga == Gb).all():
        return ()
    ca, cb = comps(Ga), comps(Gb)
    bya = collections.defaultdict(list)
    for o in ca:
        bya[o["colour"]].append(o)
    events = []
    for ob in cb:
        pool = bya.get(ob["colour"], [])
        best = None
        for oa in pool:
            if abs(oa["size"] - ob["size"]) > 0.2 * max(oa["size"], ob["size"]) + 2:
                continue
            d = abs(oa["centroid"][0] - ob["centroid"][0]) + abs(oa["centroid"][1] - ob["centroid"][1])
            if best is None or d < best[0]:
                best = (d, oa)
        if best is None:
            events.append((ob["colour"], "appeared", _b(ob["size"])))
            continue
        d, oa = best
        pool.remove(oa)
        if d == 0 and oa["size"] == ob["size"]:
            continue
        if oa["size"] != ob["size"]:
            events.append((ob["colour"], "size", _b(abs(ob["size"] - oa["size"]))))
        if d > 0:
            events.append((ob["colour"], "moved",
                           ob["centroid"][0] - oa["centroid"][0],
                           ob["centroid"][1] - oa["centroid"][1]))
    for col, pool in bya.items():
        for oa in pool:
            events.append((col, "vanished", _b(oa["size"])))
    return tuple(sorted(events))


def _b(x):
    return int(math.log2(max(1, x)))


# ------------------------------------------------------------------ env wrapper
class IVEnv:
    """Minimal wrapper: one budget counter, no auto-anything.  Real env or injected mock."""

    def __init__(self, game, budget, env=None):
        if env is None:
            from arc_agi import Arcade, OperationMode      # offline official engine
            self.arc = Arcade(operation_mode=OperationMode.OFFLINE)
            card = self.arc.open_scorecard(tags=["iv1"])
            self.env = self.arc.make(game, scorecard_id=card)
        else:
            self.env = env
        self.budget = budget
        self.actions = 0
        self.fr = None
        self.levels = 0
        self.deaths = 0
        self.last_reward = None

    def _count(self):
        self.actions += 1
        if self.actions > self.budget:
            raise Done("BUDGET")

    def grid(self):
        return np.asarray(self.fr.frame[-1], dtype=np.uint8)

    def state(self):
        return str(self.fr.state)

    def legal_ids(self):
        return sorted(int(getattr(a, "value", a)) for a in self.fr.available_actions)

    def reset(self):
        self._count()
        self.fr = self.env.reset()
        self.levels = self.fr.levels_completed
        return self.grid()

    def act(self, sig, click_cell=None):
        """sig = ('a', id) or ('c', colour_key); click resolved to click_cell (y, x).
        Returns (grid, note) where note in {'', 'DEATH', 'LEVELUP', ...}. WIN raises Done."""
        self._count()
        if sig[0] == "c":
            y, x = click_cell
            self.fr = self._step_click(int(y), int(x))
        else:
            self.fr = self._step_id(int(sig[1]))
        self.last_reward = getattr(self.fr, "reward", None)
        note = ""
        if self.fr.levels_completed > self.levels:
            self.levels = self.fr.levels_completed
            note = "LEVELUP"
        st = str(self.fr.state)
        if "WIN" in st:
            raise Done("WIN")
        if "GAME_OVER" in st:
            self.deaths += 1
            note = "DEATH"
        return self.grid(), note

    def _step_id(self, aid):
        from arcengine import GameAction
        return self.env.step(GameAction.from_id(aid))

    def _step_click(self, y, x):
        from arcengine import GameAction
        return self.env.step(GameAction.ACTION6, data={"x": x, "y": y})


class MockIVEnv(IVEnv):
    """IVEnv over an injected mock without arcengine imports."""

    def __init__(self, mock, budget):
        super().__init__(None, budget, env=mock)

    def _step_id(self, aid):
        return self.env.step(aid)

    def _step_click(self, y, x):
        return self.env.step(6, data={"x": x, "y": y})


# ------------------------------------------------------------------ twin laboratory
def click_sig_cell(G, key):
    """Resolve a click signature to a concrete cell on grid G.
    key = int colour -> centroid-nearest cell of the largest object of that colour;
    key = 'bg'      -> the first background cell."""
    if key == "bg":
        b = bg_colour(G)
        ys, xs = np.where(G == b)
        return (int(ys[0]), int(xs[0])) if len(ys) else (0, 0)
    objs = [o for o in comps(G) if o["colour"] == key]
    if not objs:
        return None
    o = objs[0]
    cy, cx = o["centroid"]
    if int(G[cy, cx]) == key:
        return (cy, cx)
    ys, xs = np.where(G == key)
    d = np.abs(ys - cy) + np.abs(xs - cx)
    i = int(np.argmin(d))
    return (int(ys[i]), int(xs[i]))


class Rollout:
    __slots__ = ("grids", "terminal", "rewards")

    def __init__(self, grids, terminal="", rewards=()):
        self.grids = grids            # h+1 grids (post-action frame first) unless terminated early
        self.terminal = terminal      # '' | 'DEATH' | 'LEVELUP'
        self.rewards = tuple(rewards) # per-step env rewards (None where absent)

    def key(self):
        return (tuple(g.tobytes() for g in self.grids), self.terminal, self.rewards)


class TwinLab:
    """Owns the prefix registry and the rollout cache for the CURRENT level.
    Level change invalidates both (prefixes are level-relative)."""

    def __init__(self, env: IVEnv):
        self.env = env
        self.level = None
        self.start_grid = None       # level-start grid (state of the empty prefix)
        self.prefix_frames = {}      # prefix tuple -> [grid bytes] recorded at first run
        self.cache = {}              # (prefix, action_sig, h) -> Rollout
        self.replays = 0
        self.replay_verified_frames = 0

    def _sync_level(self):
        if self.env.levels != self.level:
            self.level = self.env.levels
            self.start_grid = None
            self.prefix_frames.clear()
            self.cache.clear()

    def _run_prefix(self, prefix):
        """RESET + replay prefix with byte verification.  Returns the state grid."""
        G = self.env.reset()
        self._sync_level()
        if self.start_grid is None:
            self.start_grid = G.copy()
        elif G.tobytes() != self.start_grid.tobytes():
            raise ReplayDivergence("level-start grid changed across resets")
        rec = self.prefix_frames.get(prefix)
        frames = []
        for i, sig in enumerate(prefix):
            cell = click_sig_cell(G, sig[1]) if sig[0] == "c" else None
            if sig[0] == "c" and cell is None:
                raise ReplayDivergence(f"click target {sig} absent at step {i}")
            G, note = self.env.act(sig, cell)
            if note == "LEVELUP":
                # a known prefix that levels up is consumed by the loop, not replayed here
                raise ReplayDivergence(f"prefix leveled up at step {i} (stale prefix)")
            if note == "DEATH":
                raise ReplayDivergence(f"prefix died at step {i} (stale prefix)")
            frames.append(G.tobytes())
            if rec is not None:
                if frames[i] != rec[i]:
                    raise ReplayDivergence(f"frame mismatch at prefix step {i}")
                self.replay_verified_frames += 1
        if rec is None:
            self.prefix_frames[prefix] = frames
        else:
            self.replays += 1
        return G

    def state_grid(self, prefix):
        """Grid at the end of a prefix, free when already recorded (no env actions)."""
        self._sync_level()
        if prefix == ():
            if self.start_grid is None:
                return self._run_prefix(())
            return self.start_grid
        rec = self.prefix_frames.get(prefix)
        if rec:
            return np.frombuffer(rec[-1], dtype=np.uint8).reshape(self.start_grid.shape)
        return self._run_prefix(prefix)

    def twin(self, prefix, sig, h, pad_sig):
        """Run (or fetch) T(prefix, sig, h).  Cost when not cached: 1 reset + |prefix| + 1 + h."""
        self._sync_level()
        key = (prefix, sig, h, pad_sig)
        if key in self.cache:
            return self.cache[key]
        G = self._run_prefix(prefix)
        cell = click_sig_cell(G, sig[1]) if sig[0] == "c" else None
        if sig[0] == "c" and cell is None:
            ro = Rollout([], "NO-TARGET")
            self.cache[key] = ro
            return ro
        grids = []
        rewards = []
        terminal = ""
        Gc, note = self.env.act(sig, cell)
        grids.append(Gc.copy())
        rewards.append(self.env.last_reward)
        if note in ("DEATH", "LEVELUP"):
            terminal = note
        else:
            for _ in range(h):
                cellp = None
                if pad_sig[0] == "c":
                    cellp = click_sig_cell(Gc, pad_sig[1])
                    if cellp is None:                 # pad's colour vanished mid-rollout:
                        cellp = click_sig_cell(Gc, "bg")   # bg click, always resolvable
                Gc, note = self.env.act(pad_sig, cellp)
                grids.append(Gc.copy())
                rewards.append(self.env.last_reward)
                if note in ("DEATH", "LEVELUP"):
                    terminal = note
                    break
        ro = Rollout(grids, terminal, rewards)
        self.cache[key] = ro
        if terminal == "LEVELUP":
            self._sync_level()        # the world advanced: prefixes and cache are stale
        return ro


def _reward_event(ro_a: Rollout, ro_b: Rollout):
    """IV-3: reward is evidence.  First aligned step where the reward channels differ
    -> ("REWARD", sign, coarse log10 bucket of |difference|)."""
    for ra, rb in zip(ro_a.rewards, ro_b.rewards):
        va, vb = (ra or 0.0), (rb or 0.0)
        if va != vb:
            diff = va - vb
            return ("REWARD", "+" if diff > 0 else "-",
                    round(math.log10(abs(diff)), 1))
    return None


def rollout_effect(ro_a: Rollout, ro_b: Rollout):
    """Effect signature of choosing a over b: terminal difference, else the counterfactual
    diff at the first diverging aligned step (plus that step index bucket); a differing
    reward stream is an event of its own, COMPOSED with the colours that moved in the
    same diff - rewards for acting on different objects are different mechanisms and
    must not share one event family (disjunctions are C2-inexpressible)."""
    rev = _reward_event(ro_a, ro_b)
    if ro_a.terminal != ro_b.terminal:
        extra = (rev,) if rev is not None else ()
        return (("TERMINAL", ro_a.terminal or "none", ro_b.terminal or "none"),) + extra
    for i in range(min(len(ro_a.grids), len(ro_b.grids))):
        d = cf_diff(ro_b.grids[i], ro_a.grids[i])     # b -> a: what a caused relative to b
        if d:
            if rev is not None:
                moved = tuple(sorted({e[0] for e in d if e[1] == "moved"}))
                rev = rev + (moved,)
            extra = (rev,) if rev is not None else ()
            return (("AT", min(i, 3)),) + d + extra
    return ((rev + ((),)),) if rev is not None else ()
