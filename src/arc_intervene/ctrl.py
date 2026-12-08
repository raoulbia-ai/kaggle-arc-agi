"""Phase CTRL: controllability-first option graph (docs/iv/phase-ctrl-prereg.md).

Central abstraction: the EMPIRICALLY CONTROLLABLE OPTION - (normalized outcome,
action, approach offsets, learned required context, reproduction stats).  Abstract
state = valuation of discovered persistent variable cells.  One drive: expand the
controllability frontier (certify options, run undertried experiments - each
experiment key is per-valuation, so covering experiments IS covering valuations);
exploit LEVELUP/reward options by recursive requirement satisfaction (producers for
variable cells, push routes for movable colours, adjacency/wait for the rest).
Certification for planning = empirical reproduction (>=3 successes, >=80% when
attempted >=5).  No causal-context gating of execution; no twin resets in the main
loop; reset only on GAME_OVER or local-frontier stall.
"""
from __future__ import annotations

import collections
import json
import pathlib

import numpy as np

from .twins import Done, IVEnv, MockIVEnv

UNIT = ((-1, 0), (1, 0), (0, 1), (0, -1))

CERT_MIN_SUCC = 3          # reproductions for planner use
CERT_MIN_RATE = 0.8        # when attempts >= 5
EXP_TRIES = 10             # max tries per experiment key (covers hidden phases)
WAIT_CAP = 14              # context-wait steps per option execution
FIRE_RETRIES = 4           # fires per execution when no waitable req is known
AUTO_RATE = 0.10           # change-rate floor for autonomous classification
AUTO_AIDS = 3              # distinct aids seen changing the cell
CTX_CAP = 24               # stored success/failure contexts per option
STALL_RESET = 40           # cycles with nothing new -> reset


def _norm_diff(eff):
    """Normalize a step's effect diff {cell: (v0, v1)} to an outcome key.
    A clean one-vector translation of a single colour -> ("MOVE", colour, vec);
    anything else -> ("D", frozenset of (cell, v0, v1))."""
    if not eff:
        return None
    lost = collections.defaultdict(set)
    gained = collections.defaultdict(set)
    for cell, (v0, v1) in eff.items():
        lost[v0].add(cell)
        gained[v1].add(cell)
    for c, src in lost.items():
        dst = gained.get(c, set())
        if src and len(src) == len(dst) and not (src & dst) \
                and len(lost) <= 2 and len(gained) <= 2:
            for v in {(d[0] - s[0], d[1] - s[1]) for s in src for d in dst}:
                if {(s[0] + v[0], s[1] + v[1]) for s in src} == dst:
                    return ("MOVE", int(c), v)
    return ("D", frozenset((cell, int(v0), int(v1))
                           for cell, (v0, v1) in eff.items()))


class COption:
    """One empirically controllable transition."""

    __slots__ = ("key", "outcome", "aid", "rels", "attempts", "successes",
                 "succ_ctx", "fail_ctx", "reward", "levelups", "cooldown", "_rot")

    def __init__(self, key, outcome, aid):
        self.key = key
        self.outcome = outcome        # ("D", fs) | ("MOVE", c, vec) | ("LEVELUP",)
        self.aid = aid
        self.rels = collections.Counter()   # mover_pos - anchor at success
        self.attempts = 0                   # deliberate executions
        self.successes = 0                  # observed productions incl. spontaneous
        self.succ_ctx = []
        self.fail_ctx = []
        self.reward = 0.0
        self.levelups = 0
        self.cooldown = 0
        self._rot = 0

    @property
    def certified(self):
        if self.successes < CERT_MIN_SUCC:
            return False
        if self.attempts >= 5 and self.successes < CERT_MIN_RATE * self.attempts:
            return False
        return True

    @property
    def useful(self):
        return self.levelups > 0 or self.reward > 0

    def note_fail(self, ctx):
        if ctx is None:
            return
        if len(self.fail_ctx) < CTX_CAP:
            self.fail_ctx.append(ctx)
        else:
            self.fail_ctx[self._rot % CTX_CAP] = ctx
            self._rot += 1

    def req(self):
        """Cells identical across all successes that recorded them AND contradicted
        by >=1 failure: the minimal discriminating conjunction.  Missing keys (cell
        not yet known variable at snapshot time) are unknown, not mismatches."""
        if not self.succ_ctx:
            return {}
        keys = set().union(*self.succ_ctx)
        out = {}
        for k in keys:
            vals = {c[k] for c in self.succ_ctx if k in c}
            if len(vals) != 1:
                continue
            v = next(iter(vals))
            if any(f.get(k) is not None and f.get(k) != v for f in self.fail_ctx):
                out[k] = v
        return out

    def describe(self):
        return {"outcome": repr(self.outcome), "aid": self.aid,
                "attempts": self.attempts, "successes": self.successes,
                "certified": self.certified, "reward": round(self.reward, 3),
                "levelups": self.levelups,
                "req": {str(k): v for k, v in self.req().items()}}


class CtrlAgent:
    def __init__(self, env, log=print):
        self.env = env
        self.log = log
        self.mover = None
        self.disp = {}                                    # aid -> (dy,dx)
        self.mv = collections.defaultdict(
            lambda: collections.defaultdict(collections.Counter))
        self._floor_pairs = collections.Counter()
        self.walkable = set()
        self.cellvals = collections.defaultdict(set)
        self.chg = collections.Counter()
        self.chg_aids = collections.defaultdict(set)
        self.far_chg = collections.Counter()
        self.steps_seen = 0
        self.options = {}
        self.exp_tries = collections.Counter()
        self.gexp = collections.Counter()          # (kind, aid, colour) global tries
        self.visited_vals = set()
        self.new_this_cycle = False
        self.diverged = None
        self.blocked_ticks = None                          # learned: do blocked
        self.G = None                                      # moves tick the world?
        self._pre_ctx = None
        self._pre_pos = None

    # ---------------------------------------------------------------- perception
    def pos_of(self, colour, near=None):
        ys, xs = np.where(self.G == colour)
        if not len(ys):
            return None
        if near is not None and len(ys) > 1:
            d = np.abs(ys - near[0]) + np.abs(xs - near[1])
            i = int(np.argmin(d))
            return (int(ys[i]), int(xs[i]))
        return (int(ys[0]), int(xs[0]))

    def mover_pos(self):
        return self.pos_of(self.mover) if self.mover is not None else None

    def transit(self, cell):
        vs = self.cellvals[cell]
        return self.mover is not None and self.mover in vs and \
            vs <= self.walkable | {self.mover}

    def transit_tr(self, v0, v1):
        """The mover arriving from / leaving to a walkable value - pure locomotion,
        excluded from effect diffs regardless of the cell's wider history."""
        m = self.mover
        return m is not None and ((v0 == m and v1 in self.walkable) or
                                  (v1 == m and v0 in self.walkable))

    def autonomous(self, cell):
        """World-driven cells (clocks): change often AND while the mover is far away.
        A box only ever changes with the mover adjacent - it never accumulates
        far-changes, however hard we push it.  Without a mover, fall back to
        rate + many-distinct-aids."""
        if self.far_chg[cell] >= 5 and self.chg[cell] > AUTO_RATE * self.steps_seen:
            return True
        if self.mover is None:
            return self.steps_seen >= 12 \
                and self.chg[cell] > AUTO_RATE * self.steps_seen \
                and len(self.chg_aids[cell]) >= AUTO_AIDS
        return False

    def informative(self, cell):
        """Cell shows >1 distinct non-mover value: it carries dynamics beyond the
        mover passing through (standability does not disqualify it)."""
        vs = self.cellvals[cell]
        return len(vs - {self.mover}) > 1 if self.mover is not None else len(vs) > 1

    def variables(self):
        return [c for c in self.cellvals
                if self.informative(c) and not self.autonomous(c)]

    def val_key(self):
        return frozenset((c, int(self.G[c])) for c in self.variables())

    def context(self):
        """Snapshot for req learning: every multi-value non-transit cell (incl.
        autonomous) + mover 4-neighbour colours."""
        ctx = {c: int(self.G[c]) for c in self.cellvals if self.informative(c)}
        p = self.mover_pos()
        if p is not None:
            H, W = self.G.shape
            for i, (dy, dx) in enumerate(UNIT):
                y, x = p[0] + dy, p[1] + dx
                ctx[("n", i)] = int(self.G[y, x]) if 0 <= y < H and 0 <= x < W else -1
        return ctx

    # ---------------------------------------------------------------- observation
    def observe(self, Gp, aid, note):
        self.steps_seen += 1
        G = self.G
        diff = {}
        if Gp.shape == G.shape:
            ys, xs = np.where(Gp != G)
            for y, x in zip(ys.tolist(), xs.tolist()):
                diff[(y, x)] = (int(Gp[y, x]), int(G[y, x]))
        for cell, (v0, v1) in diff.items():
            self.chg[cell] += 1
            self.chg_aids[cell].add(aid)
            self.cellvals[cell] |= {v0, v1}
            if self._pre_pos is not None and \
                    abs(cell[0] - self._pre_pos[0]) + \
                    abs(cell[1] - self._pre_pos[1]) >= 3:
                self.far_chg[cell] += 1
        for y in range(G.shape[0]):
            for x in range(G.shape[1]):
                self.cellvals[(y, x)].add(int(G[y, x]))
        # mover inference: a single-instance colour translating one unit cell; other
        # cells may co-change in the same step (clocks tick with movement).  The
        # CONTROLLABLE mover shows aid-DEPENDENT displacement - an autonomous marker
        # slides the same way whatever we press, and is disqualified by that.
        for ca, (a0, a1) in diff.items():
            if a0 == a1 or int((Gp == a0).sum()) != 1 or int((G == a0).sum()) != 1:
                continue
            for cb, (_b0, b1) in diff.items():
                if cb == ca or b1 != a0:
                    continue
                v = (cb[0] - ca[0], cb[1] - ca[1])
                if abs(v[0]) + abs(v[1]) != 1:
                    continue
                self.mv[a0][aid][v] += 1
                self._floor_pairs[(a0, a1)] += 1
        if self.mover is None:
            best = None
            for colour, per_aid in self.mv.items():
                total = sum(sum(c.values()) for c in per_aid.values())
                if total < 6:
                    continue
                modals = {c.most_common(1)[0][0] for a, c in per_aid.items()
                          if sum(c.values()) >= 2}
                if len(modals) < 2:
                    continue                      # same vector whatever we press
                if best is None or total > best[0]:
                    best = (total, colour)
            if best is not None:
                self.mover = best[1]
        if self.mover is not None:
            self.walkable = {f for (m, f), n in self._floor_pairs.items()
                             if m == self.mover}
            self.disp = {a: c.most_common(1)[0][0]
                         for a, c in self.mv[self.mover].items()
                         if sum(c.values()) >= 2}
        # option bookkeeping
        eff = {c: (v0, v1) for c, (v0, v1) in diff.items()
               if not self.transit_tr(v0, v1) and not self.autonomous(c)}
        rew = self.env.last_reward
        rew = float(rew) if isinstance(rew, (int, float)) else 0.0
        if note == "LEVELUP":
            key = (("LEVELUP",), aid)
            outcome = ("LEVELUP",)
        else:
            nd = _norm_diff(eff)
            key = (nd, aid) if nd is not None else None
            outcome = nd
        if key is None:
            for o in self.options.values():
                if o.aid == aid:
                    o.note_fail(self._pre_ctx)
            return None
        o = self.options.get(key)
        if o is None:
            o = self.options[key] = COption(key, outcome, aid)
            self.new_this_cycle = True
            self.log(f"  OPTION {outcome} via a{aid}")
        o.successes += 1
        o.reward += max(0.0, rew)
        if note == "LEVELUP":
            o.levelups += 1
        if self._pre_ctx is not None and len(o.succ_ctx) < CTX_CAP:
            o.succ_ctx.append(self._pre_ctx)
        for oth in self.options.values():
            if oth.aid == aid and oth is not o:
                oth.note_fail(self._pre_ctx)
        anchor = self._anchor_on(o, Gp)
        if self._pre_pos is not None and anchor is not None:
            o.rels[(self._pre_pos[0] - anchor[0], self._pre_pos[1] - anchor[1])] += 1
        return key

    def _anchor_on(self, o, Gp):
        if o.outcome[0] == "D":
            cells = sorted({cell for cell, _a, _b in o.outcome[1]})
            return cells[0] if cells else None
        if o.outcome[0] == "MOVE":
            ys, xs = np.where(Gp == o.outcome[1])
            if len(ys):
                p = self._pre_pos
                if p is not None and len(ys) > 1:
                    d = np.abs(ys - p[0]) + np.abs(xs - p[1])
                    i = int(np.argmin(d))
                    return (int(ys[i]), int(xs[i]))
                return (int(ys[0]), int(xs[0]))
        return None

    # ---------------------------------------------------------------- acting
    def act(self, aid):
        self._pre_ctx = self.context()
        self._pre_pos = self.mover_pos()
        Gp = self.G.copy()
        _g, note = self.env.act(("a", aid))
        self.G = self.env.grid()
        key = self.observe(Gp, aid, note)
        if note == "DEATH":
            self.reset()
        return note, key

    def reset(self):
        self.env.reset()
        self.G = self.env.grid()
        self._pre_ctx = None
        self._pre_pos = None
        for y in range(self.G.shape[0]):
            for x in range(self.G.shape[1]):
                self.cellvals[(y, x)].add(int(self.G[y, x]))

    # ---------------------------------------------------------------- navigation
    def bfs(self, goals):
        if self.mover is None or not self.disp or not goals:
            return None
        start = self.mover_pos()
        if start is None:
            return None
        if start in goals:
            return ()
        H, W = self.G.shape
        vec2aid = {d: a for a, d in self.disp.items() if d != (0, 0)}
        prev = {start: None}
        q = collections.deque([start])
        while q:
            cur = q.popleft()
            for d, a in sorted(vec2aid.items()):
                nxt = (cur[0] + d[0], cur[1] + d[1])
                if nxt in prev or not (0 <= nxt[0] < H and 0 <= nxt[1] < W):
                    continue
                if int(self.G[nxt]) not in self.walkable:
                    continue
                prev[nxt] = (cur, a)
                if nxt in goals:
                    seq = []
                    p = nxt
                    while prev[p] is not None:
                        p, a2 = prev[p]
                        seq.append(a2)
                    return tuple(reversed(seq))
                q.append(nxt)
        return None

    def goto(self, goals, depth=0):
        seq = self.bfs(goals)
        if seq is None:
            return False
        for a in seq:
            p0 = self.mover_pos()
            note, _ = self.act(a)
            if note in ("DEATH", "LEVELUP"):
                return None
            if self.mover_pos() == p0 and depth < 2:
                return self.goto(goals, depth + 1)     # replan on unexpected block
        return self.mover_pos() in goals

    def wait_step(self, watch=None):
        """One in-place world tick.  Learns whether blocked moves tick; falls back to
        an out-and-back pair.  Returns None on world event, else True."""
        p = self.mover_pos()
        if p is None or not self.disp:
            return True                                 # no mover: nothing to do
        H, W = self.G.shape
        blocked, open_ = [], []
        for a, d in self.disp.items():
            y, x = p[0] + d[0], p[1] + d[1]
            if not (0 <= y < H and 0 <= x < W) or int(self.G[y, x]) not in self.walkable:
                blocked.append(a)
            else:
                open_.append((a, d))
        if blocked and self.blocked_ticks is not False:
            before = None if watch is None else int(self.G[watch])
            note, _ = self.act(blocked[0])
            if note in ("DEATH", "LEVELUP"):
                return None
            if watch is not None:
                if int(self.G[watch]) != before:
                    self.blocked_ticks = True
                    return True
                self.blocked_ticks = False              # no tick: use pairs from now
            else:
                return True
        inv = {d: a for a, d in self.disp.items()}
        for a, d in open_:
            opp = inv.get((-d[0], -d[1]))
            if opp is None:
                continue
            for aa in (a, opp):
                note, _ = self.act(aa)
                if note in ("DEATH", "LEVELUP"):
                    return None
            return True
        return True

    # ---------------------------------------------------------------- execution
    def applicable(self, o):
        """Outcome preconditions hold in the current grid (from-values present)."""
        if o.outcome[0] == "D":
            return all(int(self.G[c]) == v0 for c, v0, _v1 in o.outcome[1])
        if o.outcome[0] == "MOVE":
            return self.pos_of(o.outcome[1]) is not None
        return True

    def _producer(self, cell, v):
        best = None
        for o in self.options.values():
            if o.outcome[0] == "D" and \
                    any(c == cell and v1 == v for c, _v0, v1 in o.outcome[1]):
                if best is None or o.successes > best.successes:
                    best = o
        return best

    def _push_route(self, colour, target):
        """BFS over positions of a movable colour; returns [(vec, n), ...] or None."""
        start = self.pos_of(colour, near=self.mover_pos())
        if start is None or self.mover is None:
            return None
        dirs = sorted({o.outcome[2] for o in self.options.values()
                       if o.outcome[0] == "MOVE" and o.outcome[1] == colour})
        if not dirs:
            dirs = sorted({d for d in self.disp.values() if d != (0, 0)})
        H, W = self.G.shape

        def free(c):
            return 0 <= c[0] < H and 0 <= c[1] < W and \
                (int(self.G[c]) in self.walkable or c == target
                 or c == self.mover_pos())

        prev = {start: None}
        q = collections.deque([start])
        while q:
            cur = q.popleft()
            for d in dirs:
                dest = (cur[0] + d[0], cur[1] + d[1])
                behind = (cur[0] - d[0], cur[1] - d[1])
                if dest in prev or not free(dest) or not free(behind):
                    continue
                prev[dest] = (cur, d)
                if dest == target:
                    segs = []
                    p = dest
                    while prev[p] is not None:
                        p, d2 = prev[p]
                        if segs and segs[-1][0] == d2:
                            segs[-1] = (d2, segs[-1][1] + 1)
                        else:
                            segs.append((d2, 1))
                    return list(reversed(segs))
                q.append(dest)
        return None

    def _push_to(self, colour, target):
        """Execute a push route: for each unit push, stand behind the object and
        fire the movement action (with retries for hidden windows)."""
        route = self._push_route(colour, target)
        if route is None:
            return False
        vec2aid = {d: a for a, d in self.disp.items() if d != (0, 0)}
        for d, n in route:
            a = vec2aid.get(d)
            if a is None:
                return False
            for _ in range(n):
                obj = self.pos_of(colour, near=self.mover_pos())
                if obj is None:
                    return False
                behind = (obj[0] - d[0], obj[1] - d[1])
                r = self.goto({behind})
                if r is None:
                    return None
                if not r:
                    return False
                moved = False
                for _t in range(FIRE_RETRIES):
                    note, _ = self.act(a)
                    if note in ("DEATH", "LEVELUP"):
                        return None
                    if self.pos_of(colour, near=self.mover_pos()) != obj:
                        moved = True
                        break
                if not moved:
                    return False
        return True

    def execute(self, o, depth=0):
        """Deliberate execution: satisfy requirements (recursively), approach, wait
        for autonomous context, fire with retries, verify."""
        if depth > 3:
            return False
        req = o.req()
        cell_req = {c: v for c, v in req.items()
                    if isinstance(c, tuple) and len(c) == 2
                    and not isinstance(c[0], str)}
        n_req = {c: v for c, v in req.items()
                 if isinstance(c, tuple) and len(c) == 2 and c[0] == "n" and v >= 0}
        auto_req = {c: v for c, v in cell_req.items() if self.autonomous(c)}
        setl_req = {c: v for c, v in cell_req.items() if not self.autonomous(c)}
        # settle non-autonomous requirements (multi-pass: producers may disturb)
        for _pass in range(3):
            unmet = {c: v for c, v in setl_req.items() if int(self.G[c]) != v}
            if not unmet:
                break
            progressed = False
            for cell, v in sorted(unmet.items(), key=repr):
                prod = self._producer(cell, v)
                if prod is not None and prod is not o:
                    r = self.execute(prod, depth + 1)
                    if r is None:
                        return None
                    if r and int(self.G[cell]) == v:
                        progressed = True
                        continue
                movable = {oo.outcome[1] for oo in self.options.values()
                           if oo.outcome[0] == "MOVE"}
                if v in movable:
                    r = self._push_to(v, cell)
                    if r is None:
                        return None
                    if r and int(self.G[cell]) == v:
                        progressed = True
                        continue
                if int(self.G[cell]) != v:
                    o.cooldown = max(o.cooldown, 2)
                    return False
            if not progressed:
                break
        if any(int(self.G[c]) != v for c, v in setl_req.items()):
            o.cooldown = max(o.cooldown, 2)
            return False
        if not self.applicable(o):
            o.cooldown = max(o.cooldown, 2)
            return False
        # approach: recorded rels around the anchor; else neighbour requirements
        if self.mover is not None:
            goals = set()
            anchor = self._anchor_now(o)
            if anchor is not None and o.rels:
                H, W = self.G.shape
                for rel, _n in o.rels.most_common():
                    cand = (anchor[0] + rel[0], anchor[1] + rel[1])
                    if 0 <= cand[0] < H and 0 <= cand[1] < W:
                        goals.add(cand)
            elif n_req:
                goals = self._n_req_cells(n_req)
            if goals and self.mover_pos() not in goals:
                r = self.goto(goals)
                if r is None:
                    return None
                if not r:
                    o.cooldown = max(o.cooldown, 2)
                    return False
        # wait for autonomous context
        waited = 0
        while auto_req and waited < WAIT_CAP and \
                any(int(self.G[c]) != v for c, v in auto_req.items()):
            r = self.wait_step(watch=next(iter(auto_req)))
            if r is None:
                return None
            waited += 1
        if auto_req and any(int(self.G[c]) != v for c, v in auto_req.items()):
            o.cooldown = max(o.cooldown, 2)
            return False
        # fire (attempts count actual fires only - the certification statistic)
        o.attempts += 1
        fires = 1 if auto_req else FIRE_RETRIES
        for i in range(fires):
            note, key = self.act(o.aid)
            if key == o.key:
                return True
            if note in ("DEATH", "LEVELUP"):
                return None
            if i + 1 < fires:
                r = self.wait_step()
                if r is None:
                    return None
        return False

    def _anchor_now(self, o):
        if o.outcome[0] == "D":
            cells = sorted({cell for cell, _a, _b in o.outcome[1]})
            return cells[0] if cells else None
        if o.outcome[0] == "MOVE":
            return self.pos_of(o.outcome[1], near=self.mover_pos())
        return None

    def _n_req_cells(self, n_req):
        H, W = self.G.shape
        goals = set()
        for y in range(H):
            for x in range(W):
                if int(self.G[y, x]) not in self.walkable and \
                        (y, x) != self.mover_pos():
                    continue
                ok = True
                for (_n, i), v in n_req.items():
                    dy, dx = UNIT[i]
                    yy, xx = y + dy, x + dx
                    got = int(self.G[yy, xx]) if 0 <= yy < H and 0 <= xx < W else -1
                    if got != v:
                        ok = False
                        break
                if ok:
                    goals.add((y, x))
        return goals

    # ---------------------------------------------------------------- experiments
    def _cap(self, kind, a, c):
        """Per-valuation try budget: thorough while the (kind, aid, colour) probe is
        globally novel (hidden phases need repeats), a single deterministic try per
        NEW valuation once it is well-probed - else moving-variable games explode."""
        return EXP_TRIES if self.gexp[(kind, a, c)] < 30 else 1

    def _exp_candidates(self):
        out = []
        vk = self.val_key()
        aids = [i for i in self.env.legal_ids() if i not in (0, 6)]
        p = self.mover_pos()
        H, W = self.G.shape
        if self.mover is None or p is None:
            for a in aids:
                k = ("fire0", a, vk)
                if self.exp_tries[k] < EXP_TRIES:
                    out.append((k, None, a))
            return out
        targets = collections.defaultdict(list)
        for y in range(H):
            for x in range(W):
                c = int(self.G[y, x])
                if c not in self.walkable and c != self.mover:
                    targets[c].append((y, x))
        for a in aids:
            d = self.disp.get(a)
            if d and d != (0, 0):
                for c, cells in targets.items():
                    k = ("bump", a, c, vk)
                    if self.exp_tries[k] >= self._cap("bump", a, c):
                        continue
                    goals = set()
                    for (y, x) in cells:
                        g = (y - d[0], x - d[1])
                        if 0 <= g[0] < H and 0 <= g[1] < W and \
                                (int(self.G[g]) in self.walkable or g == p):
                            goals.add(g)
                    if goals:
                        out.append((k, goals, a))
            else:
                for c, cells in targets.items():
                    k = ("fire", a, c, vk)
                    if self.exp_tries[k] >= self._cap("fire", a, c):
                        continue
                    goals = set()
                    for (y, x) in cells:
                        for dy, dx in UNIT:
                            g = (y + dy, x + dx)
                            if 0 <= g[0] < H and 0 <= g[1] < W and \
                                    (int(self.G[g]) in self.walkable or g == p):
                                goals.add(g)
                    if goals:
                        out.append((k, goals, a))
                k = ("fire_any", a, vk)
                if self.exp_tries[k] < self._cap("fire_any", a, None):
                    out.append((k, {p}, a))
        return out

    def run_experiment(self, key, goals, aid):
        self.exp_tries[key] += 1
        self.gexp[(key[0], aid, key[2] if len(key) > 3 else None)] += 1
        if goals is not None and self.mover is not None \
                and self.mover_pos() not in goals:
            r = self.goto(goals)
            if r is None:
                return None
            if not r:
                self.exp_tries[key] = EXP_TRIES     # unreachable here: stop for now
                return False
        note, k = self.act(aid)
        if note in ("DEATH", "LEVELUP"):
            return None
        return k is not None

    # ---------------------------------------------------------------- main loop
    def determinism_probe(self):
        """RESET+replay byte-comparison on a short terminal-free prefix.  A prefix
        that levels up or dies is truncated and re-recorded (level state persists
        across reset, so frames across a terminal are not comparable)."""
        self.reset()
        aids = [i for i in self.env.legal_ids() if i not in (0, 6)] or [1]
        seq = [aids[i % len(aids)] for i in range(8)]
        for _try in range(4):
            self.reset()
            rec = []
            cut = None
            for i, a in enumerate(seq):
                note, _ = self.act(a)
                if note in ("DEATH", "LEVELUP"):
                    cut = i
                    break
                rec.append(self.G.tobytes())
            if cut is not None:
                seq = seq[:cut]
                continue
            self.reset()
            for i, a in enumerate(seq):
                _note, _ = self.act(a)
                if self.G.tobytes() != rec[i]:
                    self.diverged = f"determinism probe step {i}"
                    return False
            return True
        return True

    def _prune(self):
        """Drop options invalidated by later perception: mover/floor pseudo-moves and
        diffs on cells reclassified as transit or autonomous."""
        dead = []
        for k, o in self.options.items():
            if o.outcome[0] == "MOVE" and \
                    (o.outcome[1] == self.mover or o.outcome[1] in self.walkable):
                dead.append(k)
            elif o.outcome[0] == "D" and \
                    any(self.transit_tr(v0, v1) or self.autonomous(c)
                        for c, v0, v1 in o.outcome[1]):
                dead.append(k)
        for k in dead:
            del self.options[k]

    def cycle(self):
        self.new_this_cycle = False
        self._prune()
        vk = self.val_key()
        if vk not in self.visited_vals:
            self.visited_vals.add(vk)
            self.new_this_cycle = True
        # 1. exploit: LEVELUP options first, then only near-best AVERAGE-reward
        # options (total-reward ranking lets a hundred +0.05 pushes outrank one
        # +1.0 lock and spins the exploit drive on penny transitions)
        useful = [o for o in self.options.values() if o.useful and o.cooldown == 0]
        if useful:
            def avgr(o):
                return o.reward / max(1, o.successes)
            best = max(avgr(o) for o in useful)
            lev = [o for o in useful if o.levelups > 0]
            cand = lev or [o for o in useful if avgr(o) >= 0.5 * best]
            cand.sort(key=lambda o: (-o.levelups, -avgr(o), -o.successes))
            o = cand[0]
            r = self.execute(o)
            if r is None or r:
                return True
            o.cooldown = 6
        for o in self.options.values():
            if o.cooldown > 0:
                o.cooldown -= 1
        # 2. certify
        for o in sorted(self.options.values(),
                        key=lambda x: (x.attempts, -x.successes, repr(x.key))):
            if o.certified or o.attempts >= 8 or o.outcome[0] == "LEVELUP" \
                    or o.cooldown > 0:
                continue
            r = self.execute(o)
            if r is None or r:
                return True
            o.cooldown = 4
            break
        # 3. explore
        cands = self._exp_candidates()
        if cands:
            p = self.mover_pos()

            def cost(c):
                k, goals, _a = c
                if goals is None or p is None:
                    return (self.exp_tries[k], 0)
                dmin = min((abs(p[0] - g[0]) + abs(p[1] - g[1])) for g in goals)
                return (self.exp_tries[k], dmin)
            k, goals, a = min(cands, key=cost)
            self.run_experiment(k, goals, a)
            return True
        return False

    def run(self):
        if not self.determinism_probe():
            self.log(f"  DIVERGED: {self.diverged}")
            return
        self.reset()
        aids = [i for i in self.env.legal_ids() if i not in (0, 6)]
        for _rep in range(4):
            for a in aids:
                self.act(a)
        stall = 0
        while True:
            progressed = self.cycle()
            stall = 0 if self.new_this_cycle else stall + 1
            if not progressed or stall >= STALL_RESET:
                self.reset()
                stall = 0
                if not progressed and self.exp_tries and \
                        all(v >= EXP_TRIES for v in self.exp_tries.values()):
                    for k in self.exp_tries:            # frontier exhausted: decay
                        self.exp_tries[k] -= 1          # so probing continues slowly


def run_ctrl(game, budget, env=None, out=None, log=None):
    lg = log if log is not None else (lambda *a: print(*a, flush=True))
    if isinstance(env, IVEnv):
        e = env
    elif env is not None:
        e = MockIVEnv(env, budget)
    else:
        e = IVEnv(game, budget)
    ag = CtrlAgent(e, log=lg)
    win = False
    try:
        ag.run()
    except Done as d:
        win = str(d) == "WIN"
    res = {
        "actions": e.actions, "levels": e.levels, "deaths": e.deaths,
        "diverged": ag.diverged, "win": win,
        "certified_n": sum(1 for o in ag.options.values() if o.certified),
        "options_n": len(ag.options),
        "levelup_options": sum(1 for o in ag.options.values() if o.levelups > 0),
        "valuations_visited": len(ag.visited_vals),
        "options": [o.describe() for o in
                    sorted(ag.options.values(), key=lambda o: -o.successes)[:40]],
    }
    if out:
        pathlib.Path(out).write_text(json.dumps(res, indent=1, default=str))
    return res
