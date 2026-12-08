"""Phase CONTR: bounded contrastive affordances (docs/iv/phase-contr-prereg.md).

New iteration copy-extended from the frozen phase-ACTV agent (actv.py stays
the V8 artifact).  Adds, per the CONTR prereg: C-NEG a filtered PRE-OPTION
negative-evidence store (null visits/bumps on interesting targets, compressed
per (kind,tval,cell) x compact control context, LRU-capped); C-CON contrast
hypotheses (minimal success/failure context diff, one variable first, a pair
only without a single and with support, one active + one runner-up); C-EXP a
converse-FIRST discriminating-trial protocol (a trial exists only if the
operator was actually attempted; accept at >=1 converse-null + >=1 prospective
confirm; reject on converse-success - which also feeds succ_ctx so req()
self-cleans; target 6, hard cap 10 per candidate); C-ACT actuator discovery
for seemingly-autonomous variables (preceding-interaction attribution,
autonomy-counterexample guard, <=3 replications, promoted edges become
planner producers); C-SCHED a tiny queue (3 active, top-of-queue executes)
with impact x uncertainty / cost ranking incl. reset cost, a <=25% global
experiment-step budget and duplicate suppression; C-RESET progress holds plus
a same-candidate consecutive-reset park; C-ACCT accounting invariants
(sum(trials) <= steps asserted, no-attempt launches are never trials nor
progress, resets are never trials, a zero-action cycle watchdog) - the V8
livelock class is structurally excluded.  Wait-based routing retry for
autonomous enabling conditions (V8 gap) added as affordance exploitation.

Original ACTV layer below (ledger/scheduler parts rewritten per prereg).
Phase ACTV: active controllability (docs/iv/phase-actv-prereg.md).

Original ABST layer below that.
Phase ABST: induced control-state abstraction (docs/iv/phase-abst-prereg.md).

Representation:
  raw frames -> OCCUPANCY-MASKED per-cell "under" values -> control variables
  (masked cells with >1 value, not autonomous) + Z_avatar (the mover entity's
  colour - the mover is an entity tracked by aid-dependent displacement, its
  colour a first-class mode variable) + movable-object positions (via their
  trail cells).  Every variable transition is tagged with a boundary
  b in {action, reset, levelup} and statistics are NEVER pooled across b:
  persistence classes come from b=action only; reset restoration is its own map.

State identity = (control valuation, region of the mover under mode-conditioned
passability).  Experiments, option evidence and planning are keyed by it - never
by raw grids or mover cells.  Operator classes: touch (move into a value from a
side), visit (enter and depart; departure-revealed writes), fire (non-movement).
Options certify empirically (>=3 successes, >=80% at >=5 attempts); the planner
consumes reproducible transitions without causal explanations; unreverted
transitions are one-way edges.  One drive: expand the reliably controllable
abstract state space.  ctrl.py (phase CTRL / V6 artifact) is left untouched.
"""
from __future__ import annotations

import collections
import json
import pathlib

import numpy as np

from .twins import Done, IVEnv, MockIVEnv

UNIT = ((-1, 0), (1, 0), (0, 1), (0, -1))

CERT_MIN_SUCC = 3
CERT_MIN_RATE = 0.8
EXP_TRIES = 10
WAIT_CAP = 14
FIRE_RETRIES = 4
AUTO_RATE = 0.10
CTX_CAP = 24
STALL_RESET = 40
EXT_WAIT = 40             # confirmation wait budget for autonomous contexts
HOLD_CAP = 3              # experiment holds per episode before reset wins
VAL_MIN = 0.5             # minimum experiment value to act on / hold for
ENTRY_CAP = 60            # entry observations kept per value
NULL_SIG_CAP = 48         # C-NEG: distinct null-interaction signatures (LRU)
NULL_CTX_CAP = 8          # C-NEG: distinct contexts kept per signature (LRU)
TRIAL_TARGET = 6          # C-EXP: soft per-candidate deliberate-trial target
TRIAL_CAP = 10            # C-EXP: hard per-candidate cap -> UNKNOWN
EXP_FRAC = 0.25           # C-SCHED: global deliberate-experiment step budget
QUEUE_CAP = 3             # C-SCHED: active unresolved mechanism candidates
ACT_REP = 3               # C-ACT: max deliberate actuator replications
Z = ("Z",)                 # the avatar-mode variable key


def _move_of(Gp, G, avatar_colours):
    """Pure translations of non-avatar colours between frames (object tracking on
    RAW grids - masking hides translations when the pusher occupies the vacated
    cell).  Returns {colour: (vec, src_cells)}."""
    out = {}
    cols = set(np.unique(Gp)) | set(np.unique(G))
    for c in cols:
        c = int(c)
        if c in avatar_colours:
            continue
        a = {tuple(map(int, p)) for p in zip(*np.where(Gp == c))}
        b = {tuple(map(int, p)) for p in zip(*np.where(G == c))}
        if not a or a == b or len(a) != len(b) or (a & b):
            continue
        vecs = {(q[0] - p[0], q[1] - p[1]) for p in a for q in b}
        for v in vecs:
            if {(p[0] + v[0], p[1] + v[1]) for p in a} == b:
                out[c] = (v, a)
                break
    return out


class Opt:
    """One empirically controllable abstract transition."""

    __slots__ = ("key", "outcome", "kind", "tval", "aid", "rels", "fire_cells",
                 "attempts", "successes", "succ_ctx", "fail_ctx", "reward",
                 "levelups", "cooldown", "_rot")

    def __init__(self, key, outcome, kind, tval, aid):
        self.key = key
        self.outcome = outcome     # ("D",fs)|("MOVE",c,vec)|("Z",c0,c1)|("LEVELUP",)
        self.kind = kind           # "touch" | "visit" | "fire"
        self.tval = tval           # target value the operator addresses (or None)
        self.aid = aid             # direction aid for touch, fire aid, None for visit
        self.rels = collections.Counter()
        self.fire_cells = collections.Counter()
        self.attempts = 0
        self.successes = 0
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
        return {"outcome": repr(self.outcome), "kind": self.kind,
                "tval": self.tval, "aid": self.aid,
                "attempts": self.attempts, "successes": self.successes,
                "certified": self.certified, "reward": round(self.reward, 3),
                "levelups": self.levelups,
                "req": {str(k): v for k, v in self.req().items()}}


class ContrAgent:
    def __init__(self, env, log=print, simple=False):
        self.env = env
        self.log = log
        self.simple = simple              # C11 baseline comparator mode
        # ---- entity / modes
        self.avatar_colours = set()
        self.mover = None                 # current avatar colour (mode)
        self.mv = collections.defaultdict(
            lambda: collections.defaultdict(collections.Counter))
        self.disp_by_mode = collections.defaultdict(dict)
        self.enterable = collections.defaultdict(set)     # mode -> values entered
        self.blockedv = collections.Counter()             # (mode, value) -> blocks
        # ---- masked world model
        self.under = {}                   # cell -> last non-avatar value
        self.occupy_val = {}              # cell avatar sits on -> value at entry|None
        self.mhist = collections.defaultdict(set)         # masked value history
        self.chg = collections.Counter()
        self.far_chg = collections.Counter()
        self.chg_aids = collections.defaultdict(set)
        self.steps_seen = 0
        # ---- boundary-tagged variable statistics
        self.vstats = collections.defaultdict(
            lambda: {"act": collections.Counter(), "reset": collections.Counter(),
                     "start": collections.Counter()})
        # ---- options / experiments / drive
        self.options = {}
        self.exp_tries = collections.Counter()
        self.gexp = collections.Counter()
        self.visited_abs = set()
        self.raw_seen = set()
        self.dup_exp = 0
        self.total_exp = 0
        self.comp_log = []
        self.level_actions = []
        self.new_this_cycle = False
        self.diverged = None
        self.blocked_ticks = None
        self.level = 0
        self.G = None
        self._pre_ctx = None
        self._pre_pos = None
        self._pre_cs = None
        self._perf_opt = None
        # ---- phase ACTV state
        self.entry_obs = collections.defaultdict(list)   # value -> [(ctx, ok)]
        self.cands = {}                                  # opt_key -> ledger row
        self.exp_holds = 0
        self.deliberate = collections.Counter()          # opt_key -> trials
        self._wait_boost = False
        self._ep_seq = []
        self._prefixes = set()
        self.reexec = 0
        self.newsteps = 0
        self.exp_last = {}
        # ---- phase CONTR state
        self.nulls = collections.OrderedDict()   # sig -> {"ctxs": od, "n": int}
        self.conds = {}                          # opt_key -> ((var, val),...)
        self.resolved = {}                       # (sigrepr, var, val) -> outcome
        self.dup_suppressed = 0
        self.trial_log = []                      # (step, key, hypo, phase, ok)
        self.exp_steps = 0                       # env steps inside experiments
        self.actu = collections.defaultdict(collections.Counter)  # var -> sigs
        self.actuated = set()                    # vars with confirmed actuators
        self.actu_state = {}                     # var -> {"trials","hits","done"}
        self._pre_int = None                     # interaction sig of last step
        self._reset_cand = (None, 0)             # same-candidate reset guard
        self.wait_routes = 0                     # wait-based routing retries used
        self.accounting_violation = False

    # ================================================================ perception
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
        for c in ([self.mover] if self.mover is not None else []) \
                + sorted(self.avatar_colours):
            p = self.pos_of(c)
            if p is not None:
                if c != self.mover:
                    self.mover = c            # mode changed under us: resync
                return p
        return None

    def uval(self, cell):
        return self.under.get(cell)

    def autonomous(self, cell):
        if cell in self.actuated:      # C-ACT: confirmed actuator => controllable
            return False
        return self.far_chg[cell] >= 5 and self.chg[cell] > AUTO_RATE * self.steps_seen

    def variables(self):
        return [c for c, vs in self.mhist.items()
                if len(vs) > 1 and not self.autonomous(c)]

    def control_state(self):
        cs = {("L",): self.level}
        if self.mover is not None:
            cs[Z] = self.mover
        for c in self.variables():
            if self.under.get(c) is not None:
                cs[c] = self.under[c]
        return cs

    def cs_key(self, cs=None):
        return frozenset((self.control_state() if cs is None else cs).items())

    def context(self):
        """Req-learning snapshot: control variables (incl. autonomous ones for
        wait conditions) + mode.  No raw positions, no neighbour keys."""
        ctx = {}
        if self.mover is not None:
            ctx[Z] = self.mover
        for c, vs in self.mhist.items():
            if len(vs) > 1 and self.under.get(c) is not None:
                ctx[c] = self.under[c]
        return ctx

    def region(self):
        """Connected component id of the mover under current-mode passability."""
        p = self.mover_pos()
        if p is None:
            return 0
        ok = self.enterable[self.mover] if self.mover is not None else set()
        H, W = self.G.shape
        seen = {p}
        q = collections.deque([p])
        best = p
        while q:
            cur = q.popleft()
            best = min(best, cur)
            for dy, dx in UNIT:
                n = (cur[0] + dy, cur[1] + dx)
                if n in seen or not (0 <= n[0] < H and 0 <= n[1] < W):
                    continue
                v = self.under.get(n, int(self.G[n]))
                if v in ok or n == p:
                    seen.add(n)
                    q.append(n)
        return best

    def abs_key(self):
        return (self.cs_key(), self.region())

    # ================================================================ observation
    def _vstat(self, var, v0, v1, boundary):
        self.vstats[var]["act" if boundary == "action" else "reset"][(v0, v1)] += 1

    def _record_var(self, cell_or_z, v0, v1, boundary, kind, tval, aid, note, rew):
        """One variable transition: boundary-tagged stats + option bookkeeping."""
        self._vstat(cell_or_z, v0, v1, boundary)
        if boundary != "action":
            return
        if cell_or_z == Z:
            outcome = ("Z", v0, v1)
        else:
            outcome = ("D", frozenset({(cell_or_z, v0, v1)}))
        self._emit_option(outcome, kind, tval, aid, note, rew,
                          anchor=cell_or_z if cell_or_z != Z else None)

    def _emit_option(self, outcome, kind, tval, aid, note, rew, anchor=None):
        key = (outcome, kind, tval, aid)
        o = self.options.get(key)
        if o is None:
            o = self.options[key] = Opt(key, outcome, kind, tval, aid)
            self.new_this_cycle = True
            self.log(f"  OPTION {outcome} via {kind}({tval},a{aid})")
        o.successes += 1
        o.reward += max(0.0, rew)
        if note == "LEVELUP":
            o.levelups += 1
        if self._pre_ctx is not None and len(o.succ_ctx) < CTX_CAP:
            o.succ_ctx.append(self._pre_ctx)
        p = self._pre_pos
        if p is not None:
            if anchor is not None:
                o.rels[(p[0] - anchor[0], p[1] - anchor[1])] += 1
            else:
                o.fire_cells[p] += 1
        self._last_keys.append(key)

    def observe(self, Gp, aid, note, boundary="action"):
        """Update the masked world model and options from one transition."""
        self.steps_seen += 1
        self._last_keys = []
        G = self.G
        rew = self.env.last_reward
        rew = float(rew) if isinstance(rew, (int, float)) else 0.0
        prev_mode = self.mover
        p_pre = self._pre_pos
        d_pre = self.disp_by_mode.get(prev_mode, {}).get(aid) \
            if prev_mode is not None else None
        tgt_pre = None
        tval_pre = None
        if d_pre and p_pre is not None:
            tgt_pre = (p_pre[0] + d_pre[0], p_pre[1] + d_pre[1])
            tval_pre = self.under.get(tgt_pre)
        # C-ACT: interaction signature of this step (None = plain walking)
        self._pre_int = ("touch", tval_pre, tgt_pre) \
            if boundary == "action" and self._interesting(tgt_pre, tval_pre) \
            else None
        # raw diff
        diff = {}
        if Gp.shape == G.shape:
            ys, xs = np.where(Gp != G)
            for y, x in zip(ys.tolist(), xs.tolist()):
                diff[(y, x)] = (int(Gp[y, x]), int(G[y, x]))
        # ---- entity election votes (aid-dependent displacement, colour-agnostic)
        for ca, (a0, a1) in diff.items():
            if a0 == a1 or int((Gp == a0).sum()) != 1 or int((G == a0).sum()) != 1:
                continue
            for cb, (_b0, b1) in diff.items():
                if cb == ca or b1 != a0:
                    continue
                v = (cb[0] - ca[0], cb[1] - ca[1])
                if abs(v[0]) + abs(v[1]) == 1:
                    self.mv[a0][aid][v] += 1
        if self.mover is None:
            best = None
            for colour, per_aid in self.mv.items():
                total = sum(sum(c.values()) for c in per_aid.values())
                if total < 6:
                    continue
                modals = {c.most_common(1)[0][0] for a, c in per_aid.items()
                          if sum(c.values()) >= 2}
                if len(modals) >= 2 and (best is None or total > best[0]):
                    best = (total, colour)
            if best is not None:
                self.mover = best[1]
                self.avatar_colours.add(best[1])
        # ---- mode change: previous avatar colour gone, a fresh single-instance
        # colour stands at/adjacent to the old avatar position
        if prev_mode is not None and int((G == prev_mode).sum()) == 0 and boundary == "action":
            old_p = None
            ys, xs = np.where(Gp == prev_mode)
            if len(ys) == 1:
                old_p = (int(ys[0]), int(xs[0]))
            for cand in set(int(v) for v in np.unique(G)):
                if cand == prev_mode or int((G == cand).sum()) != 1 \
                        or int((Gp == cand).sum()) != 0:
                    continue
                cp = self.pos_of(cand)
                if old_p is None or abs(cp[0] - old_p[0]) + abs(cp[1] - old_p[1]) <= 1:
                    self.avatar_colours.add(cand)
                    self.mover = cand
                    tv = tval_pre if tval_pre is not None else self.under.get(cp)
                    self._record_var(Z, prev_mode, cand, boundary,
                                     "touch", tv, aid, note, rew)
                    break
        av = self.avatar_colours
        # ---- displacement map for the current mode
        if self.mover is not None:
            for a, cnt in self.mv[self.mover].items():
                if sum(cnt.values()) >= 2:
                    self.disp_by_mode[self.mover][a] = cnt.most_common(1)[0][0]
        # ---- object translations (raw, avatar-excluded)
        moved = _move_of(Gp, G, av)
        consumed = set()
        for c, (vec, src) in moved.items():
            if any(self.autonomous(p) for p in src) or boundary != "action":
                continue
            consumed |= src
            consumed |= {(p[0] + vec[0], p[1] + vec[1]) for p in src}
            for p in src:
                self.mhist[p] |= {c}
            self._emit_option(("MOVE", int(c), vec), "touch", int(c), aid, note,
                              rew, anchor=min(src))
        # ---- masked update + occupancy tracking
        p_now = None
        for c in ([self.mover] if self.mover else []) + sorted(av):
            q = self.pos_of(c)
            if q is not None:
                p_now = q
                break
        masked = {}
        H, W = G.shape
        for (y, x), (v0, v1) in diff.items():
            cell = (y, x)
            self.chg[cell] += 1
            self.chg_aids[cell].add(aid)
            if p_pre is not None and abs(y - p_pre[0]) + abs(x - p_pre[1]) >= 3:
                self.far_chg[cell] += 1
            if v1 in av:                       # avatar arrived: occupancy begins
                self.occupy_val[cell] = None if cell in consumed \
                    else self.under.get(cell, v0 if v0 not in av else None)
                if v0 not in av:
                    self.under.setdefault(cell, v0)
                    self.mhist[cell].add(v0)
                    if self.mover is not None and v0 is not None:
                        if v0 not in self.enterable[self.mover] \
                                or self.entry_obs.get(v0):
                            self._note_entry(v0, True)
                        self.enterable[self.mover].add(v0)
                continue
            if v0 in av:                       # avatar departed: reveal
                entry = self.occupy_val.pop(cell, None)
                old = self.under.get(cell)
                self.under[cell] = v1
                self.mhist[cell].add(v1)
                if entry is not None and v1 == entry and boundary == "action":
                    # null visit: an explicit negative trial for any visit-write
                    # option anchored on this cell (negatives are counted)
                    for oo in self.options.values():
                        if oo.kind == "visit" and oo.outcome[0] == "D" and \
                                any(c == cell and a0 == entry
                                    for c, a0, _b in oo.outcome[1]):
                            oo.note_fail(self._pre_ctx)
                    # C-NEG: retain the null even BEFORE any option exists
                    if self._interesting(cell, entry):
                        self._note_null(("visit", entry, cell))
                if entry is not None and v1 != entry and boundary == "action":
                    # departure-revealed write, attributed to the visit
                    self._record_var(cell, entry, v1, boundary, "visit",
                                     entry, None, note, rew)
                elif old is not None and old != v1 and entry is None \
                        and boundary != "action":
                    self.vstats[cell]["reset"][(old, v1)] += 1
                continue
            # ordinary (non-avatar) cell change
            old = self.under.get(cell, v0)
            self.under[cell] = v1
            self.mhist[cell] |= {v0, v1}
            # C-ACT: attribute the change to the immediately preceding
            # interaction (or None for plain walking) - autonomy included
            if boundary == "action" and len(self.mhist[cell]) > 1:
                self.actu[cell][self._pre_int] += 1
            if cell in consumed:
                # an object translation is still a cell-level variable
                # transition: keep the boundary-tagged statistics complete
                if not self.autonomous(cell):
                    self._vstat(cell, old if old is not None else v0, v1,
                                boundary)
                continue
            if self.autonomous(cell):
                continue
            masked[cell] = (old if old is not None else v0, v1)
        # fill under for never-seen cells
        for y in range(H):
            for x in range(W):
                if (y, x) not in self.under and int(G[y, x]) not in av:
                    self.under[(y, x)] = int(G[y, x])
                    self.mhist[(y, x)].add(int(G[y, x]))
        # ---- masked multi/single-cell change -> stats always, option on b=action
        if masked and boundary == "action":
            kind, tval = "fire", None
            if tgt_pre is not None and p_now == p_pre and tval_pre is not None:
                kind, tval = "touch", tval_pre   # bump-write: pressed into tgt value
            for cell, (v0, v1) in masked.items():
                self._vstat(cell, v0, v1, boundary)
            if len(masked) == 1:
                (cell, (v0, v1)), = masked.items()
                if cell_ok := True:
                    outcome = ("D", frozenset({(cell, v0, v1)}))
                    self._emit_option(outcome, kind, tval, aid, note, rew,
                                      anchor=cell)
            else:
                fs = frozenset((c, v0, v1) for c, (v0, v1) in masked.items())
                self._emit_option(("D", fs), kind, tval, aid, note, rew,
                                  anchor=min(masked))
        elif masked:
            for cell, (v0, v1) in masked.items():
                self._vstat(cell, v0, v1, boundary)
        # ---- blocked-entry evidence
        if boundary == "action" and tgt_pre is not None and p_now == p_pre \
                and self.mover is not None and tval_pre is not None:
            if tval_pre not in self.enterable[self.mover]:
                self.blockedv[(self.mover, tval_pre)] += 1
            self._note_entry(tval_pre, False)
            # C-NEG: a bump onto an interesting target that fired nothing
            if not self._last_keys and self._interesting(tgt_pre, tval_pre):
                self._note_null(("touch", tval_pre, tgt_pre))
        # ---- LEVELUP option
        if note == "LEVELUP":
            kind = "touch" if tval_pre is not None else "fire"
            self._emit_option(("LEVELUP",), kind,
                              tval_pre if kind == "touch" else None,
                              aid, note, rew)
        # ---- failure contexts for same-operator options that did not fire
        fired = set(self._last_keys)
        if boundary == "action":
            for k, o in self.options.items():
                if k in fired:
                    continue
                if o.aid == aid and self._pre_ctx is not None:
                    o.note_fail(self._pre_ctx)
        return self._last_keys

    # ================================================================ acting
    def act(self, aid):
        self._pre_ctx = self.context()
        self._pre_pos = self.mover_pos()
        Gp = self.G.copy()
        _g, note = self.env.act(("a", aid))
        self.G = self.env.grid()
        self._ep_seq.append(aid)
        if tuple(self._ep_seq) in self._prefixes:
            self.reexec += 1
        else:
            self.newsteps += 1
        boundary = "levelup" if note == "LEVELUP" else "action"
        keys = self.observe(Gp, aid, note, boundary=boundary)
        self.raw_seen.add(self.G.tobytes())
        if note == "LEVELUP":
            self.level = self.env.levels
            self.level_actions.append(self.env.actions)
            self.occupy_val.clear()
        if note == "DEATH":
            self.reset()
        return note, keys

    def reset(self):
        for j in range(1, len(self._ep_seq) + 1):
            self._prefixes.add(tuple(self._ep_seq[:j]))
        self._ep_seq = []
        self.exp_holds = 0
        Gp = self.G.copy() if self.G is not None else None
        self.env.reset()
        self.G = self.env.grid()
        av = self.avatar_colours
        # boundary-tagged restoration bookkeeping (never pooled into act stats)
        if Gp is not None and Gp.shape == self.G.shape:
            ys, xs = np.where(Gp != self.G)
            for y, x in zip(ys.tolist(), xs.tolist()):
                v0, v1 = int(Gp[y, x]), int(self.G[y, x])
                u0 = self.occupy_val.get((y, x)) if v0 in av else \
                    self.under.get((y, x), v0)
                if v1 not in av:
                    if u0 is not None and u0 not in av and u0 != v1:
                        self.vstats[(y, x)]["reset"][(u0, v1)] += 1
                    self.under[(y, x)] = v1
                    self.mhist[(y, x)].add(v1)
        prev_mode = self.mover
        self.occupy_val.clear()
        self._pre_ctx = None
        self._pre_pos = None
        # avatar mode restoration
        for c in sorted(av):
            if self.pos_of(c) is not None:
                if prev_mode is not None and c != prev_mode:
                    self.vstats[Z]["reset"][(prev_mode, c)] += 1
                self.mover = c
                break
        H, W = self.G.shape
        for y in range(H):
            for x in range(W):
                v = int(self.G[y, x])
                if v not in av:
                    self.under.setdefault((y, x), v)
                    self.mhist[(y, x)].add(v)
                    self.vstats[(y, x)]["start"][v] += 1
        if self.mover is not None:
            self.vstats[Z]["start"][self.mover] += 1

    # ================================================================ classification
    def classify(self, var):
        """Persistence class from boundary-tagged statistics ONLY."""
        st = self.vstats.get(var)
        if var != Z and isinstance(var, tuple) and len(var) == 2 \
                and self.autonomous(var):
            return "autonomous"
        if st is None or not st["act"]:
            return "static-or-reset-only"
        pairs = set(st["act"])
        if any((b, a) in pairs for (a, b) in pairs):
            return "reversible"
        restored = any((b, a) in st["reset"] or
                       (st["start"] and a in st["start"])
                       for (a, b) in pairs)
        return "persistent+reset-restored" if restored else "persistent"

    def classifications(self):
        out = {}
        for var in list(self.vstats):
            if var == Z or (isinstance(var, tuple) and len(var) == 2
                            and not isinstance(var[0], str)):
                c = self.classify(var)
                if c != "static-or-reset-only":
                    out[str(var)] = c
        return out

    # ================================================================ ACTV layer
    def _note_entry(self, value, ok):
        lst = self.entry_obs[value]
        ctx = dict(self._pre_ctx) if self._pre_ctx else {}
        if len(lst) < ENTRY_CAP:
            lst.append((ctx, ok))
        else:
            lst[(self.steps_seen + len(lst)) % ENTRY_CAP] = (ctx, ok)

    def entry_cond(self, value):
        """Adopted single-variable enabling context for entering `value`:
        >=2 successes share (k=val), >=2 failures differ on k, and in-context
        failure rate <=20%.  Recomputed from observations (self-refuting)."""
        obs = self.entry_obs.get(value)
        if not obs:
            return None
        succ = [c for c, ok in obs if ok]
        fail = [c for c, ok in obs if not ok]
        if len(succ) < 2 or len(fail) < 2:
            return None
        keys = set().union(*succ)
        best = None
        for k in keys:
            vals = {c[k] for c in succ if k in c}
            if len(vals) != 1:
                continue
            val = next(iter(vals))
            diff = sum(1 for c in fail if c.get(k) is not None and c[k] != val)
            inctx_f = sum(1 for c in fail if c.get(k) == val)
            inctx_s = sum(1 for c in succ if c.get(k) == val)
            if diff < 2 or inctx_s < 2:
                continue
            if inctx_f / max(1, inctx_f + inctx_s) > 0.2:
                continue
            if best is None or diff > best[0]:
                best = (diff, k, val)
        return (best[1], best[2]) if best else None

    def _ctx_val(self, k):
        return self.mover if k == Z else self.under.get(k)

    # ---------------------------------------------------------- CONTR layer
    def _interesting(self, cell, tval):
        """C-NEG interest filter (generic): non-background distinct target."""
        if cell is None or tval is None or tval == 0:
            return False
        border = int(self.G[0, 0]) if self.G is not None else -1
        if tval == border or tval in self.avatar_colours:
            return False
        return len(self._cells_with_under(tval)) <= 4 \
            or cell in self.vstats or bool(self.entry_obs.get(tval))

    def _note_null(self, sig):
        ctx = frozenset((self._pre_ctx or {}).items())
        d = self.nulls.get(sig)
        if d is None:
            if len(self.nulls) >= NULL_SIG_CAP:
                self.nulls.popitem(last=False)
            d = self.nulls[sig] = {"ctxs": collections.OrderedDict(), "n": 0}
        self.nulls.move_to_end(sig)
        d["n"] += 1
        if ctx in d["ctxs"]:
            d["ctxs"][ctx][0] += 1
            d["ctxs"][ctx][1] = self.steps_seen
            d["ctxs"].move_to_end(ctx)
        else:
            if len(d["ctxs"]) >= NULL_CTX_CAP:
                d["ctxs"].popitem(last=False)
            d["ctxs"][ctx] = [1, self.steps_seen]

    def _null_ctxs(self, o):
        """Failure contexts for option o: pre-option nulls with a matching
        signature + the option's own recorded failure contexts."""
        cells = {c for c, _a, _b in o.outcome[1]} if o.outcome[0] == "D" else set()
        kind = "visit" if o.kind == "visit" else "touch"
        out = []
        for sig, d in self.nulls.items():
            if sig[0] != kind or sig[1] != o.tval:
                continue
            if kind == "visit" and cells and sig[2] not in cells:
                continue
            for ctx, (_n, last) in d["ctxs"].items():
                out.append((last, dict(ctx)))
        for i, f in enumerate(o.fail_ctx):
            out.append((i, dict(f)))
        out.sort(key=lambda t: -t[0])            # most recent first
        return [f for _t, f in out[:16]]

    def _hypo2(self, o):
        """C-CON minimal-diff contrast: (hypo, hypo_f, runner, runner_f).
        hypo = ((var, succ_val),) or 2-var pair; hypo_f maps var -> fail val."""
        if not o.succ_ctx:
            return None, {}, None, {}
        S = o.succ_ctx[-1]
        fails = self._null_ctxs(o)
        if not fails:
            return None, {}, None, {}
        row = self.cands.get(o.key, {})
        dropped = row.get("dropped", set())
        singles, pairs = [], []
        for F in fails:
            D = [k for k in S if k in F and F[k] != S[k]]
            if len(D) == 1:
                k = D[0]
                hy = ((k, S[k]),)
                if hy in dropped or \
                        self.resolved.get((repr(o.key), k, S[k])) == "rejected":
                    continue
                singles.append((hy, {k: F[k]}))
            elif len(D) == 2 and not self.simple:
                k1, k2 = sorted(D, key=repr)
                hy = ((k1, S[k1]), (k2, S[k2]))
                if hy not in dropped:
                    pairs.append((hy, {k1: F[k1], k2: F[k2]}))
        if singles:
            hypo, hypo_f = singles[0]
            runner, runner_f = None, {}
            if not self.simple:
                for hy, fv in singles[1:]:
                    if hy[0][0] != hypo[0][0]:
                        runner, runner_f = hy, fv
                        break
            return hypo, hypo_f, runner, runner_f
        if pairs and (o.successes >= 2 or
                      sum(1 for h, _f in pairs if h == pairs[0][0]) >= 2):
            return pairs[0][0], pairs[0][1], None, {}
        return None, {}, None, {}

    def _impact(self, o):
        if o.levelups > 0 or o.reward > 0:
            return 3.0
        outvars = []
        if o.outcome[0] == "D":
            outvars = [c for c, _a, _b in o.outcome[1]]
        elif o.outcome[0] == "Z":
            outvars = [Z]
        referenced = False
        for other in self.options.values():
            if other is o:
                continue
            req = other.req()
            if any(v in req for v in outvars):
                referenced = True
                break
        if not referenced:
            for val in list(self.entry_obs):
                ec = self.entry_cond(val)
                if ec and any(ec[0] == v for v in outvars):
                    referenced = True
                    break
        nxt = self._predict_cs(o)
        novel = nxt is not None and (nxt, self.region()) not in self.visited_abs
        base = 2.0 if (referenced or novel) else 1.0
        if not referenced and not novel and o.levelups == 0 \
                and self.deliberate[o.key] >= 4:
            base *= 0.25                        # decoy decay
        return base

    def _row(self, k):
        return self.cands.setdefault(
            k, {"dropped": set(), "inctx_fail": 0, "sleep": 0, "state": "active",
                "conv": 0, "conf": 0, "contra": 0, "noatt": 0,
                "hypo": None, "hypo_f": {}, "runner": None, "runner_f": {}})

    def _cand_rows(self):
        rows = []
        for k, o in self.options.items():
            if o.certified or o.outcome[0] == "MOVE":
                continue
            if o.successes < 1 or o.cooldown > 0:
                continue
            row = self._row(k)
            if row["sleep"] > 0 or row["state"] != "active":
                continue
            hypo, hypo_f, runner, runner_f = self._hypo2(o)
            # duplicate suppression: an already-resolved acceptance re-adopts
            if hypo and len(hypo) == 1:
                res = self.resolved.get((repr(k), hypo[0][0], hypo[0][1]))
                if res == "accepted":
                    row["state"] = "accepted"
                    self.conds[k] = hypo
                    self.dup_suppressed += 1
                    continue
            row.update(hypo=hypo, hypo_f=hypo_f,
                       runner=runner, runner_f=runner_f)
            unc = (1.0 if hypo else 0.8) / (1.0 + row["contra"])
            waitish = False
            resetish = False
            bad = False
            for kk, vv in (hypo or ()):
                if kk != Z and isinstance(kk, tuple) and len(kk) == 2 \
                        and not isinstance(kk[0], str) and self.autonomous(kk):
                    waitish = True
                elif self._ctx_val(kk) != vv and \
                        self._producer(kk, vv) is None:
                    bad = True
                    break
            if bad:
                continue
            # reset cost: the operator's pre-value is gone until a reset
            if o.outcome[0] == "D" and not any(
                    self.under.get(c) == v0 for c, v0, _v1 in o.outcome[1]):
                resetish = True
            cost = 1.0 + (2.0 if waitish else 0.0) + (3.0 if resetish else 0.0)
            rows.append((self._impact(o) * unc / cost, k, o, row))
        rows.sort(key=lambda r: (-r[0], repr(r[1])))
        return rows[:1] if self.simple else rows[:QUEUE_CAP]

    def _establish(self, hypo, chain):
        """Bring the hypothesised context about: producers for controllable
        variables; extended wait for autonomous ones."""
        for kk, vv in hypo or ():
            if self._ctx_val(kk) == vv:
                continue
            if kk != Z and isinstance(kk, tuple) and len(kk) == 2 \
                    and not isinstance(kk[0], str) and self.autonomous(kk):
                waited = 0
                while waited < EXT_WAIT and self._ctx_val(kk) != vv:
                    r = self.wait_step(watch=kk)
                    if r is None:
                        return None
                    waited += 1
                if self._ctx_val(kk) != vv:
                    return False
                continue
            prod = self._producer(kk, vv)
            if prod is None:
                return False
            r = self.execute(prod, 1, chain)
            if r is None:
                return None
            if not r or self._ctx_val(kk) != vv:
                return False
        return True

    def _resolve(self, key, row, hypo, outcome):
        row["dropped"].add(hypo)
        if len(hypo) == 1:
            self.resolved[(repr(key), hypo[0][0], hypo[0][1])] = outcome
        row["hypo"] = None

    def _experiment_step(self):
        """C-EXP: one converse-first discriminating trial on the top candidate.
        A trial exists ONLY if the operator was actually attempted; a launch
        that never attempts is neither a trial nor progress."""
        if self.exp_steps > EXP_FRAC * max(40, self.steps_seen):
            return False                          # C-SCHED global budget
        rows = self._cand_rows()
        if not rows or rows[0][0] < VAL_MIN:
            return False
        _val, key, o, row = rows[0]
        hypo, hypo_f = row["hypo"], row["hypo_f"]
        # trial design: converse first (establish the FAILURE-side context and
        # expect null), then prospective confirm; hypothesis-free candidates
        # get plain confirm trials (unconditioned replication)
        phase = "confirm"
        target = hypo
        if hypo and row["conv"] < 1:
            phase = "converse"
            target = tuple((k, hypo_f[k]) for k, _v in hypo if k in hypo_f)
        steps0 = self.steps_seen
        att0 = o.attempts
        chain = []
        est = self._establish(target, chain)
        if est is None:
            self.exp_steps += self.steps_seen - steps0
            return True
        if est is False:
            self.exp_steps += self.steps_seen - steps0
            row["sleep"] = 6
            return False
        self._wait_boost = True
        try:
            r = self.execute(o, 0, chain)
        except Done:
            self._wait_boost = False
            if o.attempts > att0:
                self.deliberate[key] += 1
                self.trial_log.append((self.steps_seen, repr(key),
                                       repr(hypo), phase, True))
            if getattr(self, "_perf_opt", None) is o:
                chain.append(o.key)
            if chain:
                self._log_comp(chain)
            raise
        finally:
            self._wait_boost = False
        self.exp_steps += self.steps_seen - steps0
        if r and chain:
            self._log_comp(chain)
        attempted = o.attempts > att0
        if not attempted:
            # C-ACCT: no approach/fire happened - not a trial, not progress
            row["noatt"] += 1
            row["sleep"] = 30 if row["noatt"] >= 3 else 2
            return False
        row["noatt"] = 0
        self.deliberate[key] += 1
        self.trial_log.append((self.steps_seen, repr(key), repr(hypo),
                               phase, bool(r)))
        if r is None:
            return True
        if phase == "converse":
            if r:
                # out-of-context SUCCESS: contrast broken; succ_ctx already
                # gained the off-context success, so req() self-cleans
                row["contra"] += 1
                self._resolve(key, row, hypo, "rejected")
                if row["runner"] is None:
                    row["sleep"] = 4
            else:
                row["conv"] += 1
        else:
            if r:
                row["conf"] += 1
            elif hypo and all(self._ctx_val(k) == v for k, v in hypo):
                row["inctx_fail"] += 1
                if row["inctx_fail"] >= 2:
                    self._resolve(key, row, hypo, "rejected")
                    row["inctx_fail"] = 0
                    row["sleep"] = 4
            else:
                row["sleep"] = 2
        # C-EXP accept rule: >=1 clean converse-null AND >=1 prospective
        # confirm (baseline mode: converse-null alone, the original passive
        # success standing in as the confirmation)
        if hypo and row["hypo"] is not None:
            if row["conv"] >= 1 and (self.simple or row["conf"] >= 1):
                row["state"] = "accepted"
                self.conds[key] = hypo
                if len(hypo) == 1:
                    self.resolved[(repr(key), hypo[0][0], hypo[0][1])] = "accepted"
                self.log(f"  AFFORDANCE {o.outcome} under {hypo}")
        # budgets
        if self.deliberate[key] >= TRIAL_CAP and row["state"] == "active":
            row["state"] = "unknown"
        elif self.deliberate[key] >= TRIAL_TARGET and row["state"] == "active":
            row["sleep"] = max(row["sleep"], 8)
        return True

    # ---------------------------------------------------------- C-ACT actuators
    def _ctrl_relevant(self, z):
        for val in list(self.entry_obs):
            ec = self.entry_cond(val)
            if ec and ec[0] == z:
                return True
        for row in self.cands.values():
            for hy in (row.get("hypo") or ()), (row.get("runner") or ()):
                if any(k == z for k, _v in hy):
                    return True
        for o in self.options.values():
            if z in o.req():
                return True
        return self.classify(z).startswith("persistent")

    def _actuator_step(self):
        """C-ACT: one replication attempt for the best pending actuator
        candidate.  Trigger: >=80% of z's act changes share one interaction
        signature, <2 interaction-free changes (autonomy counterexample),
        z control-relevant, z still treated as autonomous."""
        if self.simple:
            return False
        if self.exp_steps > EXP_FRAC * max(40, self.steps_seen):
            return False
        for z in sorted(self.actu, key=repr):
            st = self.actu_state.setdefault(z, {"trials": 0, "hits": 0,
                                                "done": False})
            if st["done"] or z in self.actuated or not self.autonomous(z):
                continue
            c = self.actu[z]
            if c[None] >= 2:                     # T4 guard: autonomy stands
                st["done"] = True
                continue
            total = sum(c.values())
            hits = [(n, s) for s, n in c.items() if s is not None]
            if total < 2 or not hits:
                continue
            n, sig = max(hits)
            if n / total < 0.8 or not self._ctrl_relevant(z):
                continue
            if st["trials"] >= ACT_REP:
                st["done"] = True
                continue
            # replication: approach sig's cell, bump it, watch z one step
            _kind, tval, cell = sig
            if self.under.get(cell) != tval:
                continue
            goals = set()
            H, W = self.G.shape
            for a, d in self.disp().items():
                g = (cell[0] - d[0], cell[1] - d[1])
                if 0 <= g[0] < H and 0 <= g[1] < W and \
                        (self._passable(g, set()) or g == self.mover_pos()):
                    goals.add((g, a))
            if not goals:
                continue
            steps0 = self.steps_seen
            done_any = False
            for g, a in sorted(goals):
                r = self.goto({g})
                if r is None:
                    break
                if not r:
                    continue
                z0 = self._ctx_val(z)
                note, _k = self.act(a)
                done_any = True
                st["trials"] += 1
                self.deliberate[("ACTU", z)] += 1
                z1 = self._ctx_val(z)
                self.trial_log.append((self.steps_seen, repr(("ACTU", z)),
                                       repr(sig), "actuate", z1 != z0))
                if z1 != z0 and z0 is not None and z1 is not None:
                    st["hits"] += 1
                    st.setdefault("edges", []).append((z0, z1, tval, a, note))
                if st["hits"] >= 2:
                    # promote FIRST (so _prune keeps the edges), then expose
                    # each observed transition as a planner-consumable producer
                    self.actuated.add(z)
                    st["done"] = True
                    for z0e, z1e, tv, ae, ne in st.get("edges", []):
                        self._emit_option(("D", frozenset({(z, z0e, z1e)})),
                                          "touch", tv, ae, ne, 0.0, anchor=z)
                    self.log(f"  ACTUATOR {z} <- touch({tval}) confirmed")
                break
            self.exp_steps += self.steps_seen - steps0
            if done_any:
                return True
        return False

    def _worth_holding(self):
        rows = self._cand_rows()
        if rows and rows[0][0] >= VAL_MIN:
            return True
        for var, st in self.vstats.items():
            if not st["act"]:
                continue
            if self.classify(var).startswith("persistent"):
                starts = st["start"].most_common(1)
                cur = self._ctx_val(var)
                if starts and cur is not None and cur != starts[0][0]:
                    for o in self.options.values():
                        if var in o.req():
                            return True
        return False

    # ================================================================ navigation
    def _passable(self, cell, goal_cells):
        v = self.under.get(cell)
        if cell in goal_cells:
            return True
        if v is None:
            return False
        ec = self.entry_cond(v)
        if ec is not None:
            return self._ctx_val(ec[0]) == ec[1]
        return v in self.enterable[self.mover]

    def disp(self):
        return self.disp_by_mode.get(self.mover, {}) if self.mover is not None else {}

    def bfs(self, goals):
        disp = self.disp()
        if self.mover is None or not disp or not goals:
            return None
        start = self.mover_pos()
        if start is None:
            return None
        if start in goals:
            return ()
        H, W = self.G.shape
        vec2aid = {d: a for a, d in disp.items() if d != (0, 0)}
        prev = {start: None}
        q = collections.deque([start])
        while q:
            cur = q.popleft()
            for d, a in sorted(vec2aid.items()):
                nxt = (cur[0] + d[0], cur[1] + d[1])
                if nxt in prev or not (0 <= nxt[0] < H and 0 <= nxt[1] < W):
                    continue
                if not self._passable(nxt, goals):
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

    def _reachable_as(self, mode, goals):
        """Would `goals` be reachable from the current cell under `mode`'s learned
        passability?  (Pure lookup - no acting.)"""
        p = self.mover_pos()
        if p is None or not self.disp_by_mode.get(mode):
            return False
        ok = self.enterable[mode]
        H, W = self.G.shape
        seen = {p}
        q = collections.deque([p])
        while q:
            cur = q.popleft()
            if cur in goals:
                return True
            for dy, dx in UNIT:
                n = (cur[0] + dy, cur[1] + dx)
                if n in seen or not (0 <= n[0] < H and 0 <= n[1] < W):
                    continue
                v = self.under.get(n)
                if v in ok or n in goals:
                    seen.add(n)
                    q.append(n)
        return False

    def _reachable_if(self, open_value, goals):
        """Would `goals` be reachable if cells of `open_value` were passable?"""
        p = self.mover_pos()
        if p is None:
            return False
        ok = self.enterable.get(self.mover, set()) | {open_value}
        H, W = self.G.shape
        seen = {p}
        q = collections.deque([p])
        while q:
            cur = q.popleft()
            if cur in goals:
                return True
            for dy, dx in UNIT:
                n = (cur[0] + dy, cur[1] + dx)
                if n in seen or not (0 <= n[0] < H and 0 <= n[1] < W):
                    continue
                v = self.under.get(n)
                if v in ok or n in goals:
                    seen.add(n)
                    q.append(n)
        return False

    def goto_via_modes(self, goals, depth, chain):
        """goto with one mode-switch retry: if the goal is unreachable in the
        current mode but reachable in another known mode with a producer, switch
        deliberately (the mode variable gates reachability)."""
        r = self.goto(goals)
        if r is None or r:
            return r
        if depth >= 3:
            return False
        for m in sorted(self.avatar_colours):
            if m == self.mover or not self._reachable_as(m, goals):
                continue
            zprod = self._producer(Z, m)
            if zprod is None:
                continue
            rr = self.execute(zprod, depth + 1, chain)
            if rr is None:
                return None
            if rr:
                return self.goto(goals)
            break
        # condition-switch retry: an adopted enabling context, if produced,
        # would open a route (state-dependent reachability)
        for val in sorted(self.entry_obs, key=repr):
            ec = self.entry_cond(val)
            if ec is None or self._ctx_val(ec[0]) == ec[1]:
                continue
            if not self._reachable_if(val, goals):
                continue
            prod = self._producer(ec[0], ec[1])
            if prod is None:
                # CONTR: no producer, but an AUTONOMOUS condition can be
                # waited for (V8 gap: gate windows were never awaited)
                k = ec[0]
                if k != Z and isinstance(k, tuple) and len(k) == 2 \
                        and not isinstance(k[0], str) and self.autonomous(k):
                    waited = 0
                    while waited < EXT_WAIT and self._ctx_val(k) != ec[1]:
                        r2 = self.wait_step(watch=k)
                        if r2 is None:
                            return None
                        waited += 1
                    if self._ctx_val(k) == ec[1]:
                        self.wait_routes += 1
                        return self.goto(goals)
                continue
            rr = self.execute(prod, depth + 1, chain)
            if rr is None:
                return None
            if rr:
                return self.goto(goals)
            break
        return False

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
                return self.goto(goals, depth + 1)
        return self.mover_pos() in goals

    def wait_step(self, watch=None):
        p = self.mover_pos()
        disp = self.disp()
        if p is None or not disp:
            return True
        H, W = self.G.shape
        blocked, open_ = [], []
        for a, d in disp.items():
            y, x = p[0] + d[0], p[1] + d[1]
            if not (0 <= y < H and 0 <= x < W) or \
                    not self._passable((y, x), set()):
                blocked.append(a)
            else:
                open_.append((a, d))
        if blocked and self.blocked_ticks is not False:
            before = None if watch is None else self.under.get(watch)
            note, _ = self.act(blocked[0])
            if note in ("DEATH", "LEVELUP"):
                return None
            if watch is not None:
                if self.under.get(watch) != before:
                    self.blocked_ticks = True
                    return True
                self.blocked_ticks = False
            else:
                return True
        inv = {d: a for a, d in disp.items()}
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

    # ================================================================ execution
    def applicable(self, o):
        if o.outcome[0] == "D":
            return all(self.under.get(c) == v0 for c, v0, _v1 in o.outcome[1])
        if o.outcome[0] == "MOVE":
            return self.pos_of(o.outcome[1]) is not None
        if o.outcome[0] == "Z":
            return self.mover == o.outcome[1]
        return True

    def _producer(self, var, v):
        best = None
        for o in self.options.values():
            hit = (o.outcome[0] == "D" and
                   any(c == var and v1 == v for c, _v0, v1 in o.outcome[1])) or \
                  (o.outcome[0] == "Z" and var == Z and o.outcome[2] == v)
            if hit and (best is None or o.successes > best.successes):
                best = o
        return best

    def _push_route(self, colour, target):
        start = self.pos_of(colour, near=self.mover_pos())
        if start is None or self.mover is None:
            return None
        dirs = sorted({o.outcome[2] for o in self.options.values()
                       if o.outcome[0] == "MOVE" and o.outcome[1] == colour}) or \
            sorted({d for d in self.disp().values() if d != (0, 0)})
        H, W = self.G.shape

        def free(c):
            return 0 <= c[0] < H and 0 <= c[1] < W and \
                (self._passable(c, {target}) or c == self.mover_pos())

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
        route = self._push_route(colour, target)
        if route is None:
            return False
        vec2aid = {d: a for a, d in self.disp().items() if d != (0, 0)}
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
                mvd = False
                for _t in range(FIRE_RETRIES):
                    note, _ = self.act(a)
                    if note in ("DEATH", "LEVELUP"):
                        return None
                    if self.pos_of(colour, near=self.mover_pos()) != obj:
                        mvd = True
                        break
                if not mvd:
                    return False
        return True

    def _cells_with_under(self, v):
        return [c for c, u in self.under.items() if u == v]

    def execute(self, o, depth=0, chain=None):
        """Satisfy req (producers / mode chains / push routes), approach, wait for
        autonomous context, perform the operator, verify.  chain records the
        deliberate composition - including when the final fire ends the world
        (WIN raises Done inside act and must not lose the chain)."""
        top = chain is None
        if chain is None:
            chain = []
        try:
            r = self._exec1(o, depth, chain)
        except Done:
            if getattr(self, "_perf_opt", None) is o:
                chain.append(o.key)
            if top and chain:
                self._log_comp(chain)
            raise
        if top and r and chain:
            self._log_comp(chain)
        return r

    def _exec1(self, o, depth, chain):
        if depth > 3:
            return False
        req = dict(o.req())
        # C-EXP: an accepted contrast affordance is a planner prerequisite
        for kk, vv in self.conds.get(o.key, ()):
            req.setdefault(kk, vv)
        auto_req = {k: v for k, v in req.items()
                    if isinstance(k, tuple) and len(k) == 2
                    and not isinstance(k[0], str) and self.autonomous(k)}
        setl = {k: v for k, v in req.items() if k not in auto_req and k != ("L",)}
        for _pass in range(3):
            unmet = {k: v for k, v in setl.items()
                     if (self.mover if k == Z else self.under.get(k)) != v}
            if not unmet:
                break
            progressed = False
            for k, v in sorted(unmet.items(), key=repr):
                prod = self._producer(k, v)
                if prod is not None and prod is not o:
                    r = self.execute(prod, depth + 1, chain)
                    if r is None:
                        return None
                    now = self.mover if k == Z else self.under.get(k)
                    if r and now == v:
                        progressed = True
                        continue
                movable = {oo.outcome[1] for oo in self.options.values()
                           if oo.outcome[0] == "MOVE"}
                if v in movable and k != Z:
                    r = self._push_to(v, k)
                    if r is None:
                        return None
                    if r and self.under.get(k) == v:
                        progressed = True
                        continue
                now = self.mover if k == Z else self.under.get(k)
                if now != v:
                    o.cooldown = max(o.cooldown, 2)
                    return False
            if not progressed:
                break
        if any((self.mover if k == Z else self.under.get(k)) != v
               for k, v in setl.items()):
            o.cooldown = max(o.cooldown, 2)
            return False
        if not self.applicable(o):
            o.cooldown = max(o.cooldown, 2)
            return False
        # ---- approach
        goals = self._approach_goals(o)
        if goals is None:
            o.cooldown = max(o.cooldown, 2)
            return False
        if goals and self.mover_pos() not in goals:
            r = self.goto_via_modes(goals, depth, chain)
            if r is None:
                return None
            if not r:
                o.cooldown = max(o.cooldown, 2)
                return False
        # ---- wait
        waited = 0
        wait_cap = EXT_WAIT if self._wait_boost else WAIT_CAP
        while auto_req and waited < wait_cap and \
                any(self.under.get(k) != v for k, v in auto_req.items()):
            r = self.wait_step(watch=next(iter(auto_req)))
            if r is None:
                return None
            waited += 1
        if auto_req and any(self.under.get(k) != v for k, v in auto_req.items()):
            o.cooldown = max(o.cooldown, 2)
            return False
        # ---- perform
        o.attempts += 1
        ok = self._perform(o)
        if ok is None:
            return None
        if ok:
            chain.append(o.key)
            return True
        o.note_fail(self._pre_ctx)
        # C-EXP #17: contradictory evidence against an ACCEPTED affordance -
        # the fire failed although the adopted condition held - reopens it
        cond = self.conds.get(o.key)
        if cond and all(self._ctx_val(k) == v for k, v in cond):
            row = self._row(o.key)
            row["cond_fail"] = row.get("cond_fail", 0) + 1
            if row["cond_fail"] >= 2:
                del self.conds[o.key]
                row.update(state="active", hypo=None, conv=0, conf=0,
                           cond_fail=0)
                row["dropped"].add(cond)
                if len(cond) == 1:
                    self.resolved[(repr(o.key), cond[0][0], cond[0][1])] = \
                        "rejected"
        return False

    def _approach_goals(self, o):
        """Cells to stand on before performing.  None = cannot place."""
        H, W = self.G.shape
        if self.mover is None:
            return set()
        if o.kind == "visit":
            cells = [c for c in self._cells_with_under(o.tval)] \
                if o.tval is not None else []
            if o.outcome[0] == "D":
                cells = [c for c, v0, _v1 in o.outcome[1]] or cells
            return set(cells) if cells else None
        if o.kind == "touch":
            d = self.disp().get(o.aid)
            if d is None:
                return None
            goals = set()
            for c in self._cells_with_under(o.tval):
                g = (c[0] - d[0], c[1] - d[1])
                if 0 <= g[0] < H and 0 <= g[1] < W:
                    goals.add(g)
            # MOVE options: also allow pushing any instance of the colour
            if o.outcome[0] == "MOVE":
                p = self.pos_of(o.outcome[1], near=self.mover_pos())
                if p is not None:
                    g = (p[0] - d[0], p[1] - d[1])
                    goals.add(g)
            return goals or None
        # fire: recorded success positions, else anywhere
        if o.fire_cells:
            return {c for c, _n in o.fire_cells.most_common(6)}
        if o.rels:
            anch = self._anchor_now(o)
            if anch is not None:
                return {(anch[0] + r[0], anch[1] + r[1])
                        for r, _n in o.rels.most_common(6)}
        return set()

    def _anchor_now(self, o):
        if o.outcome[0] == "D":
            cells = sorted({c for c, _a, _b in o.outcome[1]})
            return cells[0] if cells else None
        if o.outcome[0] == "MOVE":
            return self.pos_of(o.outcome[1], near=self.mover_pos())
        return None

    def _perform(self, o):
        """Execute the operator once placed; verify by option key emission."""
        self._perf_opt = o
        if o.kind == "visit":
            tgt = None
            if o.outcome[0] == "D":
                for c, v0, _v1 in o.outcome[1]:
                    tgt = c
                    break
            if tgt is None:
                cells = self._cells_with_under(o.tval)
                tgt = cells[0] if cells else None
            if tgt is None:
                return False
            r = self.goto_via_modes({tgt}, 3, [])
            if r is None:
                return None
            if not r:
                return False
            # step off (any open move) and check the emitted keys
            disp = self.disp()
            for a, d in sorted(disp.items()):
                q = (self.mover_pos()[0] + d[0], self.mover_pos()[1] + d[1])
                if 0 <= q[0] < self.G.shape[0] and 0 <= q[1] < self.G.shape[1] \
                        and self._passable(q, set()):
                    note, keys = self.act(a)
                    if note in ("DEATH", "LEVELUP"):
                        return None
                    if o.key in (keys or []):
                        return True
                    return self.under.get(tgt) == self._out_v1(o, tgt)
            return False
        # touch / fire: press the aid with retries
        fires = FIRE_RETRIES
        for i in range(fires):
            note, keys = self.act(o.aid)
            if o.key in (keys or []):
                return True
            if note in ("DEATH", "LEVELUP"):
                return None
            if i + 1 < fires:
                r = self.wait_step()
                if r is None:
                    return None
        return False

    def _out_v1(self, o, cell):
        if o.outcome[0] == "D":
            for c, _v0, v1 in o.outcome[1]:
                if c == cell:
                    return v1
        return None

    def _log_comp(self, chain):
        ak = self.abs_key()
        novel = ak not in self.visited_abs
        self.visited_abs.add(ak)
        self.comp_log.append({"depth": len(chain),
                              "ops": [repr(k[0]) for k in chain],
                              "novel_state": novel})
        if len(chain) >= 2:
            self.log(f"  COMPOSITION depth {len(chain)} novel={novel}")

    # ================================================================ experiments
    def _cap(self, kind, v):
        return EXP_TRIES if self.gexp[(kind, v)] < 30 else 1

    def _exp_candidates(self, ignore_cap=False):
        out = []
        csk = self.cs_key()
        reg = self.region()
        aids = [i for i in self.env.legal_ids() if i not in (0, 6)]
        p = self.mover_pos()
        H, W = self.G.shape
        if self.mover is None or p is None:
            for a in aids:
                k = ("fire0", a, None, csk, 0)
                if ignore_cap or self.exp_tries[k] < EXP_TRIES:
                    out.append((k, None, ("fire", a)))
            return out
        disp = self.disp()
        ent = self.enterable[self.mover]
        # target values: everything that is not the single most common entered value
        vals = collections.Counter(self.under.get((y, x))
                                   for y in range(H) for x in range(W))
        floor = vals.most_common(1)[0][0]
        targets = {v for v in vals if v is not None and v != floor}
        prior = {o.tval for o in self.options.values() if o.tval is not None}
        for v in sorted(targets):
            cells = self._cells_with_under(v)
            # touch from each side
            for a in aids:
                d = disp.get(a)
                if d is None or d == (0, 0):
                    continue
                k = ("touch", a, v, csk, reg)
                if not ignore_cap and self.exp_tries[k] >= self._cap("touch", v):
                    continue
                goals = set()
                for c in cells:
                    g = (c[0] - d[0], c[1] - d[1])
                    if 0 <= g[0] < H and 0 <= g[1] < W and \
                            (self._passable(g, set()) or g == p):
                        goals.add(g)
                if goals:
                    out.append((k, goals, ("touch", a, v in prior)))
            # visit (enter + depart) when enterable or unknown
            if v in ent or self.blockedv[(self.mover, v)] < 3:
                k = ("visitx", None, v, csk, reg)
                if ignore_cap or self.exp_tries[k] < self._cap("visitx", v):
                    out.append((k, set(cells), ("visit", None, v in prior)))
        for a in aids:
            if disp.get(a):
                continue
            for v in sorted(targets):
                cells = self._cells_with_under(v)
                k = ("firet", a, v, csk, reg)
                if not ignore_cap and self.exp_tries[k] >= self._cap("firet", v):
                    continue
                goals = set()
                for c in cells:
                    for dy, dx in UNIT:
                        g = (c[0] + dy, c[1] + dx)
                        if 0 <= g[0] < H and 0 <= g[1] < W and \
                                (self._passable(g, set()) or g == p):
                            goals.add(g)
                if goals:
                    out.append((k, goals, ("fire", a, v in prior)))
            k = ("fire", a, None, csk, reg)
            if ignore_cap or self.exp_tries[k] < self._cap("fire", a):
                out.append((k, {p}, ("fire", a)))
        return out

    def run_experiment(self, key, goals, op):
        if self.exp_tries[key] > 0:
            self.dup_exp += 1
        self.total_exp += 1
        self.exp_tries[key] += 1
        self.exp_last[key] = self.steps_seen
        self.gexp[(key[0], key[2])] += 1
        kind = op[0]
        if kind == "visit":
            tgt = sorted(goals)[0] if goals else None
            if tgt is None:
                return False
            r = self.goto({tgt})
            if r is None:
                return None
            if not r:
                self.exp_tries[key] = EXP_TRIES
                return False
            # depart
            disp = self.disp()
            for a, d in sorted(disp.items()):
                q = (self.mover_pos()[0] + d[0], self.mover_pos()[1] + d[1])
                if 0 <= q[0] < self.G.shape[0] and 0 <= q[1] < self.G.shape[1] \
                        and self._passable(q, set()):
                    note, _ = self.act(a)
                    if note in ("DEATH", "LEVELUP"):
                        return None
                    return True
            return False
        aid = op[1]
        if goals is not None and self.mover is not None \
                and self.mover_pos() not in goals:
            r = self.goto(goals)
            if r is None:
                return None
            if not r:
                self.exp_tries[key] = EXP_TRIES
                return False
        note, keys = self.act(aid)
        if note in ("DEATH", "LEVELUP"):
            return None
        return bool(keys)

    # ================================================================ main loop
    def determinism_probe(self):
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
        dead = []
        for k, o in self.options.items():
            if o.outcome[0] == "MOVE":
                if o.outcome[1] in self.avatar_colours:
                    dead.append(k)
                    continue
                cells = [tuple(map(int, p)) for p in
                         zip(*np.where(self.G == o.outcome[1]))]
                if cells and all(self.autonomous(c) for c in cells):
                    dead.append(k)
            elif o.outcome[0] == "D" and \
                    any(self.autonomous(c) for c, _a, _b in o.outcome[1]):
                dead.append(k)
        for k in dead:
            del self.options[k]

    def cycle(self):
        self.new_this_cycle = False
        self._prune()
        ak = self.abs_key()
        if ak not in self.visited_abs:
            self.visited_abs.add(ak)
            self.new_this_cycle = True
        # 1. exploit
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
        for row in self.cands.values():
            if row["sleep"] > 0:
                row["sleep"] -= 1
        # 1b. active confirmation of the highest-value uncertain candidate
        if self._experiment_step():
            return True
        # 1c. actuator replication for a pending controllable-variable candidate
        if self._actuator_step():
            return True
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
        # 3. explore: nearest undertried experiment (prior colours first)
        cands = self._exp_candidates()
        if not cands:
            cands = self._exp_candidates(ignore_cap=True)
            if cands:
                k2, goals2, op2 = min(
                    cands, key=lambda c: (self.exp_last.get(c[0], 0), repr(c[0])))
                self.run_experiment(k2, goals2, op2)
                return True
        if cands:
            p = self.mover_pos()

            def cost(c):
                k, goals, op = c
                pri = 0 if (len(op) > 2 and op[2]) else 1
                if goals is None or p is None:
                    return (self.exp_tries[k], pri, 0)
                dmin = min((abs(p[0] - g[0]) + abs(p[1] - g[1])) for g in goals)
                return (self.exp_tries[k], pri, dmin)
            k, goals, op = min(cands, key=cost)
            self.run_experiment(k, goals, op)
            return True
        # 4. frontier-by-option: reach an unvisited control state deliberately
        for o in sorted(self.options.values(), key=lambda x: -x.successes):
            if not o.certified or not self.applicable(o) or o.cooldown > 0:
                continue
            nxt = self._predict_cs(o)
            if nxt is not None and (nxt, self.region()) not in self.visited_abs:
                r = self.execute(o)
                if r is None or r:
                    return True
                o.cooldown = 4
                break
        return False

    def _predict_cs(self, o):
        cs = self.control_state()
        if o.outcome[0] == "D":
            for c, _v0, v1 in o.outcome[1]:
                cs[c] = v1
        elif o.outcome[0] == "Z":
            cs[Z] = o.outcome[2]
        else:
            return None
        return frozenset(cs.items())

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
        idle = 0
        while True:
            steps0 = self.steps_seen
            progressed = self.cycle()
            # C-ACCT: a cycle that consumed no env interaction is never real
            # progress; a long zero-action run forces a reset (watchdog)
            if self.steps_seen == steps0:
                idle += 1
                if idle >= STALL_RESET:
                    progressed = False
                    stall = STALL_RESET
            else:
                idle = 0
            # C-ACCT: trial accounting invariant - halt on violation
            if sum(self.deliberate.values()) > self.steps_seen:
                self.accounting_violation = True
                raise RuntimeError("accounting violation: trials > steps")
            stall = 0 if self.new_this_cycle else stall + 1
            if not progressed or stall >= STALL_RESET:
                if self.exp_holds < HOLD_CAP and self._worth_holding():
                    self.exp_holds += 1
                    stall = 0
                    continue
                # C-RESET: park a candidate that keeps motivating resets
                rows = self._cand_rows()
                top = rows[0][1] if rows else None
                if top is not None and top == self._reset_cand[0]:
                    n = self._reset_cand[1] + 1
                    self._reset_cand = (top, n)
                    if n >= 2:
                        self._row(top)["sleep"] = 60
                        self._reset_cand = (None, 0)
                else:
                    self._reset_cand = (top, 1)
                self.reset()
                stall = 0
                idle = 0
                if not progressed and self.exp_tries and \
                        all(v >= EXP_TRIES for v in self.exp_tries.values()):
                    for k in self.exp_tries:
                        self.exp_tries[k] -= 1


def run_contr(game, budget, env=None, out=None, log=None, simple=True):
    """simple=True is the FROZEN configuration (C11 verdict: the simple
    contrast rule is enough - queue of 1, no runner-up/pairs, no C-ACT
    replication, accept on converse-null).  simple=False keeps the full
    scheduler available for the record; it is not recommended."""
    lg = log if log is not None else (lambda *a: print(*a, flush=True))
    if isinstance(env, IVEnv):
        e = env
    elif env is not None:
        e = MockIVEnv(env, budget)
    else:
        e = IVEnv(game, budget)
    ag = ContrAgent(e, log=lg, simple=simple)
    win = False
    try:
        ag.run()
    except Done as d:
        win = str(d) == "WIN"
        if win and len(ag.level_actions) < e.levels:
            ag.level_actions.append(e.actions)
    res = {
        "actions": e.actions, "levels": e.levels, "deaths": e.deaths,
        "diverged": ag.diverged, "win": win,
        "certified_n": sum(1 for o in ag.options.values() if o.certified),
        "options_n": len(ag.options),
        "levelup_options": sum(1 for o in ag.options.values() if o.levelups > 0),
        "abstract_states": len(ag.visited_abs),
        "raw_states": len(ag.raw_seen),
        "dup_exp": ag.dup_exp, "total_exp": ag.total_exp,
        "compositions": ag.comp_log[-40:],
        "max_comp_depth": max([c["depth"] for c in ag.comp_log], default=0),
        "level_actions": ag.level_actions,
        "classes": ag.classifications(),
        "reexec_frac": round(ag.reexec / max(1, ag.reexec + ag.newsteps), 3),
        "deliberate": {repr(k): v for k, v in ag.deliberate.most_common(12)},
        "entry_conds": {repr(v): repr(ag.entry_cond(v))
                        for v in list(ag.entry_obs)
                        if ag.entry_cond(v) is not None},
        "options": [o.describe() for o in
                    sorted(ag.options.values(), key=lambda o: -o.successes)[:40]],
        # ---- phase CONTR metrics
        "steps_seen": ag.steps_seen,
        "conds": {repr(k): repr(v) for k, v in ag.conds.items()},
        "actuated": [repr(z) for z in sorted(ag.actuated, key=repr)],
        "trials": len(ag.trial_log),
        "trial_log": ag.trial_log[-60:],
        "exp_steps": ag.exp_steps,
        "exp_frac": round(ag.exp_steps / max(1, ag.steps_seen), 3),
        "dup_suppressed": ag.dup_suppressed,
        "wait_routes": ag.wait_routes,
        "nulls_n": len(ag.nulls),
        "resolved": {repr(k): v for k, v in list(ag.resolved.items())[:20]},
        "cand_states": {repr(k): r["state"] for k, r in ag.cands.items()},
        "accounting_violation": ag.accounting_violation,
    }
    if out:
        pathlib.Path(out).write_text(json.dumps(res, indent=1, default=str))
    return res


# ==================================================================== V6 replay
def replay_bookkeeping(calls, grids, log=lambda *a: None):
    """Feed a recorded trace through the REPRESENTATION bookkeeping only (no
    acting): returns classifications + abstract-state count.  Used solely as the
    prereg V6 diagnostic; never for tuning."""
    class _Env:
        last_reward = None

        def legal_ids(self):
            return [1, 2, 3, 4]
    ag = ContrAgent.__new__(ContrAgent)
    ContrAgent.__init__(ag, _Env(), log=log)
    ag.G = np.asarray(grids[0], dtype=np.uint8)
    Hd, Wd = ag.G.shape
    abs_seen = set()
    for i in range(1, len(calls)):
        c = calls[i]
        G = np.asarray(grids[i], dtype=np.uint8)
        if c["op"] == "reset":
            Gp = ag.G
            ag.G = G
            av = ag.avatar_colours
            ys, xs = np.where(Gp != G)
            for y, x in zip(ys.tolist(), xs.tolist()):
                v0, v1 = int(Gp[y, x]), int(G[y, x])
                u0 = ag.occupy_val.get((y, x)) if v0 in av else \
                    ag.under.get((y, x), v0)
                if v1 not in av:
                    if u0 is not None and u0 not in av and u0 != v1:
                        ag.vstats[(y, x)]["reset"][(u0, v1)] += 1
                    ag.under[(y, x)] = v1
                    ag.mhist[(y, x)].add(v1)
            ag.occupy_val.clear()
            prev = ag.mover
            for cc in sorted(av):
                if int((G == cc).sum()) == 1:
                    if prev is not None and cc != prev:
                        ag.vstats[Z]["reset"][(prev, cc)] += 1
                    ag.mover = cc
                    break
            ag._pre_pos = None
            ag._pre_ctx = None
            continue
        Gp = ag.G
        ag._pre_ctx = ag.context()
        ag._pre_pos = ag.mover_pos()
        ag.G = G
        note = "LEVELUP" if c["levels"] > calls[i - 1]["levels"] else ""
        ag.observe(Gp, c["aid"], note, boundary="action")
        abs_seen.add(ag.abs_key())
    rows = ag._cand_rows()
    return {"classes": ag.classifications(), "abstract_states": len(abs_seen),
            "n_variables": len(ag.variables()),
            "avatar_colours": sorted(ag.avatar_colours),
            "entry_conds": {repr(v): repr(ag.entry_cond(v))
                            for v in list(ag.entry_obs)
                            if ag.entry_cond(v) is not None},
            "cand_rows": [(round(val, 2), repr(k), repr(hypo))
                          for val, k, _o, hypo, _row in rows[:8]]}
