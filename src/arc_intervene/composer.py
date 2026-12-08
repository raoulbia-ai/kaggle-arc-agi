"""IV-4 two-ledger composition layer (docs/iv/iv4-spec-prereg.md).

CONTROLLABLE OPTIONS are the second ledger: state transitions the agent can reproduce
on demand in REAL trajectories (>=5 attempts, >=80% success, outcome verified per
execution), regardless of whether their full condition passed the epistemic bar.  They
are plan-bearing only - never report-bearing - and close the twin methodology's
common-mode blind spot (an effect the control also triggers cancels from every pair
diff; real executions count it).

The COMPOSITION DRIVE greedily stacks distinct executable options within ONE trajectory
(reset forbidden while an unexecuted executable option remains), verifying each option's
transition signature, preferring composite end-states never visited.  A solo
reproduction trial is a composition of length 1.  Context timing uses DRIVER PROBES
(does the pad tick the volatile features? does movement?) - observed, never assumed;
no residue arithmetic, no period constants.
"""
from __future__ import annotations

import collections

import numpy as np

from .twins import bg_colour, click_sig_cell
from .operators import features, rule_predict_side
from .transport import mover_colour, move_ops, bfs_steps, mover_pos, adjacent_cells

MIN_TRIALS = 5
MIN_SUCCESS = 0.8
DEPTH_CAP = 4
ATTEMPT_CAP = 12          # composition runs per level
SEEK_CAP = 16             # signature-seeking steps per option execution
CTX_TEMPLATES = 6


class Option:
    """One reproducible-transition candidate: (action, persistent event)."""

    __slots__ = ("sig", "event", "templates", "sep", "attempts", "successes",
                 "sleeping", "ctx_keys")

    def __init__(self, sig, event):
        self.sig = sig
        self.event = event
        self.templates = []          # feature dicts of states where the event occurred
        self.sep = None              # adopted rule conjunction, if the family has one
        self.attempts = 0
        self.successes = 0
        self.sleeping = 0            # skip this many future runs after failures
        self.ctx_keys = []           # discriminative keys: mover-adjacency + display

    @property
    def controllable(self):
        return self.attempts >= MIN_TRIALS and \
            self.successes / max(1, self.attempts) >= MIN_SUCCESS

    def describe(self):
        return {"sig": list(self.sig), "event": [str(x) for x in self.event],
                "attempts": self.attempts, "successes": self.successes,
                "controllable": self.controllable,
                "sep": [list(a) for a in self.sep] if self.sep else None}


def persistent_event(ev, mover):
    """Persistent-transition events: appearance/vanish/size of NON-mover colours.
    Mover motion, rewards, terminals and AT markers are not state to accumulate."""
    return (len(ev) == 3 and ev[1] in ("appeared", "vanished", "size")
            and isinstance(ev[0], int) and ev[0] != mover)


def _volatile_colours(ag):
    """Colours whose presence/count varies across a large share of pool states without
    per-event attribution (lamp/display-like) - their appear/vanish events are display
    dynamics, not accumulable state."""
    pools = list(ag.pool.values())
    if len(pools) < 8:
        return set()
    out = set()
    cols = {int(k[2:]) for f in pools for k in f if k.startswith("px") and k[2:].isdigit()}
    for c in cols:
        vals = [f.get(f"px{c}", 0) for f in pools]
        if len(set(vals)) > 1 and sum(1 for v in vals if v != vals[0]) > 0.3 * len(vals):
            out.add(c)
    return out


def induce_options(ag, mover):
    """Registry update.  Sources: the PAD family's derived events (true verb
    attribution) and DIRECT non-mirrored events.  Excluded: events on volatile
    (display-like) colours; mirror copies (inverse present in the pad view) - executing
    a mirrored event's action does nothing, the pad causes it."""
    from .operators import invert_event
    reg = ag.options
    volatile = _volatile_colours(ag)
    padfam = ag.fams.get(ag.pad)
    pad_events = set(padfam.events) if padfam else set()
    for sig, fam in ag.fams.items():
        for ev, ef in fam.events.items():
            if not persistent_event(ev, mover) or ev[0] in volatile:
                continue
            if sig != ag.pad and invert_event(ev) in pad_events:
                continue                     # mirror copy: pad owns this mechanism
            pos = [f for k, (f, p) in ef.obs.items() if p]
            if len(pos) < 2:
                continue
            key = (sig, ev)
            if key not in reg:
                reg[key] = Option(sig, ev)
            o = reg[key]
            o.templates = pos[-CTX_TEMPLATES:]
            if ef.rule and ef.rule[0] in ("cond", "sound"):
                o.sep = ef.rule[1]
            # the context that matters: adjacency of the mover to the EVENT's colours,
            # and what the display shows (volatile-colour features) - nothing else
            keys = set()
            evcols = {ev[0]}
            for t in o.templates:
                for c in evcols:
                    k = f"d{min(mover, c)}_{max(mover, c)}"
                    if k in t:
                        keys.add(k)
                for k in t:
                    if k[:2] == "px" and k[2:].isdigit() and int(k[2:]) in volatile:
                        keys.add(k)
            o.ctx_keys = sorted(keys)
    return reg


def probe_drivers(ag, ops):
    """Observed, per level: does the pad tick the volatile features?  Does successful
    movement?  ~4 real actions; no assumptions, no periods."""
    if getattr(ag, "_drivers", None) is not None and ag._drivers[0] == ag.level_at:
        return ag._drivers[1]
    env = ag.env
    res = {"pad": False, "move": False}
    try:
        G0 = env.reset()
        f0 = features(G0, ())
        cell = None
        if ag.pad and ag.pad[0] == "c":
            cell = click_sig_cell(G0, ag.pad[1])
        G1, _ = env.act(ag.pad, cell)
        f1 = features(G1, ())
        res["pad"] = _volatile_changed(f0, f1)
        if ops:
            sig0 = sorted(ops, key=repr)[0]
            G2, _ = env.act(sig0, None)
            f2 = features(G2, ())
            res["move"] = _volatile_changed(f1, f2)
    except Exception:
        pass
    ag._drivers = (ag.level_at, res)
    return res


def _volatile_changed(f0, f1):
    keys = set(f0) | set(f1)
    return any(f0.get(k) != f1.get(k) for k in keys
               if isinstance(f0.get(k, 0), (int, float)))


def _ctx_ok(o, feats):
    """Does the current state look like a state where this option worked?
    sep first; else agreement with any template on the DISCRIMINATIVE keys only
    (mover adjacency + display state)."""
    if o.sep is not None:
        return rule_predict_side(o.sep, feats) == 1
    keys = o.ctx_keys
    if not keys:
        return True
    for t in o.templates:
        if all(feats.get(k) == t.get(k) for k in keys if k in t):
            return True
    return False


def _event_happened(o, before, after):
    c, kind = o.event[0], o.event[1]
    b, a = int((before == c).sum()), int((after == c).sum())
    if kind == "appeared":
        return a > b
    if kind == "vanished":
        return a < b
    return a != b


def _target_colour(o, mover):
    """Adjacency atom first (sep, then ctx_keys); the event colour only as fallback."""
    cands = []
    if o.sep:
        cands += [a[0] for a in o.sep]
    cands += o.ctx_keys
    for k in cands:
        if isinstance(k, str) and k.startswith("d") and "_" in k[1:]:
            try:
                x, y = (int(v) for v in k[1:].split("_"))
            except ValueError:
                continue
            if mover in (x, y):
                return y if x == mover else x
    return o.event[0]


def execute_option(ag, o, mover, ops, drivers, floor):
    """One real (non-twin) attempt: transport toward the option's target colour,
    signature-seek until the context matches, fire once, verify the transition.
    Returns True/False; None if the world ended (level change / death)."""
    env = ag.env
    tc = _target_colour(o, mover)
    G = env.grid()
    if mover_pos(G, tc) is not None:
        goals = adjacent_cells(G, tc, mover_pos(G, mover), floor=floor)
        steps = bfs_steps(G, mover, ops, tc, goal_cells=goals, floor=floor) \
            if goals else None
        if steps:
            for s2 in steps:
                cell = click_sig_cell(env.grid(), s2[1]) if s2[0] == "c" else None
                _g, note = env.act(s2, cell)
                if note in ("DEATH", "LEVELUP"):
                    return None
    seek = 0
    by_vec = {(d[0], d[1]): sg for sg, d in
              ((sg, (dy, dx)) for sg, (dy, dx, _e) in ops.items())}
    while seek < SEEK_CAP:
        feats = features(env.grid(), ())
        if _ctx_ok(o, feats):
            break
        moved_any = False
        if drivers.get("pad"):
            cell = click_sig_cell(env.grid(), ag.pad[1]) if ag.pad[0] == "c" else None
            _g, note = env.act(ag.pad, cell)
            if note in ("DEATH", "LEVELUP"):
                return None
            seek += 1
            continue
        if drivers.get("move"):
            # pick a pair that is actually executable HERE: the out-cell must be floor,
            # and movement is verified (a blocked blind pair would freeze the clock and
            # spin the seek loop forever)
            Gnow = env.grid()
            p0 = mover_pos(Gnow, mover)
            fl = floor if floor is not None else bg_colour(Gnow)
            H, W = Gnow.shape
            for (dy, dx), sg in sorted(by_vec.items()):
                opp = by_vec.get((-dy, -dx))
                ny, nx = (p0[0] + dy, p0[1] + dx) if p0 else (-1, -1)
                if opp is None or not (0 <= ny < H and 0 <= nx < W) \
                        or int(Gnow[ny, nx]) != fl:
                    continue
                _g, note = env.act(sg, None)
                if note in ("DEATH", "LEVELUP"):
                    return None
                p1 = mover_pos(env.grid(), mover)
                seek += 1
                if p1 == p0:
                    continue                  # unexpectedly blocked: try another pair
                _g, note = env.act(opp, None)
                if note in ("DEATH", "LEVELUP"):
                    return None
                seek += 1
                moved_any = True
                break
        if not moved_any and not drivers.get("pad"):
            break
    before = env.grid().copy()
    feats = features(before, ())
    if not _ctx_ok(o, feats):
        return False
    cell = click_sig_cell(before, o.sig[1]) if o.sig[0] == "c" else None
    _g, note = env.act(o.sig, cell)
    after = env.grid()
    ok = _event_happened(o, before, after)
    if note in ("DEATH", "LEVELUP"):
        return None if not ok else True
    return ok


def composition_run(ag):
    """One greedy composition trajectory.  Executes as many DISTINCT options as
    possible without resetting; records the composite end-state; updates option
    reliability; a solo success is a depth-1 composition."""
    try:
        G0 = ag.lab.state_grid(())
    except Exception:
        return
    mover = mover_colour(ag.fams, G0)
    if mover is None:
        return
    ops = move_ops(ag.fams, mover)
    if len(ops) < 2:
        return
    induce_options(ag, mover)
    live = [o for o in ag.options.values() if o.sleeping == 0]
    for o in ag.options.values():
        if o.sleeping > 0:
            o.sleeping -= 1
    if not live:
        return
    if ag.comp_attempts >= ATTEMPT_CAP:
        return
    ag.comp_attempts += 1
    floor = ag.floor_colour(mover, ops)
    drivers = probe_drivers(ag, ops)
    ag.env.reset()
    ag.lab._sync_level()
    start = ag.comp_attempts
    order = sorted(live, key=lambda o: ((o.attempts + start) % max(1, len(live)),
                                        -o.successes / max(1, o.attempts), repr(o.sig)))
    executed = []
    for o in order:
        if len(executed) >= DEPTH_CAP or ag.env.levels != ag.level_at:
            break
        res = execute_option(ag, o, mover, ops, drivers, floor)
        if res is None:
            o.attempts += 1
            o.successes += 1          # a level-up/death mid-option: world moved on;
            executed.append(o)        # count optimistically, the log shows the levelup
            break
        o.attempts += 1
        if res:
            o.successes += 1
            executed.append(o)
        else:
            o.sleeping = 2
    h = hash(ag.env.grid().tobytes())
    novel = h not in ag.composite_seen
    ag.composite_seen.add(h)
    ag.comp_log.append({"depth": len(executed),
                        "options": [f"{o.sig}/{o.event}" for o in executed],
                        "novel_state": novel})
    if executed:
        ag.log(f"  COMPOSITION depth {len(executed)} "
               f"({[str(o.sig) for o in executed]}) novel={novel}")
