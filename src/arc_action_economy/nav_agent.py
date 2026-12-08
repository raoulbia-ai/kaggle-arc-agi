"""NavAgent -- a narrow, generic goal->plan->act policy for key-controlled games (2026-08-30).

No language model, no game-specific constants. Everything the policy uses is acquired in-episode:
  * the mover (player) = the colour class that displaces under key presses;
  * the step vector of each key = the displacement observed when the mover moved;
  * passability = a table (destination colour, midpoint colour) -> moved/blocked, learned from
    every attempted move (unknown = optimistic, cost 1.5; blocked = never seen to move);
  * the target = a static object hypothesis, ranked generically (a class confirmed by a previous
    level-up first, then unique colour, then size similar to the mover, then BFS distance);
    the goal relation is "mover overlaps target" (same lattice cell);
  * death edges = the move that immediately preceded a GAME_OVER is forbidden for this level;
  * level-up = the target class is confirmed and carried to the next level; death edges cleared.
Counter-like colours (pixel count changes on nearly every action) are excluded from targets.

Trace: one dict per action in self.trace (written by play_eval when ARC_NAV_TRACE is set).
"""
from __future__ import annotations

import collections
import heapq
import os
import random

import numpy as np
from arcengine import GameAction

KEYS = {1: "up", 2: "down", 3: "left", 4: "right"}
OPPOSITE = {1: 2, 2: 1, 3: 4, 4: 3}
PROBE_PER_KEY = 2        # presses per key in the probe phase (per position)
MAX_PROBE = 16           # probe actions before planning regardless
UNKNOWN_COST = 1.5
MAX_TRIED_TARGETS = 6
# ablation switches (falsification runs only)
ABL_NO_DEATH = os.getenv("ARC_NAV_NO_DEATH") == "1"
ABL_RANDOM_TARGET = os.getenv("ARC_NAV_RANDOM_TARGET") == "1"
ABL_NO_CONFIRM = os.getenv("ARC_NAV_NO_CONFIRM") == "1"
ABL_NO_AUTO = os.getenv("ARC_NAV_NO_AUTO") == "1"           # F40 ablation: no autonomous-object model
ABL_AUTO_RANDOM = os.getenv("ARC_NAV_AUTO_RANDOM") == "1"   # F40 ablation: predicted positions randomised
ABL_SINGLE_AUTO = os.getenv("ARC_NAV_SINGLE_AUTO") == "1"   # F41 ablation: single-component tracker only (F40 behaviour)


def _colour_stats(G, bg):
    """pixel count and centroid per non-background colour."""
    out = {}
    for c in np.unique(G):
        c = int(c)
        if c == bg:
            continue
        ys, xs = np.where(G == c)
        out[c] = (len(xs), float(xs.mean()), float(ys.mean()), int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    return out


def _components(G, colour):
    """4-connected components of one colour: list of (x0, y0, x1, y1, n)."""
    mask = G == colour
    seen = np.zeros_like(mask, bool)
    comps = []
    h, w = mask.shape
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not seen[y, x]:
                stack = [(x, y)]; seen[y, x] = True; cells = []
                while stack:
                    cx, cy = stack.pop(); cells.append((cx, cy))
                    for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                        if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; stack.append((nx, ny))
                xs = [c[0] for c in cells]; ys = [c[1] for c in cells]
                comps.append((min(xs), min(ys), max(xs), max(ys), len(cells)))
    return comps


class NavAgent:
    def __init__(self, seed: int = 0, log=print):
        self.seed = seed
        self.log = log
        self.trace = []

    # ------------------------------------------------------------------ lifecycle
    def reset(self, game_id: str):
        self.game = game_id
        self.rng = random.Random(self.seed * 1000003 + sum(map(ord, game_id)))
        self.trace = []
        self.step_n = 0
        self.level = 0
        self.phase = "probe"
        self.keys = []
        self.player_colours: set[int] = set()
        self.primary = None                      # primary player colour
        self.vec: dict[int, tuple[int, int]] = {}   # key -> (dx, dy)
        self.pass_tab = collections.defaultdict(lambda: [0, 0])   # (key, dest colour, mid colour) -> [moved, blocked]
        self.counter_colours: set[int] = set()
        self.colour_change_count = collections.Counter()
        self.colour_sign = collections.defaultdict(lambda: [0, 0])   # colour -> [decreases, increases]
        self.move_count = collections.Counter()                       # colour -> moves under keys
        self.target_steps = 0
        self.n_actions_seen = 0
        self.probe_counts = collections.Counter()
        self.death_edges: set[tuple[tuple[int, int], int]] = set()
        self.death_cells: set[tuple[int, int]] = set()
        self.hazard_colours: set[int] = set()                     # colours that moved in a fatal frame
        self.death_rel: set = set()                                # (hazard sig, dx, dy, key): moving `key` into the cell at
                                                                   # (dx, dy) from an object of this appearance -> death
        self.tested: set[tuple[tuple[int, int], int]] = set()       # (cell, key) attempted this level
        self.blocked_edges: set = set()                              # (cell, key) observed blocked this attempt
        self.counter_hist: list[tuple[int, int]] = []               # (actions this attempt, counter pixels) for the budget estimate
        self.attempt_actions = 0
        self.budget_deaths = 0
        self.confirmed_target = None             # (colour, size) confirmed by a level-up
        self.tried_targets: list[tuple[int, int, int, int]] = []   # (colour, x0, y0, size) demoted this level
        self.target = None                       # current hypothesis (colour, x0, y0, x1, y1, size)
        self.path: list[int] = []
        self.last = None                         # (key, player_pos_before, dest_cell, dest_colour, mid_colour)
        self.prev_G = None
        self.prev_stats = None
        self.deaths = 0
        self.level_actions = collections.Counter()
        self.at_target_steps = 0
        self.target_len = 4
        # autonomous objects (F40): colour -> {"hist": {attempt: {t: pos}}, "v": last step, "clock": "moves"|"actions",
        # "n_blocked": moves seen on blocked presses}; positions are component top-lefts; t = attempt clock
        self.auto: dict = {}
        self.attempt_id = 0
        self.attempt_t = 0
        self.attempt_a = 0

    def is_done(self, frames, latest):
        return False

    # ------------------------------------------------------------------ perception helpers
    def _bg(self, G):
        vals, counts = np.unique(G, return_counts=True)
        return int(vals[counts.argmax()])

    def _player_pos(self, G):
        if self.primary is None:
            return None
        ys, xs = np.where(G == self.primary)
        if not len(xs):
            return None
        return (int(xs.min()), int(ys.min()))

    def _player_size(self, G):
        if self.primary is None:
            return (3, 3)
        ys, xs = np.where(G == self.primary)
        if not len(xs):
            return (3, 3)
        return (int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))

    def _colour_at(self, G, x, y):
        if 0 <= x < G.shape[1] and 0 <= y < G.shape[0]:
            return int(G[y, x])
        return -1

    def _edge_features(self, G, pos, key):
        """destination-centre colour and midpoint colour for a move from pos by key."""
        dx, dy = self.vec[key]
        w, h = self._player_size(G)
        cx, cy = pos[0] + w // 2, pos[1] + h // 2
        dest = self._colour_at(G, cx + dx, cy + dy)
        mid = self._colour_at(G, cx + dx // 2, cy + dy // 2)
        return dest, mid

    # ------------------------------------------------------------------ learning from the last transition
    def _learn(self, G, latest, frames):
        """Update mover/step/passability/death/level state from the transition caused by self.last.
        Idempotent per frame: a second call for the same frame returns the cached events."""
        if getattr(self, "_learn_frame", None) == len(frames):
            return self._learn_ev
        prev_G = self.prev_G
        ev = self._learn_core(G, latest, frames)
        self._track_auto(G, prev_G, ev)
        self._learn_frame = len(frames); self._learn_ev = ev
        return ev

    def _learn_core(self, G, latest, frames):
        ev = {}
        prev_state = str(frames[-2].state) if len(frames) >= 2 else ""
        died = "GAME_OVER" in prev_state
        if died:
            self.deaths += 1
            budget_death = False
            if self.prev_G is not None and self._budget_colours():
                rate = self._counter_rate()
                left = min((int((self.prev_G == c).sum()) for c in self._budget_colours()), default=999)
                if rate and left <= 2.0 * rate:
                    budget_death = True
            self.attempt_actions = 0; self.counter_hist = []
            if budget_death:
                self.budget_deaths += 1
                ev["budget_death"] = True
                self.path = []; self.last = None; self.prev_G = None; self.prev_stats = None
                return ev
            explained = None
            if self.last is not None and self.last[2] is not None and self.auto:
                try:
                    Gd = np.asarray(frames[-2].frame[-1])
                    explained = self._collision_explained(self.prev_G, Gd, self.last[1], self.last[2])
                except Exception:                                  # noqa: BLE001
                    explained = None
            if explained is not None:
                ev["predicted_collision"] = explained
            self.attempt_id += 1; self.attempt_t = 0; self.attempt_a = 0
            self.blocked_edges = set()
            if self.last is not None and not ABL_NO_DEATH and self.last[1] is not None and explained is None:
                key, pos, dest_cell, *_ = self.last
                self.death_edges.add((pos, key))
                if self.deaths >= 3 and dest_cell is not None:
                    self.death_cells.add(dest_cell)
                ev["death_edge"] = [list(pos), key]
                # which non-player colour moved in the fatal frame? -> hazard class; record the
                # destination cell's offset from every hazard object of that class (generalises
                # over enemies and levels)
                try:
                    Gd = np.asarray(frames[-2].frame[-1])
                    if self.prev_G is not None and Gd.shape == self.prev_G.shape and dest_cell is not None:
                        bgp = self._bg(self.prev_G); sp = _colour_stats(self.prev_G, bgp); sd = _colour_stats(Gd, bgp)
                        mag = max((abs(v[0]) + abs(v[1]) for v in self.vec.values()), default=6)
                        moved_c = [c for c, a in sp.items() if c not in self.player_colours and c not in self.counter_colours
                                   and sd.get(c) is not None and abs(a[1] - sd[c][1]) + abs(a[2] - sd[c][2]) >= 1.0
                                   and not self._auto_predictable(c)]
                        moved_c = sorted(moved_c, key=lambda c: -sp[c][0])[:1]      # the largest moving class is the hazard body
                        for c in moved_c:
                            a = sp[c]; b = sd[c]
                            if True:
                                # the component of this colour that actually moved (vanished from its
                                # old place) and is nearest to the destination is the killer
                                comps_before = _components(self.prev_G, c)
                                after_set = {(x0, y0) for (x0, y0, *_r) in _components(Gd, c)}
                                movers = [cp for cp in comps_before if (cp[0], cp[1]) not in after_set] or comps_before
                                x0, y0, x1, y1, *_r = min(movers, key=lambda cp: abs(cp[0] - dest_cell[0]) + abs(cp[1] - dest_cell[1]))
                                off = (dest_cell[0] - x0, dest_cell[1] - y0)
                                if abs(off[0]) <= 2 * mag and abs(off[1]) <= 2 * mag:
                                    self.hazard_colours.add(c)
                                    sig = self._sig(self.prev_G, c, x0, y0, x1, y1)
                                    self.death_rel.add((sig, off[0], off[1], None))
                                    ev.setdefault("death_rel", []).append([c, list(sig[1]), off[0], off[1]])
                except Exception:                                  # noqa: BLE001
                    pass
            self.path = []                                   # replan from the reset board
            self.last = None
            self.prev_G = None
            self.prev_stats = None
            return ev
        if latest.levels_completed > self.level:
            ev["level_up"] = latest.levels_completed
            if self.last is not None and self.last[3] is not None:
                self.pass_tab[(self.last[0], self.last[3], self.last[4])][0] += 1   # the winning move was a move
            self.auto = {}; self.attempt_id = 0; self.attempt_t = 0; self.attempt_a = 0
            self.blocked_edges = set()
            if self.target is not None and not ABL_NO_CONFIRM:
                self.confirmed_target = (self.target[0], self.target[5])
                ev["confirmed_target"] = list(self.confirmed_target)
            self.level = latest.levels_completed
            self.death_edges.clear(); self.death_cells.clear(); self.tried_targets.clear(); self.tested.clear()
            self.attempt_actions = 0; self.counter_hist = []
            self.target = None; self.path = []; self.deaths = 0; self.at_target_steps = 0
            self.phase = "plan" if self.vec else "probe"
            self.last = None; self.prev_G = None; self.prev_stats = None
            return ev
        if self.prev_G is None or self.last is None:
            return ev
        key, pos, dest_cell, dest_c, mid_c = self.last
        stats = _colour_stats(G, self._bg(G))
        # counter-like colours: pixel count changes on nearly every action
        self.n_actions_seen += 1
        for c, s in stats.items():
            p = self.prev_stats.get(c)
            if p is not None and p[0] != s[0]:
                self.colour_change_count[c] += 1
        for c, s in stats.items():
            p = self.prev_stats.get(c)
            if p is not None and p[0] != s[0]:
                self.colour_sign[c][0 if s[0] < p[0] else 1] += 1
        self.counter_colours = set()
        for c, n in self.colour_change_count.items():
            dec, inc = self.colour_sign[c]
            if self.n_actions_seen >= 4 and n >= 0.3 * self.n_actions_seen and (dec == 0 or inc == 0):
                self.counter_colours.add(c)
        for c, s in stats.items():                                   # thin bar on the border = HUD
            w, h = s[5] - s[3] + 1, s[6] - s[4] + 1
            if (w >= 24 and h <= 3 and (s[4] <= 1 or s[6] >= G.shape[0] - 2)) or \
               (h >= 24 and w <= 3 and (s[3] <= 1 or s[5] >= G.shape[1] - 2)):
                self.counter_colours.add(c)
        # which colours displaced (same pixel count, centroid moved)?
        moved_cols = {}
        for c, s in stats.items():
            p = self.prev_stats.get(c)
            if p is not None and 0.7 * p[0] <= s[0] <= 1.3 * p[0] and c not in self.counter_colours:   # clipping at edges changes counts
                d = (s[1] - p[1], s[2] - p[2])
                if abs(d[0]) + abs(d[1]) >= 1.0:
                    moved_cols[c] = d
        if key in KEYS:
            if moved_cols:
                for c in moved_cols:
                    self.move_count[c] += 1
                top = max(self.move_count.values())
                self.player_colours = {c for c, n in self.move_count.items() if n >= 0.5 * top}
                self.primary = max(self.player_colours, key=lambda c: (self.move_count[c], stats.get(c, (0,))[0]))
                d = moved_cols.get(self.primary)
                if d is None:
                    return ev
                vec = (int(round(d[0])), int(round(d[1])))
                est = self.vec.get(key)
                if est is not None and est != (0, 0) and max(abs(vec[0]), abs(vec[1])) > 2 * max(abs(est[0]), abs(est[1])):
                    vec = (0, 0)                                  # a jump, not a step: keep the established vector
                if vec != (0, 0):
                    self.vec[key] = vec
                    ox, oy = OPPOSITE[key], None
                    if OPPOSITE[key] not in self.vec:
                        self.vec[OPPOSITE[key]] = (-vec[0], -vec[1])       # provisional, corrected on use
                    # perpendicular keys: same magnitude, standard orientation (provisional)
                    mag = max(abs(vec[0]), abs(vec[1]))
                    for k, v in ((1, (0, -mag)), (2, (0, mag)), (3, (-mag, 0)), (4, (mag, 0))):
                        self.vec.setdefault(k, v)
                    ev["moved"] = vec
                if dest_c is not None:
                    self.pass_tab[(key, dest_c, mid_c)][0] += 1
            else:
                if dest_c is not None:
                    self.pass_tab[(key, dest_c, mid_c)][1] += 1
                if pos is not None:
                    self.blocked_edges.add((pos, key))
                ev["blocked"] = True
                if self.path:
                    self.path = []                            # replan with the updated table
        return ev

    # ------------------------------------------------------------------ autonomous objects (F40)
    def _single_comp(self, G, c, min_px=6):
        comps = [(x0, y0, x1, y1, n) for (x0, y0, x1, y1, n) in _components(G, c) if n >= min_px]
        return (comps[0][0], comps[0][1]) if len(comps) == 1 else None

    def _comps6(self, G, c, min_px=6):
        """component positions for autonomous tracking; thin bars on the border (HUD) excluded."""
        H, W = G.shape
        out = []
        for (x0, y0, x1, y1, n) in _components(G, c):
            if n < min_px:
                continue
            w, h = x1 - x0 + 1, y1 - y0 + 1
            if (h <= 3 and (y0 <= 1 or y1 >= H - 2)) or (w <= 3 and (x0 <= 1 or x1 >= W - 2)):
                continue                                          # on the border and thin: HUD, not a track object
            out.append((x0, y0))
        return sorted(out)

    def _rigid_move(self, prev_G, G, c, a, b):
        """the colour-c component translated a -> b without changing shape (occlusion artefacts do not count)."""
        pa = prev_G == c; pb = G == c
        ys, xs = np.where(pa)
        if not len(xs):
            return False
        dx, dy = b[0] - a[0], b[1] - a[1]
        n_ok = n = 0
        H, W = G.shape
        for x, y in zip(xs.tolist(), ys.tolist()):
            n += 1
            if 0 <= x + dx < W and 0 <= y + dy < H and pb[y + dy, x + dx]:
                n_ok += 1
        return n_ok >= 0.9 * n

    def _controlled_colours(self):
        return set(self.player_colours)

    def _track_auto(self, G, prev_G, ev):
        """objects of other colours that move when the player acts: position per attempt clock tick."""
        if ABL_NO_AUTO:
            return
        if prev_G is None or "level_up" in ev or "death_edge" in ev or "budget_death" in ev or "predicted_collision" in ev:
            return
        if self.last is None or self.last[0] not in KEYS:
            return
        moved = "moved" in ev
        self.attempt_a += 1
        if moved:
            self.attempt_t += 1
        bg = self._bg(G)
        cols = {int(c) for c in np.unique(G)} - {bg} - self._controlled_colours() - set(self.counter_colours)
        all_cols = ({int(c) for c in np.unique(G)} | {int(c) for c in np.unique(prev_G)}) - {bg}
        CA = {c: frozenset(self._comps6(prev_G, c)) for c in all_cols}
        CB = {c: frozenset(self._comps6(G, c)) for c in all_cols}
        frac = {c: (len(CA[c] ^ CB[c]) / max(1, max(len(CA[c]), len(CB[c])))) for c in all_cols}
        ctrl = self._controlled_colours() | set(self.player_colours)
        H_, W_ = G.shape
        for c in cols:
            ca, cb = CA.get(c, frozenset()), CB.get(c, frozenset())
            if not ca or not cb:
                continue
            rec = self.auto.get(c)
            multi = (len(ca) > 1 or len(cb) > 1 or (rec is not None and rec.get("multi"))) and not ABL_SINGLE_AUTO
            if ABL_SINGLE_AUTO and (len(ca) > 1 or len(cb) > 1):
                continue
            if not multi:
                a, b = sorted(ca)[0], sorted(cb)[0]
                if a != b:
                    if not self._rigid_move(prev_G, G, c, a, b):
                        continue
                    if rec is None:
                        rec = self.auto[c] = {"hist": collections.defaultdict(dict), "sets": collections.defaultdict(dict),
                                              "v": None, "clock": "moves", "n_blocked": 0, "n_moves": 0, "multi": False}
                    if not moved:
                        rec["n_blocked"] += 1
                        if rec["n_blocked"] >= 2:
                            rec["clock"] = "actions"
                    rec["n_moves"] += 1
                    rec["v"] = (b[0] - a[0], b[1] - a[1])
                    t = self._auto_clock(rec)
                    rec["hist"][self.attempt_id].setdefault(t - 1, a)
                    rec["hist"][self.attempt_id][t] = b
                    ev.setdefault("auto", {})[c] = [list(b), list(rec["v"])]
                elif rec is not None:
                    t = self._auto_clock(rec)
                    rec["hist"][self.attempt_id][t] = b              # did not move this tick
            else:
                if not moved:
                    continue                                          # moves only when the player does not: control, not autonomy
                sa, sb = ca, cb
                pw, ph = self._player_size(G)
                boxes = [b_ for b_ in (self.last[1], self.last[2]) if b_ is not None] if self.last is not None else []
                def suppressed(q, vanished):
                    """this component's change is explained by something covering / uncovering it."""
                    cx_, cy_ = min(W_ - 1, q[0] + 1), min(H_ - 1, q[1] + 1)
                    c2 = int(G[cy_, cx_]) if vanished else int(prev_G[cy_, cx_])
                    if c2 in ctrl:
                        return True                                   # covered / uncovered by a controlled mover
                    if c2 != bg and c2 != c and c2 in all_cols:
                        moved_in = (q in CB.get(c2, ()) and q not in CA.get(c2, ())) if vanished else \
                                   (q in CA.get(c2, ()) and q not in CB.get(c2, ()))
                        if moved_in and frac.get(c2, 0) > frac.get(c, 0):
                            return True                               # the more-mobile colour keeps its motion; this one yields
                    return any(bx - pw <= q[0] <= bx + 2 * pw and by - ph <= q[1] <= by + 2 * ph for bx, by in boxes)
                changed_real = [q for q in sa - sb if not suppressed(q, True)] + \
                               [q for q in sb - sa if not suppressed(q, False)]
                if sa != sb and not changed_real:
                    continue
                if sa != sb:
                    if rec is None:
                        rec = self.auto[c] = {"hist": collections.defaultdict(dict), "sets": collections.defaultdict(dict),
                                              "tracks": {}, "v": None, "clock": "moves", "n_blocked": 0, "n_moves": 0, "multi": True}
                    rec["multi"] = True
                    rec["n_moves"] += 1
                    t = self._auto_clock(rec)
                    rec["sets"][self.attempt_id].setdefault(t - 1, sa)
                    rec["sets"][self.attempt_id][t] = sb
                    self._advance_tracks(rec, self.attempt_id, t, sa, sb)
                    ev.setdefault("auto", {})[c] = [len(sb), "multi"]
                elif rec is not None and rec.get("multi"):
                    t = self._auto_clock(rec)
                    rec["sets"][self.attempt_id][t] = sb
                    self._advance_tracks(rec, self.attempt_id, t, sa, sb)

    def _auto_clock(self, rec):
        return self.attempt_t if rec["clock"] == "moves" else self.attempt_a

    def _pass_blocked_agg(self, dest, mid):
        """direction-aggregated passability: blocked iff this destination was seen blocked and never passed."""
        mv_t = bl_t = 0
        for (kk, d2, m2), (mv, bl) in self.pass_tab.items():
            if d2 == dest and (mid is None or m2 == mid):
                mv_t += mv; bl_t += bl
        return bl_t > 0 and mv_t == 0

    def _auto_predictable(self, c):
        rec = self.auto.get(c)
        if rec is None:
            return False
        if rec.get("multi"):
            return rec["n_moves"] >= 2
        return rec["v"] is not None and rec["n_moves"] >= 1

    def _advance_tracks(self, rec, att, t, sa, sb):
        rec.setdefault("tracks", {})
        """per-object tracks within a colour: nearest-component matching at <= one lattice step per tick.
        Track indices are consistent across attempts because the reset layout is deterministic and tracks
        are initialised from the sorted first observation."""
        tr = rec["tracks"].setdefault(att, [])
        if not tr:
            for pos in sorted(sa):
                tr.append({t - 1: pos})
        for seq in tr:
            last_t = max(seq)
            p = seq[last_t]
            if t - last_t > 3:
                continue                                          # lost too long: leave the hole
            cands = [q for q in sb if abs(q[0] - p[0]) <= 6 and abs(q[1] - p[1]) <= 6]
            if cands:
                seq[t] = min(cands, key=lambda q: abs(q[0] - p[0]) + abs(q[1] - p[1]))
        matched = {seq.get(t) for seq in tr}
        for q in sorted(sb):
            if q not in matched:
                tr.append({t: q})                                 # a component no track claims: a new object

    def _track_pred(self, rec, k, t_abs, G):
        """track k's position at attempt clock t_abs: replay any attempt, else its period, else its last
        step continued with reversal where the player is known blocked."""
        for att in sorted(rec["tracks"], reverse=True):
            tr = rec["tracks"][att]
            if k < len(tr) and t_abs in tr[k]:
                return tr[k][t_abs]
        tr = rec["tracks"].get(self.attempt_id, [])
        seq = tr[k] if k < len(tr) else None
        if not seq:
            for att in sorted(rec["tracks"], reverse=True):
                if k < len(rec["tracks"][att]):
                    seq = rec["tracks"][att][k]; break
        if not seq:
            return None
        ts = sorted(seq)
        pts = [seq[t] for t in ts]
        if len(ts) != ts[-1] - ts[0] + 1:
            pts = None                                            # holes: only period-free replay was possible
        if pts:
            for pp in range(2, len(pts) // 2 + 1):
                if all(pts[i] == pts[i - pp] for i in range(pp, len(pts))) and len(pts) - pp >= 2:
                    if t_abs >= ts[0]:
                        return pts[(t_abs - ts[0]) % pp]
            if len(pts) >= 2 and t_abs > ts[-1]:
                pos, v = pts[-1], (pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1])
                if v == (0, 0):
                    return pos
                H, W = G.shape
                S = getattr(self, "static", None)
                S = S if S is not None else G
                for _ in range(ts[-1], min(t_abs, ts[-1] + 40)):
                    nxt = (pos[0] + v[0], pos[1] + v[1])
                    cx, cy = nxt[0] + 1, nxt[1] + 1
                    blocked = not (0 <= cx < W and 0 <= cy < H)
                    if not blocked:
                        dest = int(S[cy, cx])
                        blocked = self._pass_blocked_agg(dest, None)
                    if blocked:
                        v = (-v[0], -v[1]); nxt = (pos[0] + v[0], pos[1] + v[1])
                    pos = nxt
                return pos
        return None

    def _auto_cells(self, G, c, t_abs):
        """predicted set of cells occupied by colour c at attempt clock t_abs (None = unknown, no constraint)."""
        rec = self.auto[c]
        if not rec.get("multi"):
            p = self._auto_pos(G, c, t_abs)
            return None if p is None else {p}
        h = rec["sets"]
        cur = h.get(self.attempt_id, {})
        if t_abs in cur:
            return set(cur[t_abs])
        for att in sorted(h, reverse=True):
            if t_abs in h[att]:
                return set(h[att][t_abs])
        n_tracks = max((len(tr) for tr in rec["tracks"].values()), default=0)
        out = set()
        for k in range(n_tracks):
            p = self._track_pred(rec, k, t_abs, G)
            if p is not None:
                out.add(p)
        return out or None

    def _auto_pos(self, G, c, t_abs):
        """predicted position of autonomous object c at attempt clock t_abs: replay of any attempt that observed
        this tick; else the current attempt's period if it has one; else the last step continued, reversed where
        the player is known to be blocked (an autonomous mover obeys the same passability) or off-board."""
        rec = self.auto[c]
        h = rec["hist"]
        cur = h.get(self.attempt_id, {})
        if ABL_AUTO_RANDOM:
            ts = sorted(cur) or [0]
            known = cur.get(ts[-1], (30, 30))
            return (known[0] + 6 * self.rng.randrange(-2, 3), known[1] + 6 * self.rng.randrange(-2, 3))
        if t_abs in cur:
            return cur[t_abs]
        for att in sorted(h, reverse=True):
            if t_abs in h[att]:
                return h[att][t_abs]
        if not cur:
            return None
        # F55: memoize the simulated tail per (attempt, tick, latest observation).  _plan_t issues
        # ~20k x 40 queries per plan; without this the per-query step simulation from the last
        # observed tick is quadratic and a single plan can take minutes.  Keys include the latest
        # observed tick so any new observation invalidates stale predictions.  Pure cost fix.
        ck = (self.attempt_id, t_abs, max(cur))
        pc = rec.setdefault("_pc", {})
        if ck in pc:
            return pc[ck]
        ts = sorted(cur)
        seq = [cur[t] for t in ts]
        # period of the observed sequence (positions repeat)
        for p in range(2, len(seq) // 2 + 1):
            if all(seq[i] == seq[i - p] for i in range(p, len(seq))) and len(seq) - p >= 2:
                out = seq[(t_abs - ts[0]) % p] if t_abs >= ts[0] else None
                pc[ck] = out
                return out
        pos, v = seq[-1], rec["v"]
        if v is None:
            pc[ck] = pos
            return pos
        H, W = G.shape
        S = getattr(self, "static", None)
        S = S if S is not None else G
        for _ in range(ts[-1], t_abs):
            nxt = (pos[0] + v[0], pos[1] + v[1])
            cx, cy = nxt[0] + 1, nxt[1] + 1
            blocked = not (0 <= cx < W and 0 <= cy < H)
            if not blocked:
                dest = int(S[cy, cx]); mid = int(S[min(H - 1, max(0, cy - v[1] // 2)), min(W - 1, max(0, cx - v[0] // 2))])
                blocked = self._pass_blocked_agg(dest, mid)
            if blocked:
                v = (-v[0], -v[1]); nxt = (pos[0] + v[0], pos[1] + v[1])
            pos = nxt
        pc[ck] = pos
        return pos

    def _auto_hazards(self):
        return [c for c in self.auto if self._auto_predictable(c)]

    def _collision_explained(self, prev_G, Gd, pos, dest):
        """the fatal move ended on / swapped with an autonomous object's observed next position -> that colour."""
        for c in self._auto_hazards():
            rec = self.auto[c]
            t = self._auto_clock(rec) + 1
            if rec.get("multi"):
                sa = frozenset(self._comps6(prev_G, c)); sb = frozenset(self._comps6(Gd, c))
                if not sb:
                    continue
                rec["sets"][self.attempt_id][t] = sb
                rec["sets"][self.attempt_id].setdefault(t - 1, sa)
                if dest in sb or (dest in sa and pos in sb):
                    return c
            else:
                a = self._single_comp(prev_G, c); b = self._single_comp(Gd, c)
                if b is None:
                    continue
                rec["hist"][self.attempt_id][t] = b
                if a is not None:
                    rec["hist"][self.attempt_id].setdefault(t - 1, a)
                if b == dest or (a == dest and b == pos):
                    return c
        return None

    def _collides(self, G, p, q, t):
        """moving p -> q as the t-th displacement of this attempt (1-based) meets a predicted autonomous object."""
        for c in self._auto_hazards():
            hn = self._auto_cells(G, c, t); hc = self._auto_cells(G, c, t - 1)
            if hn is None:
                continue
            if q in hn or (hc is not None and q in hc and p in hn):
                return True
        return False

    # ------------------------------------------------------------------ targets
    def _candidates(self, G, bg):
        cands = []
        ppos = self._player_pos(G); psize = self._player_size(G)
        for c in np.unique(G):
            c = int(c)
            if c == bg or c in self.player_colours or c in self.counter_colours or self._auto_predictable(c):
                continue
            comps = _components(G, c)
            for (x0, y0, x1, y1, n) in comps:
                if (x1 - x0 + 1) * (y1 - y0 + 1) > 400:     # large regions are not targets
                    continue
                cands.append((c, x0, y0, x1, y1, n, len(comps)))
        def rank(t):
            c, x0, y0, x1, y1, n, ncol = t
            confirmed = 0 if (self.confirmed_target is not None and c == self.confirmed_target[0]
                              and abs(n - self.confirmed_target[1]) <= max(2, n // 3)) else 1
            tried = 1 if (c, x0, y0, n) in self.tried_targets else 0
            size_sim = abs(n - psize[0] * psize[1])
            dist = abs(x0 - ppos[0]) + abs(y0 - ppos[1]) if ppos else 0
            return (tried, confirmed, ncol, size_sim, dist)
        cands.sort(key=rank)
        if ABL_RANDOM_TARGET:
            self.rng.shuffle(cands)
        return [t[:6] for t in cands]

    # ------------------------------------------------------------------ planning
    def _plan(self, G, start, goal_cell):
        """Dijkstra over the lattice defined by the step vectors; returns a key list or None.
        With predictable autonomous objects the search runs over (cell, attempt clock) and avoids their
        predicted positions (F40); otherwise the F35 static search."""
        if not self.vec:
            return None
        if self._auto_hazards():
            return self._plan_t(G, start, goal_cell)
        h, w = G.shape
        pw, ph = self._player_size(G); hz = self._hazards(G)
        dist = {start: 0.0}; prev = {}; pq = [(0.0, start)]
        best_goal, best_gap = None, None
        while pq:
            d, p = heapq.heappop(pq)
            if d > dist.get(p, 1e9):
                continue
            gap = abs(p[0] - goal_cell[0]) + abs(p[1] - goal_cell[1])
            if best_gap is None or gap < best_gap:
                best_goal, best_gap = p, gap
            if gap == 0:
                break
            if len(dist) > 5000:
                break
            for k, (dx, dy) in self.vec.items():
                if (p, k) in self.death_edges or (p, k) in self.blocked_edges:
                    continue
                q = (p[0] + dx, p[1] + dy)
                if q in self.death_cells or not self._in_bounds(q, pw, ph, w, h) or self._deadly(q, hz, key=k):
                    continue
                cx, cy = p[0] + pw // 2, p[1] + ph // 2
                dest = self._colour_at(G, cx + dx, cy + dy); mid = self._colour_at(G, cx + dx // 2, cy + dy // 2)
                mv, bl = self.pass_tab.get((k, dest, mid), [0, 0])
                if bl > 0 and mv == 0:
                    continue
                cost = 1.0 if mv > 0 else UNKNOWN_COST
                nd = d + cost
                if nd < dist.get(q, 1e9):
                    dist[q] = nd; prev[q] = (p, k); heapq.heappush(pq, (nd, q))
        if best_goal is None or best_goal == start or best_gap > 0:
            return None                                          # unreachable (or only partially): not a plan
        path = []; p = best_goal
        while p != start:
            p, k = prev[p]; path.append(k)
        return path[::-1]

    def _plan_t(self, G, start, goal_cell, max_t=40):
        h, w = G.shape
        pw, ph = self._player_size(G); hz = self._hazards(G)
        t0 = self.attempt_t
        s0 = (start, t0)
        dist = {s0: 0.0}; prev = {}; pq = [(0.0, s0)]
        goal_state = None
        while pq:
            d, (p, t) = heapq.heappop(pq)
            if d > dist.get((p, t), 1e9):
                continue
            if p == goal_cell:
                goal_state = (p, t); break
            if t - t0 >= max_t or len(dist) > 20000:
                continue
            for k, (dx, dy) in self.vec.items():
                if (p, k) in self.death_edges or (p, k) in self.blocked_edges:
                    continue
                q = (p[0] + dx, p[1] + dy)
                if q in self.death_cells or not self._in_bounds(q, pw, ph, w, h) or self._deadly(q, hz, key=k):
                    continue
                cx, cy = p[0] + pw // 2, p[1] + ph // 2
                dest = self._colour_at(G, cx + dx, cy + dy); mid = self._colour_at(G, cx + dx // 2, cy + dy // 2)
                mv, bl = self.pass_tab.get((k, dest, mid), [0, 0])
                if bl > 0 and mv == 0:
                    continue
                if self._collides(G, p, q, t + 1):
                    continue
                cost = 1.0 if mv > 0 else UNKNOWN_COST
                nd = d + cost; ns = (q, t + 1)
                if nd < dist.get(ns, 1e9):
                    dist[ns] = nd; prev[ns] = ((p, t), k); heapq.heappush(pq, (nd, ns))
        if goal_state is None:
            return None
        path = []; sN = goal_state
        while sN != s0:
            sN, k = prev[sN]; path.append(k)
        return path[::-1]

    def _in_bounds(self, q, pw, ph, w, h):
        """a placement is admissible when the mover's centre is on the board (large movers may be
        clipped at the edges; a small mover that walks off learns 'blocked' from the attempt)"""
        return 0 <= q[0] + pw // 2 < w and 0 <= q[1] + ph // 2 < h

    def _counter_rate(self):
        """counter pixels consumed per action (from this attempt's history), or None."""
        if len(self.counter_hist) < 3:
            return None
        (a0, n0), (a1, n1) = self.counter_hist[0], self.counter_hist[-1]
        if a1 <= a0 or n0 <= n1:
            return None
        return (n0 - n1) / (a1 - a0)

    def _budget_colours(self):
        """counter colours that shrink (the budget bar itself), not those that grow into its place"""
        return {c for c in self.counter_colours if self.colour_sign[c][0] > 0 and self.colour_sign[c][1] == 0}

    def _budget_left(self, G):
        rate = self._counter_rate()
        cols = self._budget_colours()
        if not rate or not cols:
            return None
        left = min(int((G == c).sum()) for c in cols)
        return left / rate

    def _sig(self, G, c, x0, y0, x1, y1):
        """appearance of a hazard object: its colour plus the layout of other colours inside its bbox
        (a facing dot, a marking) -- enemies that look different may behave differently."""
        bg = self._bg(G); parts = []
        for yy in range(y0, y1 + 1):
            for xx in range(x0, x1 + 1):
                v = int(G[yy, xx])
                if v != c and v != bg:
                    parts.append((xx - x0, yy - y0, v))
        return (c, tuple(sorted(parts)))

    def _hazards(self, G):
        out = []
        for c in self.hazard_colours:
            for (x0, y0, x1, y1, n) in _components(G, c):
                out.append((self._sig(G, c, x0, y0, x1, y1), x0, y0))
        return out

    def _deadly(self, q, hazards, key=None):
        for (sig, x0, y0) in hazards:
            if self._auto_predictable(sig[0]):
                continue                                          # its motion is predicted; the offset rule is superseded
            off = (q[0] - x0, q[1] - y0)
            for rule in self.death_rel:
                if rule[0] == sig and rule[1] == off[0] and rule[2] == off[1] and (rule[3] is None or key is None or rule[3] == key):
                    return True
        return False

    def _frontier_path(self, G, start):
        """Dijkstra to the nearest lattice cell with an untested outgoing edge (exploration)."""
        h, w = G.shape; pw, ph = self._player_size(G); hz = self._hazards(G)
        dist = {start: 0.0}; prev = {}; pq = [(0.0, start)]
        while pq:
            d, p = heapq.heappop(pq)
            if d > dist.get(p, 1e9):
                continue
            for k, (dx, dy) in self.vec.items():
                if (p, k) in self.death_edges or (p, k) in self.blocked_edges:
                    continue
                q = (p[0] + dx, p[1] + dy)
                if q in self.death_cells or not self._in_bounds(q, pw, ph, w, h) or self._deadly(q, hz, key=k):
                    continue
                cx, cy = p[0] + pw // 2, p[1] + ph // 2
                dest = self._colour_at(G, cx + dx, cy + dy); mid = self._colour_at(G, cx + dx // 2, cy + dy // 2)
                mv, bl = self.pass_tab.get((k, dest, mid), [0, 0])
                if self._collides(G, p, q, self.attempt_t + 1 + int(d)):
                    continue                                      # a predicted autonomous object will be there
                if (p, k) not in self.tested and not (bl > 0 and mv == 0):   # untested edge: go here and try it
                    path = [k]; r = p
                    while r != start:
                        r, kk = prev[r]; path.append(kk)
                    return path[::-1]
                if bl > 0 and mv == 0:
                    continue
                nd = d + 1.0
                if nd < dist.get(q, 1e9):
                    dist[q] = nd; prev[q] = (p, k); heapq.heappush(pq, (nd, q))
            if len(dist) > 5000:
                break
        return None

    def _overlap(self, G, target):
        c, x0, y0, x1, y1, n = target
        ppos = self._player_pos(G)
        if ppos is None:
            return 0.0
        pw, ph = self._player_size(G)
        ix = max(0, min(ppos[0] + pw, x1 + 1) - max(ppos[0], x0)); iy = max(0, min(ppos[1] + ph, y1 + 1) - max(ppos[1], y0))
        return ix * iy / max(1, min(pw * ph, (x1 - x0 + 1) * (y1 - y0 + 1)))

    def _goal_cell(self, target, G):
        """lattice cell (multiple of the step from the player's position) that best overlaps the target."""
        c, x0, y0, x1, y1, n = target
        ppos = self._player_pos(G)
        mag = max(abs(v[0]) + abs(v[1]) for v in self.vec.values()) if self.vec else 1
        tw, th = x1 - x0 + 1, y1 - y0 + 1
        pw, ph = self._player_size(G)
        # centre the mover on the target, then snap to the lattice
        gx = x0 + tw // 2 - pw // 2; gy = y0 + th // 2 - ph // 2
        if ppos and mag > 0:
            gx = ppos[0] + round((gx - ppos[0]) / mag) * mag
            gy = ppos[1] + round((gy - ppos[1]) / mag) * mag
        return (gx, gy)

    # ------------------------------------------------------------------ main step
    def choose_action(self, frames, latest):
        G = np.asarray(latest.frame[-1])
        bg = self._bg(G)
        self.keys = [a for a in latest.available_actions if a in KEYS]
        if not self.keys:                                             # click-only game: out of scope, random clicks
            self.step_n += 1
            if 6 in latest.available_actions:
                return GameAction.ACTION6, {"x": self.rng.randrange(64), "y": self.rng.randrange(64)}
            return GameAction.from_id(self.rng.choice(latest.available_actions or [5])), None
        ev = self._learn(G, latest, frames)
        self.step_n += 1
        reason = ""
        key = None
        ppos = self._player_pos(G)
        # ---- probe: press keys until mover + step vectors are known
        if self.phase == "probe":
            if self.vec and self.primary is not None and ppos is not None and self.step_n > 4:
                self.phase = "plan"
            else:
                order = sorted(self.keys, key=lambda k: (self.probe_counts[k], self.rng.random()))
                key = order[0]; self.probe_counts[key] += 1; reason = "probe"
                if sum(self.probe_counts.values()) > MAX_PROBE and not self.vec:
                    reason = "probe(no mover yet)"
        if self._budget_colours():
            self.counter_hist.append((self.attempt_actions, min(int((G == c).sum()) for c in self._budget_colours())))
        if self.phase == "plan" and key is None and ppos is not None and self.path:
            left = self._budget_left(G)
            if left is not None and len(self.path) + 1 > left and self.attempt_actions > 0:
                # the remaining budget cannot carry this plan: restart the level with a full counter
                self.trace.append({"step": self.step_n, "level": self.level, "phase": "reset", "player": list(ppos),
                                   "key": 0, "reason": f"plan {len(self.path)} > budget {left:.0f}: RESET", "events": {"reset": True}})
                self.log(f"[nav] {self.game} s{self.step_n} L{self.level} RESET: plan {len(self.path)} > budget left {left:.0f}")
                self.attempt_actions = 0; self.counter_hist = []; self.path = []; self.target = None
                self.blocked_edges = set()
                self.last = None; self.prev_G = None; self.prev_stats = None
                return GameAction.RESET, None
        if self.phase == "plan" and key is None:
            if ppos is None:
                key = self.rng.choice(self.keys); reason = "player not visible: random"
            else:
                if self.target is not None:
                    gc = self._goal_cell(self.target, G)
                    self.target_steps += 1
                    if ppos == gc or self._overlap(G, self.target) >= 0.5:
                        self.at_target_steps += 1
                    if self.at_target_steps >= 2 or self.target_steps > 3 * max(4, self.target_len) + 10:
                        self.tried_targets.append((self.target[0], self.target[1], self.target[2], self.target[5]))
                        ev["demoted"] = [self.target[0], self.target[1], self.target[2], "reached" if self.at_target_steps >= 2 else "budget"]
                        self.target = None; self.path = []; self.at_target_steps = 0; self.target_steps = 0
                if self.target is None or not self.path:
                    cands = self._candidates(G, bg)
                    chosen = None
                    for t in cands[:MAX_TRIED_TARGETS + 4]:
                        gc = self._goal_cell(t, G)
                        path = self._plan(G, ppos, gc)
                        if path:
                            chosen, self.path = t, path
                            self.target_len = len(path); self.target_steps = 0; self.at_target_steps = 0
                            break
                    self.target = chosen
                    if chosen is not None:
                        reason = f"target {chosen[0]}@({chosen[1]},{chosen[2]}) n={chosen[5]} path {len(self.path)}"
                if self.path:
                    key = self.path.pop(0); reason = reason or "follow path"
                else:
                    fp = self._frontier_path(G, ppos)
                    if fp:
                        self.path = fp[1:]; key = fp[0]; reason = f"explore frontier ({len(fp)})"
                    else:
                        safe = [k for k in self.keys if (ppos, k) not in self.death_edges] or self.keys
                        key = self.rng.choice(safe); reason = "no plan: random(safe)"
        if key is None:
            key = self.rng.choice(self.keys); reason = "fallback random"
        # remember what we attempted, for learning on the next frame
        dest_cell = None; dest_c = mid_c = None
        if ppos is not None and key in self.vec:
            dx, dy = self.vec[key]; dest_cell = (ppos[0] + dx, ppos[1] + dy)
            dest_c, mid_c = self._edge_features(G, ppos, key)
        self.last = (key, ppos, dest_cell, dest_c, mid_c)
        if ppos is not None:
            self.tested.add((ppos, key))
        self.prev_G = G; self.prev_stats = _colour_stats(G, bg)
        self.level_actions[self.level] += 1
        self.attempt_actions += 1
        rec = {"step": self.step_n, "level": self.level, "phase": self.phase, "player": list(ppos) if ppos else None,
               "key": key, "reason": reason, "target": list(self.target) if self.target else None,
               "path_left": len(self.path), "vec": {k: list(v) for k, v in self.vec.items()},
               "deaths": self.deaths, "events": ev}
        self.trace.append(rec)
        if ev or self.step_n % 10 == 1 or "target" in reason:
            self.log(f"[nav] {self.game} s{self.step_n} L{self.level} {self.phase} p={ppos} key={key} {reason} ev={ev}")
        return GameAction.from_id(key), None
