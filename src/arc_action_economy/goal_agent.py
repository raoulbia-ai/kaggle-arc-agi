"""GoalAgent -- NavAgent plus a relational goal: an ASSIGNMENT of mover placements that covers a
class of static targets (2026-08-30, v2: object-level movers, geometry-based assignment).

Generic vocabulary, no game-specific constants.  Everything is acquired in-episode:

  * MOVERS are pixel sets that translate together under a key.  A move's pixel set is the set of
    pixels consistent with the estimated shift; identity is by GEOMETRY: the set is matched to a
    known mover's canonical mask (translation fit) at the dead-reckoned position; unmatched sets
    become new movers.  Colour is a feature, never the identity, so several movers may share a
    colour and a mover may have several colours.  A mover's canonical mask keeps the relative
    pixels seen on >= half of its moves (static same-colour pixels along a move line pass the
    shift test only on the few moves along that line).  A mover is trusted once it has moved
    along both axes.
  * STEP VECTOR of a key = the shift that best explains the changed pixels (search |v| <= 8),
    independent of colours.
  * CONTROL STATE: any available non-key action is tried as a mover switch; the press -> mover
    order is learned; all movers are discovered by cycling until a known mover recurs.
  * STATIC LAYER = the frame everywhere except under a known mover placement (kept from before).
  * TARGET CLASSES = groups of static-layer components by (colour, size bucket), HUD excluded.
    Hypothesis: the goal is to cover every member of ONE class with mover placements.  Classes are
    tried largest-feasible first; a class confirmed by a level-up is tried first afterwards.
  * COMPATIBILITY: if "shares a colour with the mover" partitions the class non-trivially it is
    used as a filter (re86 levels 1-2); otherwise every member is compatible with every mover and
    geometry alone decides (re86 level 3).
  * ASSIGNMENT: for each trusted mover the distinct target subsets its mask can cover from lattice
    positions (nearest position per subset); exhaustive search over one subset per mover whose
    union is the whole class; ranked by (double coverage, total lattice distance); executed in
    rank order; a level-up confirms, "all placed and nothing happens" moves to the next ranked
    assignment.  One mover + one target reduces to REACH (tu93); colour-partitioned classes reduce
    to per-mover cover-all (re86 1-2).
  * Navigation, passability, death edges, hazard signatures, budget and RESET are inherited.
  * CLICK GAMES (no keys, ACTION6 available): the same movers, classes and assignment search under
    a learned click control model (pointer, coupling, presses, clickability, obstacles) -- see
    click_control.ClickMixin; placements for click movers centre the mask on a member's footprint.

Trace: one dict per action in self.trace; assignment decisions are logged with their ranking.
"""
from __future__ import annotations

import collections
import itertools
import os

import numpy as np
from arcengine import GameAction

from .click_control import ClickMixin, _hud_component
from .nav_agent import KEYS, NavAgent, _colour_stats, _components

ABL_NO_COVER = os.getenv("ARC_GOAL_NO_COVER") == "1"          # never form the assignment hypothesis (F35 policy only)
ABL_NO_COMPAT = os.getenv("ARC_GOAL_NO_COMPAT") == "1"        # ignore colour compatibility (geometry only)
ABL_NO_TRANSFER = os.getenv("ARC_GOAL_NO_TRANSFER") == "1"    # forget the confirmed class at level-up
ABL_COLOUR_MOVERS = os.getenv("ARC_GOAL_COLOUR_MOVERS") == "1"  # identity by colour (v1 behaviour)
ABL_RANDOM_ASSIGN = os.getenv("ARC_GOAL_RANDOM_ASSIGN") == "1"  # random assignment order
ABL_NO_GEOMETRY = os.getenv("ARC_GOAL_NO_GEOMETRY") == "1"    # assignment ignores coverage geometry (any placement)
ABL_NO_AVATAR = os.getenv("ARC_GOAL_NO_AVATAR") == "1"        # F43 ablation: poses treated as independent movers
ABL_NO_FIT = os.getenv("ARC_GOAL_NO_FIT") == "1"              # F46 ablation: no fit (void-fill) placement candidates
ABL_NO_POSE_CYCLE = os.getenv("ARC_GOAL_NO_POSE_CYCLE") == "1"  # F46 ablation: no in-place pose cycling on placed-no-effect
ABL_NO_CARRY = os.getenv("ARC_GOAL_NO_CARRY") == "1"          # F49 ablation: no attach/carry/dock vocabulary
ABL_NO_XM = os.getenv("ARC_GOAL_NO_EXPLORE_MGR") == "1"       # F54 ablation: no exploration manager (stall bursts)
XM_STALL = 80        # actions without a NEW (budget-masked) board state before a probe burst
XM_BURST = 10        # probe actions per burst
XM_FIRST = os.getenv("ARC_GOAL_EXPLORE_FIRST") == "1"       # F61: v0-style breadth-before-commitment prelude
XM_FIRST_BUDGET = 24  # max prelude actions; ends earlier once every legal channel is exercised twice
XM_LLM = os.getenv("ARC_GOAL_LLM") == "1"                     # F55 B-arm: frozen-LLM semantic escalation at repeated stalls
XM_LLM_EVERY = 3     # escalate at every 3rd sterile burst
XM_LLM_MAX = 2       # escalations per game
XM_LLM_URL = os.getenv("ARC_GOAL_LLM_URL", "http://localhost:11434/api/generate")
XM_LLM_MODEL = os.getenv("ARC_GOAL_LLM_MODEL", "qwen2.5:7b-instruct")
MAX_PLACE_STEPS = 80
MAX_SUBSETS = 60
MAX_SHIFT = 8


def _shift_pixels(prev_G, G, v, colours=None):
    """pixels p (non-background of G) with G[p] == prev_G[p - v]; restricted to `colours` if given."""
    h, w = G.shape
    dx, dy = v
    m = np.zeros_like(G, bool)
    ys0, ys1 = max(0, dy), h + min(0, dy)
    xs0, xs1 = max(0, dx), w + min(0, dx)
    m[ys0:ys1, xs0:xs1] = prev_G[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx] == G[ys0:ys1, xs0:xs1]
    if colours is not None:
        m &= np.isin(G, list(colours))
    return m


def _components8(G, colour):
    """8-connected components of one colour: list of (x0, y0, x1, y1, n, cells)."""
    mask = G == colour
    seen = np.zeros_like(mask, bool)
    comps = []
    h, w = mask.shape
    ys, xs = np.where(mask)
    for x0, y0 in zip(xs.tolist(), ys.tolist()):
        if seen[y0, x0]:
            continue
        stack = [(x0, y0)]; seen[y0, x0] = True; cells = []
        while stack:
            cx, cy = stack.pop(); cells.append((cx, cy))
            for nx in (cx - 1, cx, cx + 1):
                for ny in (cy - 1, cy, cy + 1):
                    if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; stack.append((nx, ny))
        xs_ = [c[0] for c in cells]; ys_ = [c[1] for c in cells]
        comps.append((min(xs_), min(ys_), max(xs_), max(ys_), len(cells), set(cells)))
    return comps


def _merge_dots(comps, max_dot=3, gap=2):
    """dots (<= max_dot px) within Chebyshev distance `gap` of each other form one dotted shape."""
    dots = [c for c in comps if c[4] <= max_dot]
    rest = [c for c in comps if c[4] > max_dot]
    groups = []
    for x0, y0, x1, y1, n, cells in dots:
        near = [g for g in groups if any(abs(x - qx) <= gap and abs(y - qy) <= gap for (x, y) in cells for (qx, qy) in g)]
        merged = set(cells)
        for g in near:
            merged |= g; groups.remove(g)
        groups.append(merged)
    for g in groups:
        xs = [p[0] for p in g]; ys = [p[1] for p in g]
        rest.append((min(xs), min(ys), max(xs), max(ys), len(g), g))
    return rest


def _is_marking(S, cells, bg):
    """a tiny component every 4-neighbour of which is a non-background pixel of another colour."""
    h, w = S.shape
    for x, y in cells:
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if (nx, ny) in cells:
                continue
            if not (0 <= nx < w and 0 <= ny < h) or int(S[ny, nx]) == bg:
                return False
    return True


def _footprint(cells, bbox):
    """cells plus the pixels they enclose (cells on both sides along x and along y): a hollow outline is
    covered by fitting into it; a solid shape's footprint is itself."""
    x0, y0, x1, y1 = bbox
    rows = collections.defaultdict(list); cols = collections.defaultdict(list)
    for x, y in cells:
        rows[y].append(x); cols[x].append(y)
    fp = set(cells)
    for y in range(y0, y1 + 1):
        xs = rows.get(y)
        if not xs or len(xs) < 2:
            continue
        lo, hi = min(xs), max(xs)
        for x in range(lo + 1, hi):
            if (x, y) in fp:
                continue
            ys = cols.get(x)
            if ys and (min(ys) < y or max(ys) > y):                 # closed on both sides along x, on one side along y (a cup)
                fp.add((x, y))
    return fp


class GoalAgent(ClickMixin, NavAgent):
    # ------------------------------------------------------------------ lifecycle
    def reset(self, game_id: str):
        super().reset(game_id)
        self.static = None
        self.slots: list[dict] = []            # movers: {mask, anchor, colours, rel_count, nmask, axes, moves, placed}
        self.active: int | None = None
        self.switch_pending = False
        self.switch_from = None
        self.order: dict[int, int] = {}
        self.discovered: set[int] = set()      # movers with a mature mask (4+ moves, both axes)
        self.seen_level: set[int] = set()      # movers that have moved on this level (anchored)
        self.discovery_done = False
        self.n_switch = 0
        self.hyp = "assign" if not ABL_NO_COVER else "reach"
        self.confirmed_class = None            # (colour, size bucket) of the class covered at a level-up
        self.confirmed_compat = 0.0            # ... and the colour compatibility of the movers that covered it
        self.assign_compat = 0.0
        self.cover_failed = False
        self.assignments: list = []            # ranked list of {slot: pos}
        self.assign_idx = 0
        self.assign_class = None
        self.place_steps = 0
        self.wait_steps = 0
        self.last_key = None; self.last_key_any = None
        self._learn_frame = None; self._learn_ev = {}
        self.attempted_assign = set()
        self.vec_hist = collections.defaultdict(collections.Counter)   # key -> Counter of estimated shifts
        self.carry = {"attach_key": None, "member_sig": None, "cells": None, "rel": None,
                      "pending_press": None, "contact_obj": None, "contact_tried": {},
                      "carrying": False, "delivered": set(), "delivered_cells": set(),
                      "dock_fp": None, "confirm": None, "contact_seen": False, "dance_n": {}}
        self.pose_edges = set()                # (from, to) switch transitions where the old mover VANISHED
        self.pose_maybe = set()                # switch transitions whose vanish status was unevaluable (no anchor)
        self.avatar = {}                       # slot -> avatar group id: movers that REPLACE each other under the
                                               # switch (the old one vanishes) are poses of one object (F43)
        self.avatar_centre = {}                # group id -> last known centre of the group's object
        self.switch_probe_tried = set()        # keys tried since the last switch
        self.futile_probes = 0                 # F62: consecutive anchor-less characterisation probes
        self.blocked_run = 0                   # F64: consecutive fully-blocked movement attempts
        self.blocked_keys = set()              # F64: distinct keys blocked in the current run
        self.lvl_resets = 0                    # F64: voluntary level resets used on this level
        self._lvl_reset_level = -1
        # ---- exploration manager (F54): global novelty ledger + stall-triggered probe bursts
        self.xm_hashes = set()                 # budget-masked board states seen this game
        self.xm_step = 0
        self.xm_last_new = 0                   # xm_step when a new state was last seen
        self.xm_prev = None                    # (state hash, action signature) awaiting inertness check
        self.xm_inert = set()                  # (state hash, action signature) pairs proven to change nothing
        self.xm_burst = 0                      # probe actions left in the current burst
        self.xm_chan_used = collections.Counter()   # action channel -> times used (policy + probes)
        self.xm_events = 0                     # bursts triggered this game
        self.xm_first_done = not XM_FIRST      # F61 prelude: pending until every channel is sampled
        # ---- F55 second clock: evidence growth.  Ambient/autonomous board churn keeps minting new
        # raw states (clock 1 never stalls), but it grows none of the agent's own learned-evidence
        # structures.  Clock 2 resets only when a high-water mark below increases: something was
        # LEARNED or newly reached, not merely seen.
        self.xm2_hw = None                     # tuple of high-water marks
        self.xm2_last_new = 0                  # xm_step when evidence last grew
        self.xm2_cells = set()                 # (slot colour-key independent) mover cells ever occupied
        # ---- F55 frozen-LLM semantic escalation (B-arm only, ARC_GOAL_LLM=1)
        self.xm_llm_n = 0                      # escalations used
        self.xm_llm_burst0 = None              # levels at the burst that started the sterile streak
        self.xm_probe_queue = []               # compiled LLM probes: (action id, data, tag)
        # ---- F65/F67 (2026-09-06, from the cd82-L2 branch sprint): composite click->interact
        # probes and per-level macro memory.
        self.ci_bursts = 0                     # F65: bursts since the last composite sweep
        self.f67_rec = []                      # F67: (aid, data) executed since the current level began
        self.macro_store = {}                  # F67: level index -> completed from-entry macro (per game)
        self._f67_level = 0
        mf = os.getenv("ARC_MACRO_FILE")
        if mf and os.path.exists(mf):
            import json as _json
            self.macro_store = {int(k): [(a, d) for a, d in v]
                                for k, v in _json.load(open(mf)).items()}
        self.macro_played = set()              # level indices already replayed this run
        # ---- F70 (2026-09-07): RESET-retry attempt loop.  Levels restart deterministically at
        # entry (proven cd82; RESET is always legal), so a stalled level can be attacked the way
        # the clone harness attacks it: randomized attempt cycles [RESET, arm, wander, composite
        # sweep], fresh rng each time.  The winning cd82-L2 branch was exactly such a cycle.
        self.att_active = False
        self.att_n = 0
        self.att_phase = "wander"
        self.att_cool = 0                      # xm_step before which the loop must not (re)start
        self.f71_prev = {}                     # F71: previous masks of the rare classes
        self.f71_new = {}                      # F71v2: accumulated new cells (bounded expiry)
        self.f72_pokes = 0                     # F72: induction clicks used this level
        self.f72_sites = set()                 # F72: remembered device-class footprint cells
        self.f73_tiles = []                    # F73: pending tile circuit
        self.f73_nav = 0
        self.f73_circuits = 0
        self.f73_click = None
        self.f71_rare = []
        self.f71_fired = 0
        self.f71_pose_i = 0
        self._last_lu_xmstep = 0
        self.xm_llm_log = []                   # packets / responses / probe outcomes (audit trail)
        self.xm_probe_pre = None               # (grid, tag) before the probe being evaluated
        self._click_reset()

    def _controlled_colours(self):
        """colours of things this agent moves: the mover slots and the parent's primary.  NOT the parent's
        whole player_colours set: an autonomous object that moves on every displacement accumulates the same
        move counts as the player and would poison the set by level 6 (F42)."""
        cols = {self.primary} if self.primary is not None else set()
        for sl in self.slots:
            cols |= sl["colours"]
        return cols or set(self.player_colours)

    # ------------------------------------------------------------------ mover geometry
    def _own_geometry(self):
        return (not self.cover_failed and self.hyp == "assign" and self.active is not None
                and self.active in self.discovered and self.slots[self.active]["anchor"] is not None)

    def _player_pos(self, G):
        if self._own_geometry():
            return self.slots[self.active]["anchor"]
        return super()._player_pos(G)

    def _player_size(self, G):
        if self._own_geometry():
            m = self.slots[self.active]["mask"]
            return (max(dx for dx, dy in m) + 1, max(dy for dx, dy in m) + 1)
        return super()._player_size(G)

    def _mover_colours_all(self):
        cols = set()
        for s in self.slots:
            cols |= s["colours"]
        return cols if cols else set(self.player_colours)

    def _under_mask(self, shape):
        m = np.zeros(shape, bool)
        for s in self.slots:
            if s["anchor"] is not None:
                for dx, dy in s["mask"]:
                    x, y = s["anchor"][0] + dx, s["anchor"][1] + dy
                    if 0 <= x < shape[1] and 0 <= y < shape[0]:
                        m[y, x] = True
        return m

    def _update_static(self, G):
        if self.static is None:
            self.static = G.copy(); return
        under = self._under_mask(G.shape)
        if not under.any():
            mov = self._mover_colours_all()
            if not mov:
                self.static = G.copy(); return
            under = np.isin(G, list(mov))
        self.static = np.where(under, self.static, G)

    def _fit(self, pix, mask, near=None):
        """best translation of `mask` onto pixel set `pix`: (anchor, overlap)."""
        if not pix or not mask:
            return None, 0
        cands = []
        if near is not None:
            cands.append(near)
        xs = [p[0] for p in pix]; ys = [p[1] for p in pix]
        cands.append((min(xs), min(ys)))
        ml = list(mask)[:50]; pl = list(pix)[:20]
        for (dx, dy) in ml:
            for (px, py) in pl:
                cands.append((px - dx, py - dy))
        best, best_n = None, -1
        seen = set()
        for a in cands:
            if a in seen:
                continue
            seen.add(a)
            n = sum(1 for (dx, dy) in mask if (a[0] + dx, a[1] + dy) in pix)
            if n > best_n:
                best, best_n = a, n
        return best, best_n

    def _moved_components(self, m, diff):
        """8-connected components of mask m that contain at least one changed pixel (static structures
        lying along the move direction are shift-consistent but unchanged and unconnected to change)."""
        h, w = m.shape
        seen = np.zeros_like(m, bool); out = set()
        ys, xs = np.where(m)
        for x0, y0 in zip(xs.tolist(), ys.tolist()):
            if seen[y0, x0]:
                continue
            stack = [(x0, y0)]; seen[y0, x0] = True; comp = []; changed = False
            while stack:
                x, y = stack.pop(); comp.append((x, y))
                if diff[y, x]:
                    changed = True
                for nx in (x - 1, x, x + 1):
                    for ny in (y - 1, y, y + 1):
                        if 0 <= nx < w and 0 <= ny < h and m[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; stack.append((nx, ny))
            if changed:
                out.update(comp)
        return out

    def _estimate_shift(self, prev_G, G, bg):
        """the shift that best explains the changed pixels; None if nothing changed."""
        diff = prev_G != G
        n_diff = int(diff.sum())
        if n_diff == 0:
            return None
        cand = diff & (G != bg)
        hud = set(self._budget_colours()) | set(self._auto_hazards())
        if hud:
            cand &= ~np.isin(G, list(hud)) & ~np.isin(prev_G, list(hud))
        n_diff = int(cand.sum())
        if n_diff == 0:
            return None
        best, best_n, best_score = None, 0, -10 ** 9
        h, w = G.shape
        hist = self.vec_hist.get(self.last_key)
        known = {hist.most_common(1)[0][0]} if hist else set()
        known_w = 4 if (hist and hist.most_common(1)[0][1] >= 2) else 3
        # the engine's key convention (1 up, 2 down, 3 left, 4 right) is a prior; the learned history
        # overrides it once two moves agree
        conv = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}.get(self.last_key)
        S = self.static
        for dx in range(-MAX_SHIFT, MAX_SHIFT + 1):
            for dy in range(-MAX_SHIFT, MAX_SHIFT + 1):
                if dx == 0 and dy == 0:
                    continue
                m = _shift_pixels(prev_G, G, (dx, dy)) & cand
                n = int(m.sum())
                if n == 0:
                    continue
                # pixels whose SOURCE also changed (the object left there): a phantom shift onto a
                # periodic static structure explains arrivals but not departures
                src = np.zeros_like(m)
                ys0, ys1 = max(0, dy), h + min(0, dy); xs0, xs1 = max(0, dx), w + min(0, dx)
                src[ys0:ys1, xs0:xs1] = diff[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
                both = int((m & src).sum())
                # departure sites: a real move leaves the remembered static colour behind; a phantom
                # shift of a static structure leaves a foreign non-background colour behind
                dep_ok = dep_bad = 0
                if S is not None:
                    ys_m, xs_m = np.where(m & src)                # only departures that actually changed
                    for x, y in zip(xs_m.tolist(), ys_m.tolist()):
                        qx, qy = x - dx, y - dy
                        if 0 <= qx < w and 0 <= qy < h:
                            g = int(G[qy, qx]); st = int(S[qy, qx])
                            if g == st or g == bg:
                                dep_ok += 1
                            elif st != g and int(prev_G[qy, qx]) == st:
                                dep_bad += 1
                cbonus = 0
                if conv is not None:
                    dot = dx * conv[0] + dy * conv[1]
                    cbonus = 3 if dot > 0 else (-3 if dot < 0 else 0)
                score = 2 * both + n + (known_w if (dx, dy) in known else 0) + dep_ok - 2 * dep_bad + cbonus
                if score > best_score:
                    best, best_n, best_score = (dx, dy), n, score
        return best if best_n >= max(3, 0.3 * n_diff) else None

    # ------------------------------------------------------------------ learning
    def _learn(self, G, latest, frames):
        if self._learn_frame == len(frames):
            return self._learn_ev
        prev_G = self.prev_G
        ev = self._learn_core(G, latest, frames)
        self._learn_frame = len(frames)
        try:
            self._track_auto(G, prev_G, ev)                     # autonomous objects first: their pixels are not the mover's
            self._learn_goal(G, latest, frames, ev, prev_G)
        finally:
            self._learn_ev = ev
        return ev

    def _learn_goal(self, G, latest, frames, ev, prev_G):
        bg = self._bg(G)
        if "level_up" in ev:
            self.blocked_run = 0; self.blocked_keys = set()   # F64
            if self.hyp == "assign" and not self.cover_failed and self.assign_class is not None and not ABL_NO_TRANSFER:
                self.confirmed_class = self.assign_class; ev["confirmed_class"] = list(self.assign_class)
                self.confirmed_compat = self.assign_compat
                ev["confirmed_assignment"] = {int(k): list(v) for k, v in (self.assignments[self.assign_idx].items() if self.assignments else [])}
            for s in self.slots:
                s["placed"] = False; s["anchor"] = None; s["axes"] = set(); s["probe_keys"] = []; s["start_anchor"] = None
            self.cover_failed = False; self.assignments = []; self.assign_idx = 0; self.assign_class = None
            self.place_steps = 0; self.wait_steps = 0; self.n_switch = 0
            self.static = None; self.switch_pending = False; self.switch_from = None
            self.carry.update({"cells": None, "rel": None, "pending_press": None, "contact_obj": None,
                               "carrying": False, "delivered": set(), "delivered_cells": set(),
                               "dock_fp": None, "confirm": None, "dance_n": {}})
            self.order = {}; self.seen_level = set(); self.discovery_done = False; self.attempted_assign = set()
            self._click_level_reset(); self._objs_cur = None
            self._update_static(G)
            return ev
        died = len(frames) >= 2 and "GAME_OVER" in str(frames[-2].state)
        if "death_edge" in ev or "budget_death" in ev or prev_G is None or died:
            self.blocked_run = 0; self.blocked_keys = set()   # F64
            if died and self.last_key_any == 6 and self.last_click is not None:
                self._learn_click_death(prev_G, self.last_click); ev["death_click"] = list(self.last_click)
            for s in self.slots:
                s["anchor"] = None
                sa = s.get("start_anchor")
                if died and sa is not None and s["mask"]:
                    n_ok = sum(1 for dx, dy in s["mask"] if 0 <= sa[0] + dx < G.shape[1] and 0 <= sa[1] + dy < G.shape[0]
                               and int(G[sa[1] + dy, sa[0] + dx]) in s["colours"])
                    if n_ok >= 0.8 * len(s["mask"]):
                        s["anchor"] = sa; ev.setdefault("re_anchored", []).append(sa)
            self.assignments = []
            self.coupling_stale = True; self._objs_cur = None; self.pending = {}; self.attempted_assign = set()
            for s in self.slots:
                s["placed"] = False
            self._update_static(G)
            return ev
        if self.last_key_any == 6 and self.last_click is not None:
            self._learn_click(G, prev_G, self.last_click, ev, latest.frame)
        if self.last_key in KEYS:
            parent_moved = "moved" in ev
            v = self._estimate_shift(prev_G, G, bg)
            feat = (self.last[0], self.last[3], self.last[4]) if self.last is not None else (None, None, None)
            if v is None:
                ev.pop("moved", None); ev["blocked"] = True
                self.blocked_run += 1          # F64
                self.blocked_keys.add(self.last_key)
                self.path = []
                if self.last is not None and self.last[1] is not None:
                    self.blocked_edges.add((self.last[1], self.last[0]))
                if parent_moved and feat[1] is not None:          # the parent counted a move: correct it
                    self.pass_tab[feat][0] = max(0, self.pass_tab[feat][0] - 1); self.pass_tab[feat][1] += 1
            else:
                self.blocked_run = 0; self.blocked_keys = set()   # F64
                if ev.get("moved") != v:
                    ev["moved"] = v; ev.pop("blocked", None)
                if not parent_moved and feat[1] is not None:
                    self.pass_tab[feat][1] = max(0, self.pass_tab[feat][1] - 1); self.pass_tab[feat][0] += 1
                self.vec_hist[self.last_key][v] += 1
                v_mode = self.vec_hist[self.last_key].most_common(1)[0][0]
                if True:
                    self.vec[self.last_key] = v_mode
                    mag = max(abs(v[0]), abs(v[1]))
                    for k, d in ((1, (0, -mag)), (2, (0, mag)), (3, (-mag, 0)), (4, (mag, 0))):
                        self.vec.setdefault(k, d)
                pix_m = _shift_pixels(prev_G, G, v) & (G != bg)
                excl = set(self._budget_colours()) | set(self._auto_hazards())
                if excl:
                    pix_m &= ~np.isin(G, list(excl)) & ~np.isin(prev_G, list(excl))   # not an autonomous object, not uncovered by one
                diff = prev_G != G
                if self.static is not None:
                    ctrl = self._controlled_colours()
                    stat_ok = ~np.isin(self.static, list(ctrl)) if ctrl else np.ones_like(diff)
                    pix_m &= ~(diff & (G == self.static) & stat_ok)     # returned to remembered non-mover static: a departure, not an arrival
                pix = self._moved_components(pix_m, diff)
                if pix:
                    lead = {p for p in pix if diff[p[1], p[0]]}
                    self._attribute_move(G, pix, lead, v, ev)
        self._update_static(G)
        return ev

    def _attribute_move(self, G, pix, lead, v, ev):
        """which mover moved?  Identity from the LEADING EDGE (pixels that changed to the mover's
        colours): a static structure lying along the move is shift-consistent but never changes, so
        it cannot vote.  A known mask explains the move if, placed at the dead-reckoned position (or
        the best translation when the position is unknown), it contains most of the leading edge."""
        cols = {int(G[y, x]) for x, y in pix}
        i = None
        lead = lead or pix
        frame_read = None
        replaced_in_place = False
        vanish_unknown = self.switch_pending and self.active is not None and (
            self.slots[self.active]["anchor"] is None or not self.slots[self.active]["mask"])
        if self.switch_pending and self.active is not None:
            # a pose REPLACEMENT removes the old pose from the board; a control REDIRECT (re86) keeps
            # every mover in place.  Measured: after a redirect the old mover is >= 0.94 still at its
            # anchor; after a replacement <= 0.53.  Only replacements take the frame-pattern path.
            sa = self.slots[self.active]
            if sa["anchor"] is not None and sa["mask"]:
                a0 = sa["anchor"]; h0, w0 = G.shape
                n_ok = sum(1 for dx, dy in sa["mask"] if 0 <= a0[0] + dx < w0 and 0 <= a0[1] + dy < h0
                           and int(G[a0[1] + dy, a0[0] + dx]) in sa["colours"])
                replaced_in_place = n_ok < 0.7 * len(sa["mask"])
        pose_link_from = None
        if self.switch_pending and replaced_in_place:
            i, frame_read = self._pose_read(G, pix, ev)
        if frame_read is None and ABL_COLOUR_MOVERS:                                        # v1 identity: by colour
            for j, s in enumerate(self.slots):
                if s["colours"] & cols and (s["primary"] in cols):
                    i = j; break
        elif frame_read is None:
            best, best_score = None, 0.0
            if (self.active is not None and not self.switch_pending and self.slots[self.active]["anchor"] is not None
                    and self.slots[self.active]["mask"]):
                s = self.slots[self.active]
                lead_j = {p for p in lead if int(G[p[1], p[0]]) in s["colours"]} or lead
                a = (s["anchor"][0] + v[0], s["anchor"][1] + v[1])
                placed = {(a[0] + dx, a[1] + dy) for dx, dy in s["mask"]}
                ov = len(lead_j & placed)
                if ov >= 0.8 * min(len(lead_j), len(s["mask"])) and ov >= 0.5 * len(lead_j):
                    best, best_score = self.active, 2.0
            order = sorted(range(len(self.slots)), key=lambda j: (0 if self.slots[j]["anchor"] is not None else 1))
            for j in (order if best is None else []):
                s = self.slots[j]
                if not s["mask"] or (self.switch_pending and j == self.active):
                    continue
                lead_j = {p for p in lead if int(G[p[1], p[0]]) in s["colours"]} or lead
                near = None if s["anchor"] is None else (s["anchor"][0] + v[0], s["anchor"][1] + v[1])
                if near is None and j in self.avatar and self.avatar[j] in self.avatar_centre:
                    cx0, cy0 = self.avatar_centre[self.avatar[j]]
                    mw0 = max(dx for dx, dy in s["mask"]) + 1; mh0 = max(dy for dx, dy in s["mask"]) + 1
                    near = (cx0 - mw0 // 2 + v[0], cy0 - mh0 // 2 + v[1])   # a pose rotates in place: same centre
                if near is not None:
                    a = near
                else:
                    a, _n = self._fit(lead_j, s["mask"], near=None)
                if a is None:
                    continue
                placed = {(a[0] + dx, a[1] + dy) for dx, dy in s["mask"]}
                ov = len(lead_j & placed)
                expl = ov / max(1, min(len(lead_j), len(s["mask"])))
                present = sum(1 for (x, y) in placed if 0 <= x < G.shape[1] and 0 <= y < G.shape[0] and int(G[y, x]) in s["colours"]) / max(1, len(s["mask"]))
                score = expl + present
                if expl >= 0.8 and ov >= 0.5 * len(lead_j) and present >= 0.6 and score > best_score:
                    best, best_score = j, score
            if best is not None:
                i = best
                ev.setdefault("identity", {})[int(i)] = round(best_score / 2, 2)
        if i is None and frame_read is None and not self.switch_pending and self.active is not None and v != (0, 0):
            # a MOVE that also changes the object's shape (wa30: an orientation strip relocates every
            # step) defeats shift-consistent attribution exactly like a replacement switch: the mover
            # has fully left its anchor and the diff is a partial fragment.  Same evidence, same
            # remedy: the vanish gate, then the full-object pattern read; old and new states are
            # linked as poses of one object.
            sa = self.slots[self.active]
            if sa["anchor"] is not None and sa["mask"]:
                a0 = sa["anchor"]; h0, w0 = G.shape
                n_ok = sum(1 for dx, dy in sa["mask"] if 0 <= a0[0] + dx < w0 and 0 <= a0[1] + dy < h0
                           and int(G[a0[1] + dy, a0[0] + dx]) in sa["colours"])
                if n_ok < 0.7 * len(sa["mask"]):
                    pose_link_from = self.active
                    i, frame_read = self._pose_read(G, pix, ev)
        if i is None:
            src = frame_read[0] if frame_read else pix
            primary = max({int(G[y, x]) for x, y in src}, key=lambda c: sum(1 for x, y in src if G[y, x] == c))
            self.slots.append({"mask": set(), "anchor": None, "colours": set(frame_read[2] if frame_read else cols), "primary": primary,
                               "rel_count": collections.Counter(), "nmask": 0, "axes": set(), "moves": 0, "placed": False,
                               "pose_pattern": frame_read[3] if frame_read else None})
            i = len(self.slots) - 1
            ev["new_mover"] = i
        slot = self.slots[i]
        if pose_link_from is not None and pose_link_from != i:
            self.pose_edges.add((pose_link_from, i))
        slot["colours"] |= (frame_read[2] if frame_read is not None else cols); slot["moves"] += 1; slot["axes"].add(0 if v[0] else 1)
        if self.active != i:
            ev["active_mover"] = i
        if self.switch_pending and self.switch_from is not None and self.switch_from != i:
            self.order[self.switch_from] = i; ev["switch_order"] = [self.switch_from, i]
            if replaced_in_place:
                self.pose_edges.add((self.switch_from, i))
            elif vanish_unknown:
                self.pose_maybe.add((self.switch_from, i))
            prev_s = self.slots[self.switch_from]
            if prev_s["anchor"] is not None and prev_s["mask"]:
                a0 = prev_s["anchor"]
                n_ok = sum(1 for dx, dy in prev_s["mask"] if 0 <= a0[0] + dx < G.shape[1] and 0 <= a0[1] + dy < G.shape[0]
                           and int(G[a0[1] + dy, a0[0] + dx]) in prev_s["colours"])
                if n_ok < 0.5 * len(prev_s["mask"]):
                    g = self.avatar.get(self.switch_from, self.avatar.get(i, min(self.switch_from, i)))
                    self.avatar[self.switch_from] = g; self.avatar[i] = g
                    mw0 = max(dx for dx, dy in prev_s["mask"]) + 1; mh0 = max(dy for dx, dy in prev_s["mask"]) + 1
                    self.avatar_centre[g] = (a0[0] + mw0 // 2, a0[1] + mh0 // 2)
                    prev_s["anchor"] = None; prev_s["placed"] = False
                    ev["avatars"] = [self.switch_from, i, g]
            if i in self.seen_level:
                self.discovery_done = True; ev["discovery_done"] = True
        self.seen_level.add(i)
        if slot["placed"]:
            slot["placed"] = False
        self.active = i; self.switch_pending = False; self.switch_from = None
        # canonical mask by shift-consistency frequency
        near = None if slot["anchor"] is None else (slot["anchor"][0] + v[0], slot["anchor"][1] + v[1])
        if frame_read is not None:
            pix = frame_read[0]; anchor = frame_read[1]
        elif not slot["mask"]:
            anchor = (min(p[0] for p in pix), min(p[1] for p in pix))
        elif near is not None:
            anchor = near
        else:
            anchor, _n = self._fit(lead, slot["mask"], near=None)
            if anchor is None:
                anchor, _n = self._fit(pix, slot["mask"], near=None)
        if anchor is None:
            return
        self._update_mask(slot, pix, anchor, G)
        if len(slot["axes"]) >= 2 and slot["nmask"] >= 4:
            self.discovered.add(i)

    def _update_mask(self, slot, pix, anchor, G):
        """canonical mask by shift-consistency frequency over the mover's moves (>= 60% of them)."""
        slot["nmask"] += 1
        rc = slot["rel_count"]
        for (x, y) in pix:
            rc[(x - anchor[0], y - anchor[1])] += 1
        thr = max(1, int(np.ceil(0.6 * slot["nmask"])))
        mask = {r for r, n in rc.items() if n >= thr}
        if not mask:                                                  # the history disagrees with this observation: restart it
            slot["rel_count"] = rc = collections.Counter((x - anchor[0], y - anchor[1]) for (x, y) in pix); slot["nmask"] = 1
            mask = set(rc)
        mx0 = min(dx for dx, dy in mask); my0 = min(dy for dx, dy in mask)
        if (mx0, my0) != (0, 0):
            slot["rel_count"] = collections.Counter({(dx - mx0, dy - my0): n for (dx, dy), n in rc.items()})
            mask = {(dx - mx0, dy - my0) for dx, dy in mask}; anchor = (anchor[0] + mx0, anchor[1] + my0)
        slot["mask"] = mask; slot["anchor"] = anchor
        if getattr(self, "attempt_t", 0) <= 1 and slot.get("start_anchor") is None and self.last is not None and self.last[0] in KEYS:
            v0 = self.vec.get(self.last[0])
            if v0 is not None:
                slot["start_anchor"] = (anchor[0] - v0[0], anchor[1] - v0[1])
        pc = collections.Counter(int(G[anchor[1] + dy, anchor[0] + dx]) for dx, dy in mask
                                 if 0 <= anchor[0] + dx < G.shape[1] and 0 <= anchor[1] + dy < G.shape[0])
        if pc:
            slot["colours"] = set(pc); slot["pix_colours"] = pc

    # ------------------------------------------------------------------ targets & assignment
    def _target_classes(self, G):
        """static-layer components grouped by (colour, size bucket): {class: [(cells, bbox), ...]}."""
        S = self.static if self.static is not None else G
        bg = self._bg(S); mov = self._mover_colours_all()
        classes = collections.defaultdict(list)
        under = self._under_mask(S.shape)
        conn = self._connector_colours() if self.click_mode else set()
        for c in np.unique(S):
            c = int(c)
            if c == bg or c in self.counter_colours or c in conn or c in self.hud_colours or self._auto_predictable(c):
                continue
            for (x0, y0, x1, y1, n, cells) in _merge_dots(_components8(S, c)):
                if (x1 - x0 + 1) * (y1 - y0 + 1) > 400:
                    continue
                if n <= 3 and (_is_marking(S, cells, bg) or _is_marking(G, cells, bg)):
                    continue                                          # a mark on another object, not a target
                if _hud_component(x0, y0, x1, y1, S.shape[1], S.shape[0]):
                    continue                                          # a bar on the border (HUD)
                if c in mov and under[y0:y1 + 1, x0:x1 + 1].any():
                    continue                                          # a mover piece, not a target
                inner = {int(v) for v in np.unique(S[y0:y1 + 1, x0:x1 + 1]) if int(v) != bg}
                bucket = 0 if n <= 3 else 1 if n <= 12 else 2 if n <= 40 else 3
                classes[(c, bucket)].append((_footprint(cells, (x0, y0, x1, y1)), (x0, y0, x1, y1), inner))
        return classes

    # ------------------------------------------------------------------ carry vocabulary (F49, wa30)
    def _adjacent_recolour(self, G, slot):
        """a static object recoloured IN PLACE (non-bg -> non-bg) in a cluster disjoint from the
        mover but adjacent to it: returns the object cells (flood-filled) or None.  Mover motion
        always passes through bg, so in-place recolours off the placement are contact effects."""
        if self.prev_G is None or slot is None or slot["anchor"] is None or not slot["mask"]:
            return None
        diff = np.argwhere(self.prev_G != G)
        if not len(diff) or len(diff) > 200:
            return None
        bgp = self._bg(self.prev_G); bgn = self._bg(G)
        core = {(int(x), int(y)) for y, x in diff
                if int(self.prev_G[y, x]) != bgp and int(G[y, x]) != bgn}
        if not core:
            return None
        pl = {(slot["anchor"][0] + dx, slot["anchor"][1] + dy) for dx, dy in slot["mask"]}
        # cluster the in-place recolours; a cluster touching the placement is the mover's own state
        clusters = []
        todo = set(core)
        while todo:
            comp = set(); q = [todo.pop()]
            while q:
                x, y = q.pop(); comp.add((x, y))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        p2 = (x + dx, y + dy)
                        if p2 in todo:
                            todo.discard(p2); q.append(p2)
            clusters.append(comp)
        cand = [c for c in clusters if not (c & pl)
                and any(abs(cx - px) <= 3 and abs(cy - py) <= 3 for cx, cy in c for px, py in pl)
                and len(c) >= 3]
        if not cand:
            return None
        core = max(cand, key=len)
        S = self.static if self.static is not None else G
        bg = self._bg(S)
        obj = set(); q = list(core)
        h, w = G.shape
        while q and len(obj) <= 400:
            x, y = q.pop()
            if (x, y) in obj or not (0 <= x < w and 0 <= y < h) or int(S[y, x]) == bg:
                continue
            obj.add((x, y))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    q.append((x + dx, y + dy))
        return obj if obj and len(obj) <= 400 else (core if len(core) >= 3 else None)

    def _learn_carry(self, G, slot, ev):
        """attach = a mode press that recolours an adjacent static object; carrying is confirmed when
        the object co-moves with the mover on the next key move."""
        c = self.carry
        if ABL_NO_CARRY:
            return
        if c["confirm"] is not None and self.last is not None and self.last[0] in KEYS and self.vec.get(self.last[0]):
            v = self.vec[self.last[0]]
            moved = {(x + v[0], y + v[1]) for x, y in c["confirm"]}
            same = sum(1 for (x, y), (x2, y2) in zip(sorted(c["confirm"]), sorted(moved))
                       if 0 <= x2 < G.shape[1] and 0 <= y2 < G.shape[0] and int(G[y2, x2]) == int(self.prev_G[y, x]))
            if same >= 0.8 * len(c["confirm"]):
                c["cells"] = moved; c["carrying"] = True
                if slot is not None and slot["anchor"] is not None:
                    c["rel"] = sorted((x - slot["anchor"][0], y - slot["anchor"][1]) for x, y in moved)
                ev["carry"] = {"attached": len(moved)}
            c["confirm"] = None
        if c["pending_press"] is not None:
            obj = self._adjacent_recolour(G, slot)
            if obj is not None:
                c["attach_key"] = c["pending_press"]
                S = self.static if self.static is not None else G
                sig = (len(obj), tuple(sorted({int(S[y, x]) for x, y in obj})))
                c["member_sig"] = c["member_sig"] or sig
                c["confirm"] = obj
                self.switch_pending = False; self.switch_from = None   # it was an attach, not a switch
                ev["attach"] = {"key": c["attach_key"], "obj": len(obj)}
            c["pending_press"] = None
        elif self.last is not None and self.last[0] in KEYS:
            obj = self._adjacent_recolour(G, slot)
            if obj is not None and not c["carrying"]:
                c["contact_obj"] = obj                                # contact highlight: the board reacted to adjacency
                c["contact_seen"] = True
        if c["carrying"] and c["cells"] and slot is not None and slot["anchor"] is not None and c["rel"]:
            # keep carried cells anchored to the carrier
            c["cells"] = {(slot["anchor"][0] + dx, slot["anchor"][1] + dy) for dx, dy in c["rel"]}

    def _carry_members(self, G):
        """undelivered members matching the attached object's signature, from the static layer."""
        c = self.carry
        if c["member_sig"] is None:
            return []
        S = self.static if self.static is not None else G
        bg = self._bg(S)
        n_sig, cols_sig = c["member_sig"]
        out = []
        for col in cols_sig:
            for (x0, y0, x1, y1, n) in _components(S, col):
                cells = {(int(x) + x0, int(y) + y0) for y, x in zip(*np.where(S[y0:y1 + 1, x0:x1 + 1] == col))}
                obj = set(); q = list(cells)
                h, w = S.shape
                while q and len(obj) <= 400:
                    x, y = q.pop()
                    if (x, y) in obj or not (0 <= x < w and 0 <= y < h) or int(S[y, x]) == bg:
                        continue
                    obj.add((x, y))
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            q.append((x + dx, y + dy))
                if abs(len(obj) - n_sig) <= max(2, n_sig // 4):
                    key = (min(p[0] for p in obj), min(p[1] for p in obj))
                    if key not in c["delivered"] and not (obj & c["delivered_cells"]) and (key, len(obj)) not in out:
                        out.append((key, frozenset(obj)))
        return out

    def _carry_receptacle(self, G, need):
        """the static structure with the largest enclosed void that can hold `need` cells: (void cells) or None."""
        S = self.static if self.static is not None else G
        c = self.carry
        if c["dock_fp"] is None:
            best = None
            for cls, members in self._target_classes(G).items():
                for fp, bbox, inner in members:
                    # the void is the footprint minus the component's OWN cells: an enclosed interior
                    # of another colour (a display, a channel) is where a carried member can go
                    void = {q for q in fp if int(S[q[1], q[0]]) != cls[0]}
                    if len(void) >= 0.5 * need and (best is None or len(void) > len(best[0])):
                        best = (void, frozenset(fp), cls[0])
            if best is None:
                return None
            c["dock_fp"] = (best[1], best[2])
        fp, col = c["dock_fp"]
        void = {q for q in fp if int(S[q[1], q[0]]) != col} - c["delivered_cells"]
        return void or None

    def _carry_policy(self, G, slot, keys, modes, ev):
        """drive the attach/carry/dock task; returns (action, reason) or None to fall through."""
        c = self.carry
        anchor = slot["anchor"]
        if c["carrying"] and c["rel"]:
            void = self._carry_receptacle(G, len(c["rel"]))
            if void:
                best = None
                sx = max((abs(v[0]) for v in self.vec.values()), default=0) or 1
                sy = max((abs(v[1]) for v in self.vec.values()), default=0) or 1
                for gi in range(-16, 17):
                    for gj in range(-16, 17):
                        px, py = anchor[0] + gi * sx, anchor[1] + gj * sy
                        placed = {(px + dx, py + dy) for dx, dy in c["rel"]}
                        vf = len(placed & void)
                        if vf and (best is None or (-vf, abs(gi) + abs(gj)) < (-best[0], best[1])):
                            best = (vf, abs(gi) + abs(gj), (px, py))
                if best:
                    tgt = best[2]
                    if anchor == tgt:
                        if c["attach_key"] in modes:
                            placed = {(tgt[0] + dx, tgt[1] + dy) for dx, dy in c["rel"]}
                            box_corner = (min(p[0] for p in placed), min(p[1] for p in placed))
                            c["carrying"] = False; c["cells"] = None; c["rel"] = None
                            c["delivered"].add(box_corner); c["delivered_cells"] |= placed
                            return self._switch(G, ev, [c["attach_key"]], "carry: release at dock")
                    else:
                        if not self.path:
                            self.path = self._plan(G, anchor, tgt) or []
                        if self.path:
                            return ("PATH", f"carry: to dock {tgt}")
                        # the learned passability may forbid entering the receptacle, but a carried
                        # compound can push in: bump greedily toward the dock and let reality decide
                        ks = [k for k in keys if k in self.vec]
                        if ks:
                            bk = min(ks, key=lambda k: abs(anchor[0] + self.vec[k][0] - tgt[0]) + abs(anchor[1] + self.vec[k][1] - tgt[1]))
                            return ("KEY", bk, f"carry: bump toward dock {tgt}")
            # never cede the turn while carrying: assignments would press the attach key and drop the box
            ks = [k for k in keys if k in self.vec]
            if ks:
                return ("KEY", self.rng.choice(ks), "carry: no dock known, roam")
            return None
        if c["attach_key"] is not None or c["contact_obj"] is not None:
            if c["contact_obj"] is not None and c["contact_obj"] & c["delivered_cells"]:
                c["contact_obj"] = None                              # a delivered member: leave it docked
            if c["contact_obj"] is not None and modes:
                corner = (min(p[0] for p in c["contact_obj"]), min(p[1] for p in c["contact_obj"]))
                tried = c["contact_tried"]
                untried = [m for m in modes if m not in tried.get(corner, set())]
                if c["attach_key"] is not None and c["attach_key"] in modes:
                    untried = [c["attach_key"]]
                if untried:
                    c["pending_press"] = untried[0]
                    tried.setdefault(corner, set()).add(untried[0])
                    c["contact_obj"] = None
                    return self._switch(G, ev, [c["pending_press"]], "carry: press at contact")
                c["contact_obj"] = None
            if c["attach_key"] is not None:
                mem = self._carry_members(G)
                if mem:
                    mem.sort(key=lambda m: abs(m[0][0] - anchor[0]) + abs(m[0][1] - anchor[1]))
                    tx, ty = mem[0][0]
                    if not self.path:
                        self.path = self._plan(G, anchor, (tx, ty)) or []
                    if self.path:
                        return ("PATH", f"carry: to member ({tx},{ty})")
                    return self._face_entry(G, anchor, (tx, ty), keys, "member")
            elif c["contact_seen"] and modes and not self.assignments and c.get("tour_n", 0) < 40:
                # interaction discovery: the board reacts to face-on contact but the activating press is
                # unknown -- tour the small static objects, entering each face-on (bounded per object)
                tgt = self._touch_candidate(G, anchor)
                if tgt is not None:
                    c["tour_n"] = c.get("tour_n", 0) + 1
                    if not self.path:
                        self.path = self._plan(G, anchor, tgt) or []
                    if self.path:
                        return ("PATH", f"carry: touch tour ({tgt[0]},{tgt[1]})")
                    return self._face_entry(G, anchor, tgt, keys, "touch")
        return None

    def _face_entry(self, G, anchor, tgt, keys, why):
        """final approach must point AT the target (the marked edge is the active contact face,
        F50): step toward it; if the last action was already that toward-step (flush, no contact),
        back off and re-enter.  Bounded per target corner."""
        c = self.carry
        n = c["dance_n"].get(tgt, 0)
        if n > 8:
            tried = c["contact_tried"].setdefault(tgt, set())
            tried.update(k for k in range(20))                       # give up on this corner
            return None
        c["dance_n"][tgt] = n + 1
        ks = [k for k in keys if k in self.vec]
        if not ks:
            return None
        def d_after(k):
            v = self.vec[k]
            return abs(anchor[0] + v[0] - tgt[0]) + abs(anchor[1] + v[1] - tgt[1])
        kt = min(ks, key=d_after)
        step = max(max(abs(v[0]), abs(v[1])) for v in self.vec.values())
        near = abs(anchor[0] - tgt[0]) + abs(anchor[1] - tgt[1]) <= 3 * step
        if near and self.last is not None and self.last[0] == kt:
            ka = max(ks, key=d_after)
            return ("KEY", ka, f"carry: back off for face-on re-entry ({why})")
        return ("KEY", kt, f"carry: face-on entry ({why})")

    def _touch_candidate(self, G, anchor):
        """nearest small static object not yet exhausted by contact presses/dances."""
        S = self.static if self.static is not None else G
        bg = self._bg(S)
        msz = max(len(self.slots[self.active]["mask"]), 4) if self.active is not None else 16
        best = None
        for col in np.unique(S):
            col = int(col)
            if col == bg or col in self.counter_colours:
                continue
            for (x0, y0, x1, y1, n) in _components(S, col):
                if n > 4 * msz or (x1 - x0 + 1) * (y1 - y0 + 1) > 8 * msz:
                    continue
                corner = (x0, y0)
                tried = self.carry["contact_tried"].get(corner, set())
                if len(tried) >= 8:
                    continue
                d = abs(x0 - anchor[0]) + abs(y0 - anchor[1])
                if best is None or d < best[0]:
                    best = (d, corner)
        return best[1] if best else None

    def _pose_read(self, G, pix, ev):
        """F45c full-object frame read + coloured-pattern identity, for shape-discontinuous
        transitions (a switch replacing the pose, or a move that also changes the shape): the object
        is the flood-fill of the frame's non-bg cells from the arrived pixels (the diff alone is
        partial -- shared pixels never enter it), bounded against ballooning; identity is the
        translation-invariant coloured pattern, never per-colour components or bare shape.  Colours
        come from the object's own cells only (absorbing changed neighbours is how board colours
        contaminated mover identity in F44).  Returns (matched slot or None, frame_read or None)."""
        bg = self._bg(G)
        arrived = {p for p in pix if int(G[p[1], p[0]]) != bg}
        h, w = G.shape
        cells = set(); q = list(arrived)
        while q and len(cells) <= 900:
            x, y = q.pop()
            if (x, y) in cells or not (0 <= x < w and 0 <= y < h) or int(G[y, x]) == bg:
                continue
            cells.add((x, y))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    q.append((x + dx, y + dy))
        ax0 = min((x for x, y in cells), default=0); ay0 = min((y for x, y in cells), default=0)
        bbw = max((x for x, y in cells), default=0) - ax0 + 1; bbh = max((y for x, y in cells), default=0) - ay0 + 1
        if not (cells and len(cells) <= 900 and len(arrived) >= 0.3 * len(cells) and bbw * bbh <= 900):
            return None, None
        pattern = {(x - ax0, y - ay0, int(G[y, x])) for x, y in cells}
        for j, sl in enumerate(self.slots):
            p0 = sl.get("pose_pattern")
            if p0 and len(p0 & pattern) >= 0.85 * max(len(p0), len(pattern)):
                ev["frame_dedupe"] = j
                return j, (cells, (ax0, ay0), {int(G[y, x]) for x, y in cells}, pattern)
        return None, (cells, (ax0, ay0), {int(G[y, x]) for x, y in cells}, pattern)

    def _pose_group(self, i):
        """exclusivity-group id of slot i: the connected component of the replacement-transition graph
        (poses of one object cannot coexist), avatar pairs included; components that have each shown
        replacement behaviour merge across observed switch transitions (the vanish gate misreads a
        stale anchor or has none, but two replacement objects joined by a switch are one object;
        movers that never vanish -- redirects -- never enter a component, so never merge).
        None if i stands alone."""
        adj = collections.defaultdict(set)
        for a, b in self.pose_edges:
            adj[a].add(b); adj[b].add(a)
        by_g = collections.defaultdict(list)
        for j, g in self.avatar.items():
            by_g[g].append(j)
        for js in by_g.values():
            for j in js[1:]:
                adj[js[0]].add(j); adj[j].add(js[0])
        if not adj:
            return self.avatar.get(i)
        comp = {}
        for r in list(adj):
            if r in comp:
                continue
            seen = {r}; q = [r]
            while q:
                u = q.pop()
                for w in adj[u]:
                    if w not in seen:
                        seen.add(w); q.append(w)
            for u in seen:
                comp[u] = r
        changed = True
        while changed:
            changed = False
            for a, b in self.pose_maybe:
                ca, cb = comp.get(a), comp.get(b)
                if ca is not None and cb is not None and ca != cb:
                    for u, c in list(comp.items()):
                        if c == cb:
                            comp[u] = ca
                    changed = True
        if i not in comp:
            return self.avatar.get(i)
        root = comp[i]
        return min(u for u, c in comp.items() if c == root)

    def _hypo_key(self, asg):
        """physical identity of an assignment: exclusive poses collapse to their group (the in-place
        pose cycle covers the pose dimension at a position), independent movers stay distinct."""
        parts = []
        for k, v in asg.items():
            g = self._pose_group(int(k))
            parts.append((("g", g) if g is not None else ("s", int(k)), v))
        return tuple(sorted(parts))

    def _compatible_members(self, members, slot):
        if ABL_NO_COMPAT:
            return list(range(len(members)))
        return [k for k, (cells, bbox, inner) in enumerate(members) if inner & slot["colours"]]

    def _placements(self, G, slot, members, allowed):
        """distinct covered subsets (of allowed member indices) reachable by lattice translation: {subset: (pos, dist)}."""
        if not slot["mask"] or slot["anchor"] is None or not self.vec:
            return {}
        h, w = G.shape
        sx = max((abs(v[0]) for v in self.vec.values()), default=0); sy = max((abs(v[1]) for v in self.vec.values()), default=0)
        if sx == 0 or sy == 0:
            return {}
        ax, ay = slot["anchor"]; mask = slot["mask"]
        mw = max(dx for dx, dy in mask) + 1; mh = max(dy for dx, dy in mask) + 1
        cell_sets = [(k, members[k][0]) for k in allowed if len(members[k][0]) <= 4 * len(mask)]
        S = self.static if self.static is not None else G
        bgS = self._bg(S)
        void_all = {c for _k, cells in cell_sets for c in cells
                    if 0 <= c[0] < w and 0 <= c[1] < h and int(S[c[1], c[0]]) == bgS}
        off_col = {}
        for dx, dy in mask:                                          # colour of each mask offset, read at the anchor
            if 0 <= ax + dx < w and 0 <= ay + dy < h:
                off_col[(dx, dy)] = int(G[ay + dy, ax + dx])
        inner_of = {k: members[k][2] for k in allowed}
        out = {}
        for i in range(-(ax // sx) - 1, (w - ax) // sx + 2):
            for j in range(-(ay // sy) - 1, (h - ay) // sy + 2):
                px, py = ax + i * sx, ay + j * sy
                if px + mw // 2 < 0 or py + mh // 2 < 0 or px + mw // 2 >= w or py + mh // 2 >= h:
                    continue
                placed = {(px + dx, py + dy): (dx, dy) for dx, dy in mask}
                if ABL_NO_GEOMETRY:
                    cov = frozenset(k for k, cells in cell_sets)     # pretend any placement covers everything
                    contact = 0
                else:
                    cov = frozenset(k for k, cells in cell_sets if set(placed) & cells)
                    contact = 0
                    for k, cells in cell_sets:
                        if k in cov:
                            for cell in set(placed) & cells:
                                if off_col.get(placed[cell]) in inner_of[k]:
                                    contact += 1                     # colour-matched contact: the right part touches
                if not cov:
                    continue
                d = abs(i) + abs(j)
                score = (-contact, d)
                if (cov, 0) not in out or score < (-out[(cov, 0)][2], out[(cov, 0)][1]):
                    out[(cov, 0)] = ((px, py), d, contact)
                # FIT candidate: sink into the member's hollow -- footprint-void cells filled minus
                # static cells covered (the cn04 win is the unique argmax of this net score; solid
                # members have no voids, so cover-only games never produce one)
                vf = 0 if ABL_NO_FIT else len(set(placed) & void_all)
                if vf:
                    collide = sum(1 for (x, y) in placed if 0 <= x < w and 0 <= y < h and int(S[y, x]) != bgS)
                    net = vf - collide
                    if net > 0 and ((cov, 1) not in out or (-net, d) < (-out[(cov, 1)][2], out[(cov, 1)][1])):
                        out[(cov, 1)] = ((px, py), d, net)
        return {ck: (pos, d, c) for ck, (pos, d, c) in out.items()}

    def _assignments_for(self, G, members, slots):
        """ranked assignments {slot index: pos} covering every member of the class; [] if none."""
        n = len(members)
        per = {}
        allowed_all = {}
        for i in slots:
            allowed = self._compatible_members(members, self.slots[i])
            allowed_all[i] = allowed
        # colour compatibility is used only if it partitions the class non-trivially
        informative = len({frozenset(a) for a in allowed_all.values()}) > 1 and any(len(a) > 0 for a in allowed_all.values())
        for i in slots:
            allowed = allowed_all[i] if informative else list(range(n))
            if self.slots[i].get("ctrl"):
                pl = {(cov, 0): (pos, d, 0) for cov, (pos, d) in self._click_placements(G, self.slots[i], members, allowed).items()}
            else:
                pl = self._placements(G, self.slots[i], members, allowed)
            items = sorted(((cov, kind, pos, d) for (cov, kind), (pos, d, _c) in pl.items()),
                           key=lambda t: (-len(t[0]), t[1], t[3]))[:MAX_SUBSETS]
            per[i] = items
        full = frozenset(range(n))
        sols = []
        order = sorted(slots, key=lambda i: -max((len(t[0]) for t in per[i]), default=0))
        def strength(i, sub):
            pc = self.slots[i].get("pix_colours") or collections.Counter(self.slots[i]["colours"])
            cols = set()
            for k in sub:
                cols |= members[k][2]
            return sum(v for c, v in pc.items() if c in cols) / max(1, sum(pc.values()))
        def rec(k, covered, chosen, extra, dist, nfit, used_groups):
            if len(sols) > 400:
                return
            if k == len(order):
                if covered == full:
                    match = sum(strength(i, sub) for i, (sub, _p) in chosen.items()) / max(1, len(chosen))
                    sols.append((-round(match, 3), nfit, extra, dist, {i: p for i, (sub, p) in chosen.items()}))
                return
            i = order[k]
            remaining_possible = covered
            for j in order[k:]:
                for s, _kind, _pos, _d in per[j]:
                    remaining_possible = remaining_possible | s
            if remaining_possible != full:
                return
            g = None if ABL_NO_AVATAR else self._pose_group(i)
            if g is None or g not in used_groups:
                for s, kind, pos, d in per[i]:
                    chosen[i] = (s, pos)
                    rec(k + 1, covered | s, chosen, extra + len(s & covered), dist + d, nfit + kind,
                        used_groups | {g} if g is not None else used_groups)
                    del chosen[i]
            rec(k + 1, covered, chosen, extra, dist, nfit, used_groups)  # this mover covers nothing
        rec(0, frozenset(), {}, 0, 0, 0, frozenset())
        sols.sort(key=lambda t: t[:4])
        out = [c for m, nf, e, d, c in sols if c]
        if ABL_RANDOM_ASSIGN:
            self.rng.shuffle(out)
        return out, informative

    def _plan_assignments(self, G, ev):
        classes = self._target_classes(G)
        locked = {i for asg in self.pending.values() for i in asg}
        for i, sl in enumerate(self.slots):                       # a pose reachable by switching plans from the group's centre
            if sl["anchor"] is None and sl["mask"] and i in self.avatar and self.avatar[i] in self.avatar_centre:
                cx0, cy0 = self.avatar_centre[self.avatar[i]]
                mw0 = max(dx for dx, dy in sl["mask"]) + 1; mh0 = max(dy for dx, dy in sl["mask"]) + 1
                sl["anchor"] = (cx0 - mw0 // 2, cy0 - mh0 // 2)
        reachable = None
        if self.avatar and self.order and self.active is not None:
            reachable = {self.active}
            j = self.active
            for _ in range(len(self.slots)):
                j = self.order.get(j)
                if j is None or j in reachable:
                    break
                reachable.add(j)
        trusted = [i for i, s in enumerate(self.slots) if s["mask"] and s["anchor"] is not None and i in self.discovered
                   and i in self.seen_level and i not in locked and (not self.click_mode or s.get("ctrl"))
                   and (reachable is None or i not in self.avatar or i in reachable)]
        if not trusted or not classes:
            return False
        def compat(k):
            cols = set(); prim = set()
            for i in trusted:
                cols |= self.slots[i]["colours"]
                pc = self.slots[i].get("pix_colours")
                prim.add(max(pc, key=pc.get) if pc else self.slots[i]["primary"])
            if k[0] in prim:
                return 1.0
            return 0.5 * sum(1 for (_fp, _bb, inner) in classes[k] if inner & cols) / len(classes[k])
        keys = list(classes)
        keys.sort(key=lambda k: (0 if k == self.confirmed_class else 1, 1 if k in self.pending else 0, -compat(k), -len(classes[k]), k))
        for cls in keys:
            members = classes[cls]
            if len(members) > 40:
                continue
            if cls == self.confirmed_class and compat(cls) < self.confirmed_compat:
                continue                                              # confirmed with a more compatible mover: wait for one
            sols, informative = self._assignments_for(G, members, trusted)
            sols = [s for s in sols if self._hypo_key(s) not in self.attempted_assign]
            if sols:
                self.assignments = sols; self.assign_idx = 0; self.assign_class = cls; self.assign_compat = compat(cls)
                ev["assignment"] = {"class": list(cls), "members": len(members), "movers": trusted, "colour_filter": informative,
                                    "n_solutions": len(sols), "chosen": {int(k): list(v) for k, v in sols[0].items()}}
                return True
        return False

    # ------------------------------------------------------------------ policy
    def _switch(self, G, ev, modes, reason):
        self.switch_pending = True; self.switch_from = self.active; self.n_switch += 1
        self.switch_probe_tried = set()
        key = modes[0]
        self.path = []
        self.last_key = None; self.last_key_any = key; self.last = None
        self.prev_G = G; self.prev_stats = _colour_stats(G, self._bg(G))
        self.level_actions[self.level] += 1; self.attempt_actions += 1
        self.trace.append({"step": self.step_n, "level": self.level, "phase": "switch", "player": None,
                           "key": key, "reason": reason, "events": ev})
        self.log(f"[goal] {self.game} s{self.step_n} L{self.level} {reason}")
        return GameAction.from_id(key), None

    def choose_action(self, frames, latest):
        """F67 wrapper (2026-09-06): per-level macro memory around the F54 manager.  Records the
        clean from-entry action sequence of the current level (reset on death: a death restarts
        the level at its deterministic entry, so recording from there is from-entry again); on
        level completion stores it; when a stored completed macro's level index recurs (across
        runs via ARC_MACRO_FILE, or within a run), replays it through the probe queue."""
        lvl = int(getattr(latest, "levels_completed", 0) or 0)
        if lvl != getattr(self, "_f67_level", 0):
            if lvl > getattr(self, "_f67_level", 0) and self.f67_rec:
                self.macro_store[self._f67_level] = list(self.f67_rec)
            self._f67_level = lvl
            self.f67_rec = []
            self.xm_probe_queue = []           # never carry probes across a level boundary
            self.att_active = False            # F70: a level-up ends the attempt loop
            self.att_n = 0
            self._last_lu_xmstep = self.xm_step
            self.f71_prev = {}; self.f71_new = {}; self.f71_fired = 0   # F71: fresh level
            self.f72_pokes = 0; self.f72_sites = set()
            self.f73_tiles = []; self.f73_nav = 0; self.f73_circuits = 0
            # F68 (2026-09-06): per-LEVEL explore-first prelude.  A new level is a fresh
            # context; re-sample every action channel once.  Also load-bearing for cd82-class
            # mechanics: the C15 clone tests show the interact key must be pressed EARLY in the
            # level ("arm") for later click->interact completions to work at all.
            if getattr(self, "_prelude_per_level", XM_FIRST):
                self.xm_first_done = False
                self.xm_chan_used = collections.Counter({"c": 2})   # keys only: clicks already
        if len(frames) >= 2 and "GAME_OVER" in str(frames[-2].state):
            self.f67_rec = []                  # level restarted at its deterministic entry
            self.f71_prev = {}; self.f71_new = {}   # F71: board redraw is not an appearance
            if getattr(self, "_prelude_per_level", XM_FIRST):
                # C16 clone tests: a death DISARMS the interact state; the prelude re-arms it
                # early, which later click->interact completions require.
                self.xm_first_done = False
                self.xm_chan_used = collections.Counter({"c": 2})
        if (lvl in self.macro_store and lvl not in self.macro_played
                and not self.xm_probe_queue):
            self.macro_played.add(lvl)
            self.log(f"[goal] {self.game} s{self.xm_step} replaying stored macro for level {lvl} "
                     f"({len(self.macro_store[lvl])} actions)")
            self.xm_probe_queue = [(a, d, f"macro L{lvl} #{i}")
                                   for i, (a, d) in enumerate(self.macro_store[lvl])]
        act, data = self._choose_action_xm(frames, latest)
        self.f67_rec.append((int(getattr(act, "value", 0) or 0), data))
        return act, data

    def _ci_sweep(self, G, latest):
        """F65: composite click->interact probes.  From the cd82-L2 sprint: every load-bearing
        operation was a CLICK followed by an INTERACT press, conditioned on the controlled
        object's pose (operationally: the last movement key).  Sweep = for each pose-prime
        movement key x each rare-class target x each interact key: [prime, click, press]."""
        avail = [int(getattr(a, "value", a)) for a in (latest.available_actions or [])]
        if 6 not in avail:
            return []
        inter = [a for a in avail if a not in KEYS and a not in (0, 6, 7)]
        if not inter:
            return []
        bg = self._bg(G)
        cols, counts = np.unique(G, return_counts=True)
        rare = [int(c) for c, n in sorted(zip(cols.tolist(), counts.tolist()), key=lambda t: t[1])
                if c != bg][:4]                 # 4 rarest: wander can mint new tiny classes that
        targets = []                            # would otherwise displace the device class
        for c in rare:                          # one target per CONNECTED COMPONENT
            for _x0, _y0, _x1, _y1, _n, cells in _components8(G, c)[:3]:
                x, y = sorted(cells)[len(cells) // 2]
                targets.append((int(x), int(y)))
        targets = targets[:8]
        moves = [k for k in (2, 4, 1, 3) if k in avail]
        # ONE pose per sweep (rotating): pose persists across clicks (C15/C22), so a single
        # pose-set + [click, interact] pairs covers every target in 1+2T actions instead of
        # crossing poses x targets past the action cap.
        self.ci_pose_i = getattr(self, "ci_pose_i", -1) + 1
        pose = moves[self.ci_pose_i % len(moves)] if moves else None
        probes = [(pose, None, f"ci pose{pose}")] if pose is not None else []
        for (x, y) in targets:
            probes.append((6, {"x": x, "y": y}, f"ci click({x},{y})"))
            probes.append((inter[0], None, f"ci inter{inter[0]}"))
        return probes[:40]

    def _att_enqueue(self, G, latest):
        """F70: build one randomized attempt: RESET -> arm (each interact key once) -> ~70
        random movement steps -> composite click->interact sweep.  Served via the probe queue
        (attribution clearing, F68 death-re-arm and level-up queue-clear all apply)."""
        avail = [int(getattr(a, "value", a)) for a in (latest.available_actions or [])]
        keys = [k for k in KEYS if k in avail]
        inter = [a for a in avail if a not in KEYS and a not in (0, 6, 7)]
        # NO RESET: C15 clone tests prove [re-arm, wander, sweep] converts from mid-level
        # state; resets destroy policy progress on levels the policy can win.
        seq = [(i, None, f"att{self.att_n} arm{i}") for i in inter[:2]]
        for j in range(70):
            k = self.rng.choice(keys) if keys else (inter[0] if inter else 0)
            seq.append((k, None, f"att{self.att_n} w{j}"))
        sweep = self._ci_sweep(G, latest)
        self.att_phase = "wander"
        self.log(f"[att] {self.game} s{self.xm_step} attempt {self.att_n}: "
                 f"{len(seq)} wander actions (sweep compiled at execution time)")
        self.xm_probe_queue = seq

    def _f69_delivery(self, G, latest):
        """F69: directed delivery.  Clone-proven cd82-L2 readiness = the controlled object
        parked adjacent to the level's large template structure, in a fold pose, armed.
        Greedy open-loop nav (learned vec, ~8 steps) toward the largest non-avatar structure,
        then the validated combo sweep [pose, click device, interact]."""
        pos = None
        if self.active is not None and self.active < len(self.slots):
            pos = self.slots[self.active].get("anchor")
        if pos is None:
            pos = self._player_pos(G)
        if pos is None or not self.vec:
            return []
        bg = self._bg(G)
        avail = [int(getattr(a, "value", a)) for a in (latest.available_actions or [])]
        best = None
        own = set(self._controlled_colours())
        for c in np.unique(G):
            if int(c) == int(bg) or int(c) in own:
                continue
            for x0, y0, x1, y1, n, _cells in _components8(G, int(c))[:4]:
                if n >= 20 and (best is None or n > best[0]):
                    best = (n, ((x0 + x1) // 2, (y0 + y1) // 2))
        if best is None:
            return []
        tx, ty = best[1]
        probes = []
        px, py = pos
        keys = [k for k in self.vec if k in avail]
        for _ in range(8):
            cand = sorted(keys, key=lambda k: abs(px + self.vec[k][0] - tx)
                          + abs(py + self.vec[k][1] - ty))
            if not cand:
                break
            k = cand[0]
            nx, ny = px + self.vec[k][0], py + self.vec[k][1]
            if abs(nx - tx) + abs(ny - ty) >= abs(px - tx) + abs(py - ty):
                break
            probes.append((k, None, f"f69 nav{k}"))
            px, py = nx, ny
        return probes + self._ci_sweep(G, latest)

    def _choose_action_xm(self, frames, latest):
        """F54 exploration manager: a thin, turn-additive wrapper over the unchanged policy.

        Generic failure it addresses (F53): on unfamiliar games the policy can spend an entire
        budget inside one action channel / interpretation with no progress.  The manager keeps a
        global novelty ledger (board states with budget/counter colours masked, so timers do not
        count as progress) and, when no NEW state has appeared for XM_STALL actions, spends a
        bounded XM_BURST of probe actions on the least-exercised legal action channels, skipping
        (state, action) pairs already proven inert (the one useful generic property of the random
        scaffold).  It never overrides a policy-chosen action, never runs while the carry task is
        active, and each probe turn clears move attribution so the policy cannot mis-learn from it.
        """
        if ABL_NO_XM:
            return self._policy_action(frames, latest)
        # ---- F71 (2026-09-07, v2): appearance-triggered composites with ACCUMULATED-NEW
        # target retention.  L2 audit v9: single-step freshness lost the device cells whenever
        # another class appeared first (B/C), fires missed brief windows (A2), and the hunting
        # gate silenced the watcher during real blinks (A1).  v2: the watcher is always on past
        # the first level; newly appeared cells are RETAINED (bounded 200-step expiry) and every
        # fire targets the accumulated new components, freshest class first.
        G71 = np.asarray(latest.frame[-1])
        watch = (self.level >= 1 or self.att_active
                 or self.xm_step - self._last_lu_xmstep > 1200) and self.f71_fired < 60
        if watch:
            bg71 = self._bg(G71)
            if self.xm_step % 25 == 1 or not self.f71_rare:
                cols, cnts = np.unique(G71, return_counts=True)
                own = set(self._controlled_colours())    # the avatar/trail must not self-trigger
                self.f71_rare = [int(c) for c, n in sorted(zip(cols.tolist(), cnts.tolist()),
                                                           key=lambda t: t[1])
                                 if c != bg71 and int(c) not in own][:4]
            # accumulate newly appeared cells per rare class (with appearance step for expiry)
            for c in self.f71_rare:
                m = (G71 == c)
                prev = self.f71_prev.get(c)
                if prev is not None and prev.shape == m.shape:
                    fresh = m & ~prev
                    if fresh.any():
                        store = self.f71_new.setdefault(c, {})
                        for y, x in zip(*np.where(fresh)):
                            store[(int(x), int(y))] = self.xm_step
            self.f71_prev = {c: (G71 == c) for c in self.f71_rare}
            if self.f71_rare:                    # remember the rarest class's footprint
                c0r = self.f71_rare[0]
                for yy, xx in zip(*np.where(G71 == c0r)):
                    if len(self.f72_sites) < 400:
                        self.f72_sites.add((int(xx), int(yy)))
            # expire, and drop cells that no longer hold their colour
            for c in list(self.f71_new):
                store = self.f71_new[c]
                for cell, t0 in list(store.items()):
                    x, y = cell
                    if self.xm_step - t0 > 200:      # NO colour check: the device blinks off
                        del store[cell]                  # but its footprint stays clickable
                if not store:
                    del self.f71_new[c]
            avail71 = [int(getattr(a, "value", a)) for a in (latest.available_actions or [])]
            inter71 = [a for a in avail71 if a not in KEYS and a not in (0, 6, 7)]
            head_ok = (not self.xm_probe_queue
                       or str(self.xm_probe_queue[0][2]).split(" ")[-1].startswith("w"))
            if (6 in avail71 and inter71 and head_ok and self.f71_new
                    and sum(len(v) for v in self.f71_new.values()) >= 20):
                # >=20: fire on SUBSTANTIAL materialisations (C25: the spawned object is
                # ~84 cells), not on poke echoes/blips
                self.f71_fired += 1
                self.f71_pose_i += 1
                targets = []
                for c, store in sorted(self.f71_new.items(),
                                       key=lambda kv: -max(kv[1].values())):
                    xs = sorted(store)
                    targets.append((xs[len(xs) // 2], c))
                # C25: EVERY conversion used pose 2; try it twice before rotating
                _po = (2, 2, 4, 1, 3)
                pose = [k for k in _po if k in avail71][self.f71_pose_i % 5] \
                    if any(k in avail71 for k in KEYS) else None
                seq = ([(pose, None, "f71 pose")] if pose is not None else [])
                for (x, y), c in targets[:4]:
                    seq.append((6, {"x": x, "y": y}, f"f71 click c{c}"))
                    seq.append((inter71[0], None, "f71 inter"))
                self.log(f"[f71] {self.game} s{self.xm_step} accumulated new components "
                         f"{[(x, c) for (x, _y), c in [((tx, ty), tc) for (tx, ty), tc in targets[:4]]]}: firing")
                self.f71_new = {}
                self.xm_probe_queue = seq + [p for p in self.xm_probe_queue
                                             if not str(p[2]).split(' ')[-1].startswith('w')]
                # F73: the fire's local commit may miss the hidden delivery zone — queue a
                # coordinate-free TILE CIRCUIT (C34: converts at ~60 actions when it works):
                # coarse interior tiles, visited closed-loop with commit probes at each.
                if os.getenv("ARC_F73") == "1" and not self.f73_tiles and self.f73_circuits < 4:
                    self.f73_circuits += 1
                    h, w = G71.shape
                    xs = [w // 8 + k * (3 * w // 4) // 3 for k in range(4)]
                    ys = [h // 8 + k * (3 * h // 4) // 3 for k in range(4)]
                    self.f73_tiles = [(x, y) for y in ys for x in xs]
                    self.rng.shuffle(self.f73_tiles)
                    self.f73_click = (int(seq[-2][1]["x"]), int(seq[-2][1]["y"])) \
                        if len(seq) >= 2 and seq[-2][1] else None
            elif (6 in avail71 and head_ok and self.f72_pokes < 300
                  and self.level >= 1 and self.xm_step % 15 == 7):
                # F72 (C24): INDUCE appearances — clicking the device-class FOOTPRINT spawns
                # the transient device.  The entry device blinks too, so poke REMEMBERED sites
                # (cells that ever held the rarest class this level), visible or not.
                if self.f72_sites:
                    sites = sorted(self.f72_sites)
                    x, y = sites[self.rng.randrange(len(sites))]
                    self.f72_pokes += 1
                    self.xm_probe_queue.insert(
                        0, (6, {"x": int(x), "y": int(y)}, "f71 poke"))
        else:
            self.f71_prev = {}
            self.f71_new = {}
        # ---- F73 circuit driver: navigate to the next tile (object follows the avatar),
        # then commit-probe [pose-2, click, interact] there.
        if self.f73_tiles and not self.xm_probe_queue:
            tx, ty = self.f73_tiles[0]
            pos = None
            if self.active is not None and self.active < len(self.slots):
                pos = self.slots[self.active].get("anchor")
            if pos is None:
                pos = self._player_pos(G71)
            if pos is not None and self.vec and \
                    max(abs(pos[0] - tx), abs(pos[1] - ty)) > 4 and self.f73_nav < 8:
                ks = sorted((k for k in self.vec if k in KEYS),
                            key=lambda k: abs(pos[0] + self.vec[k][0] - tx)
                            + abs(pos[1] + self.vec[k][1] - ty))
                if ks:
                    self.f73_nav += 1
                    self.xm_probe_queue = [(ks[0], None, "f73 nav")]
            else:
                self.f73_tiles.pop(0)
                self.f73_nav = 0
                probe = [(2, None, "f73 pose")]
                if self.f73_click:
                    probe.append((6, {"x": self.f73_click[0], "y": self.f73_click[1]},
                                  "f73 click"))
                avail73 = [int(getattr(a, "value", a)) for a in (latest.available_actions or [])]
                inter73 = [a for a in avail73 if a not in KEYS and a not in (0, 6, 7)]
                if inter73:
                    probe.append((inter73[0], None, "f73 inter"))
                self.xm_probe_queue = probe
        # ---- F70: RESET-retry attempt loop.  Trigger: deep EVIDENCE stall (clock 2) plus no
        # level-up for a long time -> the policy has had its chance; cycle randomized attempts.
        G70 = np.asarray(latest.frame[-1])
        if self.att_active and not self.xm_probe_queue:
            # two-phase attempts (2026-09-07, C19-C22): the winning composite clicks target
            # devices that APPEAR during the wander phase, so the sweep must be compiled from
            # the CURRENT grid after wandering, never from the pre-wander grid.
            if self.att_phase == "wander":
                self.att_phase = "sweep"
                sweep = self._ci_sweep(G70, latest)
                self.xm_probe_queue = [(a, d, f"att{self.att_n} {t}") for (a, d, t) in sweep]
            else:
                self.att_n += 1
                if self.att_n > 25:
                    self.att_active = False
                    self.att_cool = self.xm_step + 800     # give the policy another window
                    self.log(f"[att] {self.game} s{self.xm_step} attempt loop exhausted (25)")
                else:
                    self._att_enqueue(G70, latest)
        gap70 = self.xm_step - max(self._last_lu_xmstep, self.att_cool)
        avail70 = [int(getattr(a, "value", a)) for a in (latest.available_actions or [])]
        att_ok = any(k in avail70 for k in KEYS) and                  any(a not in KEYS and a not in (0, 6, 7) for a in avail70)
        if not self.att_active and self.xm_first_done and att_ok and gap70 > 1200:
            self.att_active = True
            self.att_n = 1
            self.log(f"[att] {self.game} s{self.xm_step} entering attempt loop")
            self._att_enqueue(G70, latest)
        # ---- F64 (2026-09-06): wedged-state escape.  cd82 forensics: a mover can reach a state
        # (death-edge corner) where EVERY movement key is blocked — including after switching
        # poses — and the level is unrecoverable; the policy random-walks blocked keys for
        # hundreds of steps.  After 40 consecutive fully-blocked movement attempts, voluntarily
        # RESET the level (at most 3 times per level) and clear positional beliefs.
        if (self.blocked_run >= 150 and len(self.blocked_keys) >= 2
                and self.xm_step - self.xm2_last_new >= 150):
            self.blocked_run = 0; self.blocked_keys = set()
            if self._lvl_reset_level != self.level:
                self._lvl_reset_level = self.level; self.lvl_resets = 0
            if self.lvl_resets < 3:
                self.lvl_resets += 1
                self.log(f"[goal] {self.game} s{self.step_n} WEDGED (40 blocked moves): "
                         f"voluntary level reset {self.lvl_resets}/3")
                if getattr(self, "_prelude_per_level", XM_FIRST):
                    self.xm_first_done = False
                    self.xm_chan_used = collections.Counter({"c": 2})
                for s in self.slots:
                    s["anchor"] = None; s["placed"] = False
                self.assignments = []; self.path = []
                self.last = None; self.prev_G = None; self.prev_stats = None
                self._learn_frame = None; self._learn_ev = {}
                return GameAction.RESET, None
        G = np.asarray(latest.frame[-1])
        Gm = G
        bc = self._budget_colours()
        if bc:
            Gm = G.copy()
            for c in bc:
                Gm[G == c] = 0
        h = hash(Gm.tobytes())
        self.xm_step += 1
        if h not in self.xm_hashes:
            self.xm_hashes.add(h)
            self.xm_last_new = self.xm_step
        if self.xm_prev is not None and h == self.xm_prev[0]:
            self.xm_inert.add(self.xm_prev)
        self.xm_prev = None
        # ---- clock 2 (F55): evidence-growth high-water marks -- immune to ambient churn
        for sl in self.slots:
            if sl.get("anchor") is not None:
                self.xm2_cells.add(tuple(sl["anchor"]))
        hw = (self.level, len(self.pass_tab), len(self.click_tab), len(self.vec),
              len(self.attempted_assign), len(self.death_edges), len(self.xm2_cells),
              len(self.slots), len(getattr(self, "pose_edges", ()) or ()))
        if self.xm2_hw is None or any(a > b for a, b in zip(hw, self.xm2_hw)):
            self.xm2_hw = tuple(max(a, b) for a, b in zip(hw, self.xm2_hw)) if self.xm2_hw else hw
            self.xm2_last_new = self.xm_step
        stalled = self.xm_step - self.xm_last_new
        stalled2 = self.xm_step - self.xm2_last_new
        stalled = max(stalled, stalled2)
        carry_busy = self.carry["carrying"] or self.carry["attach_key"] is not None
        # ---- F61 explore-first prelude: exercise every legal action channel (>=2x each, using the
        # F54 probe machinery: least-used channel, inert-pair skip, attribution cleared) BEFORE the
        # policy commits to an interpretation.  Generic stop: full coverage or XM_FIRST_BUDGET actions.
        if not self.xm_first_done and not carry_busy:
            avail6 = [int(getattr(a, "value", a)) for a in (latest.available_actions or [])]
            chans = [("c" if a == 6 else a) for a in avail6 if a != 0]
            if self.xm_step > XM_FIRST_BUDGET or (chans and all(self.xm_chan_used[c] >= 2 for c in chans)):
                self.xm_first_done = True
                self.log(f"[xm] {self.game} s{self.xm_step} prelude done ({dict(self.xm_chan_used)})")
            else:
                act, data, sig = self._xm_probe(G, latest, h)
                if act is not None:
                    self.last = None; self.prev_G = None; self.prev_stats = None
                    self._learn_frame = None; self._learn_ev = {}
                    self.path = []
                    self.xm_prev = (h, sig)
                    self.xm_chan_used["c" if sig[0] == "c" else sig[1]] += 1
                    self.trace.append({"step": self.xm_step, "level": self.level, "phase": "xm_prelude",
                                       "act": list(sig)})
                    return act, data
                self.xm_first_done = True
        if self.xm_burst == 0 and stalled >= XM_STALL and not carry_busy:
            self.xm_burst = XM_BURST
            self.xm_events += 1
            # F65: every 2nd stall burst runs the composite click->interact sweep;
            # F69: every 4th escalates to DIRECTED DELIVERY (navigate toward the largest
            # non-avatar structure first — clone-proven readiness = avatar adjacent to it).
            self.ci_bursts += 1
            if self.ci_bursts % 2 == 0 and not self.xm_probe_queue:
                sweep = (self._f69_delivery(G, latest) if self.ci_bursts % 4 == 0 else []) \
                        or self._ci_sweep(G, latest)
                if sweep:
                    self.log(f"[xm] {self.game} s{self.xm_step} composite sweep: "
                             f"{len(sweep)} actions")
                    self.xm_probe_queue.extend(sweep)
            self.xm_last_new = self.xm_step        # restart both clocks: one burst per stall window
            self.xm2_last_new = self.xm_step
            self.log(f"[xm] {self.game} s{self.xm_step} stalled {stalled} (evidence {stalled2}): probe burst {self.xm_events}")
            # F55 semantic escalation gate (B-arm): repeated sterile bursts + understood control +
            # semantic-looking blocker -> one frozen-LLM consultation, compiled to bounded probes.
            if XM_LLM and self.xm_llm_n < XM_LLM_MAX:
                if self.xm_llm_burst0 is None:
                    self.xm_llm_burst0 = (self.xm_events, self.level)
                elif self.level > self.xm_llm_burst0[1]:
                    self.xm_llm_burst0 = (self.xm_events, self.level)
                elif self.xm_events - self.xm_llm_burst0[0] + 1 >= XM_LLM_EVERY:
                    understood = bool(self.vec) or any(r for r, _n in self.click_tab.values())
                    if understood:
                        self.xm_llm_burst0 = (self.xm_events, self.level)
                        self.xm_llm_n += 1
                        self._xm_llm_escalate(G, latest)
        # ---- F55: evaluate the previous LLM probe's effect, then run queued LLM probes
        if self.xm_probe_pre is not None:
            G0, tag = self.xm_probe_pre
            d = int((G0 != G).sum())
            self.xm_llm_log.append({"probe_result": tag, "changed_px": d})
            if d >= 20:
                self.log(f"[xm-llm] {self.game} s{self.xm_step} VERIFIED effect: {tag} changed {d} px")
            self.xm_probe_pre = None
        if self.xm_probe_queue:
            aid, data, tag = self.xm_probe_queue.pop(0)
            self.last = None; self.prev_G = None; self.prev_stats = None
            self._learn_frame = None; self._learn_ev = {}
            self.path = []
            self.xm_prev = None
            self.xm_probe_pre = (G, tag)
            self.trace.append({"step": self.xm_step, "level": self.level, "phase": "xm_llm_probe", "act": tag})
            return (GameAction.ACTION6 if aid == 6 else GameAction.from_id(aid)), data
        if self.xm_burst > 0:
            self.xm_burst -= 1
            act, data, sig = self._xm_probe(G, latest, h)
            if act is not None:
                # attribution gap: the policy must not attribute this probe's effect to its own last action
                self.last = None; self.prev_G = None; self.prev_stats = None
                self._learn_frame = None; self._learn_ev = {}
                self.path = []
                self.xm_prev = (h, sig)
                self.xm_chan_used["c" if sig[0] == "c" else sig[1]] += 1
                self.trace.append({"step": self.xm_step, "level": self.level, "phase": "xm_probe",
                                   "act": list(sig), "burst_left": self.xm_burst})
                return act, data
            self.xm_burst = 0                      # nothing probeable here: hand back to the policy
        act, data = self._policy_action(frames, latest)
        v = int(act.value) if hasattr(act, "value") else None
        sig = ("c", data.get("x"), data.get("y")) if (v == 6 and data) else ("a", v)
        self.xm_prev = (h, sig)
        self.xm_chan_used["c" if v == 6 else v] += 1
        return act, data

    def _xm_probe(self, G, latest, h):
        """one generic probe: the least-exercised legal action channel at this state, skipping proven-inert
        (state, action) pairs.  RESET is never probed.  Click probes go to a random non-background cell."""
        avail = [int(getattr(a, "value", a)) for a in (latest.available_actions or [])]
        cands = []
        for a in avail:
            if a == 0:
                continue
            if a == 6:
                bg = self._bg(G)
                cells = np.argwhere(G != bg)
                if not len(cells):
                    continue
                for _ in range(6):
                    y, x = cells[self.rng.randrange(len(cells))]
                    sig = ("c", int(x), int(y))
                    if (h, sig) not in self.xm_inert:
                        cands.append((self.xm_chan_used["c"], a, {"x": int(x), "y": int(y)}, sig))
                        break
            else:
                sig = ("a", a)
                if (h, sig) not in self.xm_inert:
                    cands.append((self.xm_chan_used[a], a, None, sig))
        if not cands:
            return None, None, None
        cands.sort(key=lambda t: (t[0], self.rng.random()))
        _, a, data, sig = cands[0]
        self.log(f"[xm] {self.game} s{self.xm_step} probe ch{a}{' ' + str(data) if data else ''}")
        return (GameAction.ACTION6 if a == 6 else GameAction.from_id(a)), data, sig

    # ---------------------------------------------------------------- F55 frozen-LLM escalation
    _XM_SCHEMA = (
        "You are analysing a grid-based puzzle game that an automated agent is learning to play from scratch.\n"
        "The agent has correct low-level perception and control, but it is stuck: it does not know what concept "
        "or goal structure the game uses.\nBelow are compact factual observations gathered so far, including "
        "experiments that already FAILED.\n\nPropose at most 5 RANKED hypotheses (most promising first) about "
        "the missing game concept (its goal structure or interaction mechanism).\nFor each hypothesis give exactly:\n"
        "H<n>: <one-sentence generic mechanism/relation - no game-specific coordinates>\n"
        "E<n>: <one cheap discriminating experiment the agent could run to test it>\n\n"
        "Be concrete and testable. Generic concepts only. No vague advice like \"explore more\"."
    )

    def _xm_llm_packet(self, G, latest):
        """compact factual evidence packet from agent-observable state only (no game id, no pixels)."""
        avail = [int(getattr(a, "value", a)) for a in (latest.available_actions or [])]
        keys = [a for a in avail if a in KEYS]
        modes = [a for a in avail if a not in KEYS and a not in (0, 6)]
        lines = ["OBSERVATIONS:"]
        lines.append(f"- available action channels: {len(keys)} movement keys, {len(modes)} mode key(s), "
                     f"clicking {'available' if 6 in avail else 'not available'}.")
        if self.vec:
            sz = len(self.slots[self.active]["mask"]) if (self.active is not None and self.slots) else 0
            lines.append(f"- control: a key-controlled object moves in fixed steps {sorted(self.vec.values())}"
                         + (f"; ~{sz} pixels." if sz else "."))
        else:
            lines.append("- control: no key-controlled object found despite extensive key probing.")
        if self.pass_tab:
            blocked = sum(1 for r in self.pass_tab.values() if r[1] > 0 and r[0] == 0)
            lines.append(f"- passability: {len(self.pass_tab)} learned surface rules, {blocked} always-blocked; "
                         f"planned routes to several distant targets consistently fail.")
        resp = sorted(int(c) for c, (r, _n) in self.click_tab.items() if r)
        inert = sorted(int(c) for c, (r, n) in self.click_tab.items() if not r and n > 0)
        if resp or inert:
            lines.append(f"- clicking: colour(s) {resp} responded, colour(s) {inert} never responded.")
        elif 6 in avail:
            lines.append("- clicking: available but essentially unexplored by the current policy.")
        lines.append(f"- goal attempts: {len(self.attempted_assign)} placement/coverage hypotheses tried without "
                     f"a level change; {self.deaths} deaths.")
        raw_new = len(self.xm_hashes)
        if raw_new > 4 * max(1, len(self.xm2_cells)):
            lines.append("- much of the board's pixel content changes frequently regardless of the agent's actions.")
        lines.append("FAILED EXPERIMENTS:")
        lines.append("- covering reachable static targets with the controlled object: no level change.")
        lines.append("- bounded generic probing of every legal action channel (incl. random clicks and mode keys): "
                     "no persistent new effect found.")
        lines.append("CURRENT FAILURE: the agent has no hypothesis for the goal structure or a productive interaction.")
        return "\n".join(lines)

    def _xm_llm_compile(self, text, G, latest):
        """map each E<n> experiment line to bounded, auditable probe primitives the explicit system can run."""
        import re
        avail = [int(getattr(a, "value", a)) for a in (latest.available_actions or [])]
        modes = [a for a in avail if a not in KEYS and a not in (0, 6)]
        probes = []
        used = set()
        for m in re.finditer(r"E\d[:.]?\s*(.+)", text):
            e = m.group(1).lower()
            if 6 in avail and "click" in e and any(w in e for w in ("each", "every", "different", "object", "region", "colour", "color", "distinct")):
                if "colour_sweep" not in used:
                    used.add("colour_sweep")
                    bg = self._bg(G)
                    for c in np.unique(G):
                        if int(c) == int(bg):
                            continue
                        cells = np.argwhere(G == c)
                        y, x = cells[len(cells) // 2]
                        probes.append((6, {"x": int(x), "y": int(y)}, f"click colour {int(c)}"))
            elif 6 in avail and "click" in e and any(w in e for w in ("line", "path", "sequence", "row", "column", "connect")):
                if "line" not in used:
                    used.add("line")
                    H, W = G.shape
                    probes += [(6, {"x": int(x), "y": H // 2}, f"line click {x}") for x in range(4, W - 4, 8)]
            elif modes and any(w in e for w in ("switch", "press", "5th", "mode", "button", "activate", "toggle", "interact")):
                if "modes" not in used:
                    used.add("modes")
                    for a in modes:
                        probes += [(a, None, f"mode {a} #{i}") for i in range(3)]
        return probes[:40]

    def _xm_llm_escalate(self, G, latest):
        """one frozen-LLM consultation (temp 0, fixed schema); compiled probes join the probe queue."""
        packet = self._xm_llm_packet(G, latest)
        self.log(f"[xm-llm] {self.game} s{self.xm_step} escalation {self.xm_llm_n}: packet\n{packet}")
        try:
            import json as _json
            import urllib.request as _rq
            body = _json.dumps({"model": XM_LLM_MODEL, "prompt": self._XM_SCHEMA + "\n\n" + packet +
                                "\n\nYour ranked hypotheses:", "stream": False,
                                "options": {"temperature": 0, "num_predict": 900}}).encode()
            req = _rq.Request(XM_LLM_URL, data=body, headers={"Content-Type": "application/json"})
            with _rq.urlopen(req, timeout=180) as r:
                text = _json.loads(r.read()).get("response", "")
        except Exception as e:                                   # noqa: BLE001
            self.log(f"[xm-llm] {self.game} LLM unavailable ({type(e).__name__}); skipping escalation")
            self.xm_llm_log.append({"packet": packet, "error": str(e)})
            return
        probes = self._xm_llm_compile(text, G, latest)
        self.xm_llm_log.append({"packet": packet, "response": text, "n_probes": len(probes),
                                "probes": [t for (_a, _d, t) in probes]})
        self.log(f"[xm-llm] {self.game} s{self.xm_step} compiled {len(probes)} probes from proposals")
        self.xm_probe_queue = probes

    def _char_restart(self):
        """F62: abandon a non-converging mover characterisation and re-run discovery."""
        self.log(f"[goal] {self.game} s{self.step_n} characterisation futile "
                 f"({self.futile_probes} anchor-less probes): restarting mover discovery")
        self.futile_probes = 0
        self.slots = []; self.active = None
        self.switch_pending = False; self.switch_from = None
        self.order = {}; self.discovered = set(); self.seen_level = set()
        self.discovery_done = False; self.n_switch = 0
        self.assignments = []; self.assign_idx = 0; self.assign_class = None
        self.avatar = {}; self.avatar_centre = {}
        self.pose_edges = set(); self.pose_maybe = set()
        self.switch_probe_tried = set(); self.attempted_assign = set()

    def _policy_action(self, frames, latest):
        G = np.asarray(latest.frame[-1])
        keys = [a for a in latest.available_actions if a in KEYS]
        modes = [a for a in latest.available_actions if a not in KEYS and a not in (0, 6, 7)]
        if not keys and 6 in latest.available_actions and self.hyp == "assign":
            return self._choose_click(frames, latest, G)
        if self.carry["attach_key"] is not None or (self.carry["contact_seen"] and modes
                                                    and not self.assignments and self.carry.get("tour_n", 0) < 40):
            self.cover_failed = False                              # the carry/contact task IS the goal: never fall to reach mode
        if not keys or self.hyp != "assign" or self.cover_failed:
            act, data = super().choose_action(frames, latest)
            self.last_key = int(act.value) if hasattr(act, "value") else None
            self.last_key_any = self.last_key
            return act, data
        ev = self._learn(G, latest, frames)
        self.step_n += 1
        reason = ""; key = None
        self._learn_carry(G, self.slots[self.active] if self.active is not None else None, ev)
        if self._budget_colours():
            self.counter_hist.append((self.attempt_actions, min(int((G == c).sum()) for c in self._budget_colours())))
        # ---- after a switch: known cycle -> no probe; else one probe move identifies the mover
        if self.switch_pending:
            nxt = self.order.get(self.switch_from) if (self.switch_from is not None and self.discovery_done) else None
            if nxt is not None and self.slots[nxt]["anchor"] is not None:
                self.active = nxt; self.switch_pending = False; self.switch_from = None
                ev["switch_predicted"] = nxt
            else:
                fresh = [k for k in keys if k not in self.switch_probe_tried]
                if not fresh:
                    self.switch_probe_tried = set(); fresh = keys
                key = max(fresh, key=lambda k: (self.probe_counts[k], self.rng.random())) if self.probe_counts else self.rng.choice(fresh)
                self.switch_probe_tried.add(key)
                reason = "probe after switch"
        slot = self.slots[self.active] if self.active is not None else None
        # ---- characterise the active mover: both axes
        if slot is not None and slot.get("probes", 0) >= 12 and slot["mask"] and slot["anchor"] is not None:
            self.discovered.add(self.active)                       # enough attempts: trust what we have
        if key is None and (slot is None or not slot["mask"] or slot["anchor"] is None or not self.vec
                            or (self.active not in self.discovered and slot["nmask"] < 8)):
            # ---- F62 (2026-09-06): futility bound.  When no anchor can be learned, this probe
            # loop has NO exit (the >=12-probe trust escape at the top requires an anchor) and
            # the agent probes forever — the cd82 L1-reliability root cause (livelocked runs show
            # 1400+ consecutive 'probe axis' steps).  Futility = characterisation EVIDENCE
            # STAGNATION, not probe count (healthy early probing runs 100+ steps): restart mover
            # discovery only after 120 probes with no growth in slots/moves/vectors/anchors.
            hw = (len(self.slots), sum(sl.get("nmask", 0) for sl in self.slots), len(self.vec),
                  sum(1 for sl in self.slots if sl.get("anchor") is not None))
            if hw != getattr(self, "_fp_hw", None):
                self._fp_hw = hw
                self.futile_probes = 0
            else:
                self.futile_probes += 1
                if self.futile_probes >= 120:
                    # a stubborn unanchorable mover: leave it — switch discovery to a different
                    # one (livelocked runs show a single slot probed 1400+ steps with ~no
                    # switches); with no switch key, restart characterisation outright.
                    self.futile_probes = 0
                    if modes:
                        self.log(f"[goal] {self.game} s{self.step_n} characterisation futile on "
                                 f"mover {self.active}: forcing discovery switch")
                        return self._switch(G, ev, modes, "futile: switch to another mover")
                    self._char_restart()
                    slot = None
            if slot is not None:
                slot["probes"] = slot.get("probes", 0) + 1
            if slot is not None and slot["axes"]:
                # alternate axes: two moves per axis (and back) characterise a mover without drifting
                nx = sum(1 for k in slot.get("probe_keys", []) if self.vec.get(k, (0, 0))[0] != 0)
                ny = len(slot.get("probe_keys", [])) - nx
                want_x = nx <= ny
                cand = [k for k, v in self.vec.items() if k in keys and ((v[0] != 0) if want_x else (v[1] != 0))] or keys
                pk = slot.setdefault("probe_keys", [])
                # go back along the last key of this axis when possible (stay near the start)
                last_same = [k for k in reversed(pk) if k in cand]
                key = ({1: 2, 2: 1, 3: 4, 4: 3}[last_same[0]] if last_same and {1: 2, 2: 1, 3: 4, 4: 3}[last_same[0]] in cand else self.rng.choice(cand))
                pk.append(key); reason = "probe axis"
            else:
                order = sorted(keys, key=lambda k: (self.probe_counts[k], self.rng.random()))
                key = order[0]; self.probe_counts[key] += 1; reason = "probe"
        # ---- discover every mover (cycle the switch until a known mover recurs)
        if key is None and modes and not self.discovery_done:
            if self.n_switch >= 8:
                self.discovery_done = True
            else:
                return self._switch(G, ev, modes, f"mover {self.active} ready ({len(slot['mask'])} px, {slot['nmask']} moves): discover next mover")
        if key is None and slot is not None and slot["anchor"] is not None and self.vec and (
                self.carry["carrying"] or self.carry["attach_key"] is not None or self.carry["contact_obj"] is not None
                or (self.carry["contact_seen"] and modes and not self.assignments and self.carry.get("tour_n", 0) < 40)):
            act = self._carry_policy(G, slot, keys, modes, ev)
            if isinstance(act, tuple) and act and act[0] == "PATH":
                if self.path:
                    key = self.path.pop(0); reason = act[1]
            elif isinstance(act, tuple) and act and act[0] == "KEY":
                key = act[1]; reason = act[2]
            elif act is not None:
                return act
        if key is None:
            # ---- assignment
            if not self.assignments:
                if not self._plan_assignments(G, ev):
                    if not self.slots:
                        key = self.rng.choice(keys); reason = "no movers yet: explore"
                    else:
                        self.cover_failed = True; reason = "no coverable target class: reach mode"
            if key is None and self.assignments:
                asg = self.assignments[self.assign_idx]
                if "assignment" in ev:
                    reason = f"assignment {self.assign_idx + 1}/{len(self.assignments)} class {self.assign_class}: " + \
                             ", ".join(f"m{k}->{v}" for k, v in asg.items())
                    self.place_steps = 0; self.wait_steps = 0; self.pose_cycled = 0
                    self.attempted_assign.add(self._hypo_key(asg))
                # is the active mover at its assigned position?
                target = asg.get(self.active)
                if target is None or slot["anchor"] == target:
                    slot["placed"] = True
                    unplaced = [i for i, p in asg.items() if not self.slots[i]["placed"] or self.slots[i]["anchor"] != p]
                    # ---- F62b (2026-09-06): placement-switch ping-pong bound.  If the switch
                    # cycle never REACHES the unplaced mover(s) (phantom/unswitchable slot), the
                    # placed movers alternate "switch towards" forever (observed: 2500 steps of
                    # mover-3/mover-4 ping-pong on cd82).  After 16 rounds toward the same
                    # unplaced set, drop those movers from the assignments and proceed best-effort.
                    if unplaced:
                        pp = (tuple(sorted(unplaced)), self.assign_idx)
                        self._pp_n = self._pp_n + 1 if getattr(self, "_pp_last", None) == pp else 1
                        self._pp_last = pp
                        if self._pp_n >= 16:
                            self.log(f"[goal] {self.game} s{self.step_n} switch never reaches "
                                     f"mover(s) {unplaced}: dropping them from assignments")
                            for a in self.assignments:
                                for i in unplaced:
                                    a.pop(i, None)
                            self._pp_last = None
                            unplaced = []
                    if unplaced:
                        if modes:
                            return self._switch(G, ev, modes, f"mover {self.active} placed: switch towards {unplaced}")
                        key = self.rng.choice(keys); reason = "cannot switch: explore"
                    else:
                        g = self.avatar.get(self.active)
                        if modes and (g is not None or self.order) and getattr(self, "pose_cycled", 0) < 1 and not ABL_NO_POSE_CYCLE:
                            # placed with no effect: a pose assignment is satisfied by SOME pose of the
                            # group at this position -- tour the switch cycle in place once (each switch
                            # replaces the pose here) before abandoning the position
                            self.pose_cycled = 1
                            return self._switch(G, ev, modes, f"placed, no effect: cycle poses in place")
                        if True:
                            self.pose_cycled = 0
                            self.assign_idx += 1
                            for s in self.slots:
                                s["placed"] = False
                            if self.assign_idx >= len(self.assignments):
                                self.assignments = []
                                if not self._plan_assignments(G, ev):
                                    self.cover_failed = True; reason = "assignments exhausted: reach mode"
                                    key = self.rng.choice(keys)
                                else:
                                    reason = "next class"; key = self.rng.choice(keys)
                            else:
                                asg = self.assignments[self.assign_idx]
                                self.attempted_assign.add(self._hypo_key(asg))
                                reason = f"no level-up: assignment {self.assign_idx + 1}/{len(self.assignments)}: " + \
                                         ", ".join(f"m{k}->{v}" for k, v in asg.items())
                                self.wait_steps = 0; self.place_steps = 0; self.pose_cycled = 0
                                key = self.rng.choice(keys)
                else:
                    if not self.path:
                        self.path = self._plan(G, slot["anchor"], target) or []
                    left = self._budget_left(G)
                    if self.path and left is not None and len(self.path) + 1 > left and self.attempt_actions > 0:
                        self.trace.append({"step": self.step_n, "level": self.level, "phase": "reset", "player": list(slot["anchor"]),
                                           "key": 0, "reason": f"plan {len(self.path)} > budget {left:.0f}: RESET", "events": ev})
                        self.log(f"[goal] {self.game} s{self.step_n} L{self.level} RESET: plan {len(self.path)} > budget left {left:.0f}")
                        self.attempt_actions = 0; self.counter_hist = []; self.path = []
                        self.blocked_edges = set()
                        for s2 in self.slots:
                            s2["anchor"] = None
                        self.assignments = []; self.attempted_assign = set(); self.pending = {}
                        self.last = None; self.prev_G = None; self.prev_stats = None
                        return GameAction.RESET, None
                    if self.path:
                        key = self.path.pop(0); reason = reason or f"to {target}"
                        self.place_steps += 1
                        if self.place_steps > MAX_PLACE_STEPS:
                            self.assign_idx += 1; self.place_steps = 0
                            for s in self.slots:
                                s["placed"] = False
                            if self.assign_idx >= len(self.assignments):
                                self.assignments = []
                            reason = "placement budget exceeded: next assignment"
                    else:
                        reason = f"no path {slot['anchor']}->{target}: next assignment"
                        self.assign_idx += 1
                        if self.assign_idx >= len(self.assignments):
                            self.assignments = []
                        key = self.rng.choice(keys)
        if key is None:
            self.step_n -= 1
            self.prev_G = None
            act, data = super().choose_action(frames, latest)
            self.last_key = int(act.value) if hasattr(act, "value") else None
            self.last_key_any = self.last_key
            return act, data
        # ---- act
        anchor = slot["anchor"] if slot else None
        pos = anchor if anchor is not None else self._player_pos(G)
        dest_cell = None; dest_c = mid_c = None
        if pos is not None and key in self.vec:
            dx, dy = self.vec[key]; dest_cell = (pos[0] + dx, pos[1] + dy)
            dest_c, mid_c = self._edge_features(G, pos, key)
        self.last = (key, pos, dest_cell, dest_c, mid_c)
        self.last_key = key; self.last_key_any = key
        if anchor is not None:
            self.tested.add((anchor, key))
        self.prev_G = G; self.prev_stats = _colour_stats(G, self._bg(G))
        self.level_actions[self.level] += 1; self.attempt_actions += 1
        rec = {"step": self.step_n, "level": self.level, "phase": "assign", "player": list(anchor) if anchor else None,
               "key": key, "reason": reason, "assignment": ({int(k): list(v) for k, v in self.assignments[self.assign_idx].items()}
                                                           if self.assignments and self.assign_idx < len(self.assignments) else None),
               "path_left": len(self.path), "vec": {k: list(v) for k, v in self.vec.items()},
               "movers": [{"i": i, "mask": len(s["mask"]), "anchor": s["anchor"], "placed": s["placed"], "colours": sorted(s["colours"])} for i, s in enumerate(self.slots)],
               "deaths": self.deaths, "events": ev}
        self.trace.append(rec)
        if (ev and set(ev) - {"moved", "blocked"}) or ("assignment" in reason) or self.step_n % 10 == 1:
            self.log(f"[goal] {self.game} s{self.step_n} L{self.level} a={anchor} key={key} {reason} ev={ {k: v for k, v in ev.items() if k not in ('moved',)} }")
        return GameAction.from_id(key), None
