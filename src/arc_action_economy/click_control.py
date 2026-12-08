"""ClickMixin -- the click modality for GoalAgent (2026-08-30).

The movers, the static layer, the target classes and the assignment search are the GoalAgent's;
only the CONTROL MODEL differs.  Nothing here is specific to a game: no colours, coordinates,
counts, gains or orders are assumed; every quantity below is measured in-episode.

  * OBJECTS: 8-connected single-colour components (>= MIN_OBJ px); thin bars on the border (HUD)
    excluded per component.  A click's effect is read by matching the components that changed
    between the two frames (same colour, translation overlap >= 0.7): every match is one object
    displacement.  A displaced object is the mover whose anchor was at its previous position; a
    known shape at an unknown position re-uses its slot; anything else is a new mover.
  * POINTER: the mover that lands on the click (anchor = click + a constant offset).
  * COUPLING: for every other mover w = displacement / pointer displacement, measured on clicks
    that land on background (w = 0: unresponsive; w != 0: controllable through the pointer).
    A press on an object invalidates the couplings until the next background click.
  * TRIGGER: a click on an object is a press; its effect class is learned per appearance
    ("exchange": another object took the pointer's old place; "none").
  * CLICKABILITY: colour under the click -> [responded, nothing].
  * PLANNING: a target placement is inverted through pointer + coupling; when the inverse click
    is off-board or unclickable, the clickable click that brings the mover nearest is taken
    (closed loop, re-planned from the observed state); no progress -> press a trigger, ranked by
    shared colour with the mover and by the predicted progress after the exchange; a trigger
    after which the mover stops responding is not pressed again for that mover.
  * DISCOVERY: when no assignment is possible, press an untried object (ranked by shared colour
    with an uncovered target class), then re-measure the couplings with one background click.
  * PLACEMENTS for click movers: the position centring the mask on a member's footprint
    (footprint = cells plus enclosed pixels, so a hollow outline is "covered" by fitting into it).
"""
from __future__ import annotations

import collections
import os

import numpy as np
from arcengine import GameAction

from .nav_agent import _colour_stats
from .program_control import MAX_PROBE_NO_POINTER, ProgramMixin

ABL_NO_MODEL = os.getenv("ARC_CLICK_NO_MODEL") == "1"        # no learned response: random clicks
ABL_RANDOM_PLAN = os.getenv("ARC_CLICK_RANDOM_PLAN") == "1"  # response learned, click proposals random
ABL_NO_TRIGGER = os.getenv("ARC_CLICK_NO_TRIGGER") == "1"    # never press objects
ABL_NO_COUPLING = os.getenv("ARC_CLICK_NO_COUPLING") == "1"  # no coupling model: only the pointer is controllable
ABL_NO_OBSTACLE = os.getenv("ARC_CLICK_NO_OBSTACLE") == "1"  # no obstacle / corridor model for coupled movers
MIN_OBJ = 3
MAX_CLICK_STEPS = 40          # clicks per assignment before moving on
MAX_PRESSES = 4               # trigger presses per assignment before moving on
MIN_PROBE_SEP = 6             # a background probe must move the pointer this far on both axes


def _hud_component(x0, y0, x1, y1, W, H, counter=False):
    """a thin bar on the border: long, or of a counter colour (a budget bar that has shrunk)."""
    w, h = x1 - x0 + 1, y1 - y0 + 1
    long_ = 24 if not counter else 4
    return (w >= long_ and h <= 3 and (y0 <= 1 or y1 >= H - 2)) or (h >= long_ and w <= 3 and (x0 <= 1 or x1 >= W - 2))


def _objects(G, bg, counter=()):
    """8-connected single-colour components (>= MIN_OBJ px), HUD bars excluded."""
    H, W = G.shape
    seen = np.zeros_like(G, bool)
    out = []
    ys, xs = np.where(G != bg)
    for x0, y0 in zip(xs.tolist(), ys.tolist()):
        if seen[y0, x0]:
            continue
        c = int(G[y0, x0]); stack = [(x0, y0)]; seen[y0, x0] = True; cells = []
        while stack:
            x, y = stack.pop(); cells.append((x, y))
            for nx in (x - 1, x, x + 1):
                for ny in (y - 1, y, y + 1):
                    if 0 <= nx < W and 0 <= ny < H and not seen[ny, nx] and G[ny, nx] == c:
                        seen[ny, nx] = True; stack.append((nx, ny))
        if len(cells) < MIN_OBJ:
            continue
        bx0 = min(p[0] for p in cells); by0 = min(p[1] for p in cells)
        bx1 = max(p[0] for p in cells); by1 = max(p[1] for p in cells)
        if _hud_component(bx0, by0, bx1, by1, W, H, c in counter):
            continue
        out.append({"colour": c, "cells": frozenset(cells), "pos": (bx0, by0), "bbox": (bx0, by0, bx1, by1),
                    "shape": frozenset((x - bx0, y - by0) for x, y in cells)})
    return _merge_dot_objects(out, G, bg, counter)


def _merge_dot_objects(objs, G, bg, counter=(), max_dot=3, gap=2):
    """dots (<= max_dot px, plus the 1-2 px specks below MIN_OBJ) of one colour within Chebyshev distance
    `gap` of each other form one dotted object (a dotted outline is one thing)."""
    H, W = G.shape
    seen = np.zeros_like(G, bool)
    for o in objs:
        for x, y in o["cells"]:
            seen[y, x] = True
    specks = []
    ys, xs = np.where((G != bg) & ~seen)
    for x, y in zip(xs.tolist(), ys.tolist()):
        specks.append((int(G[y, x]), (x, y)))
    big = [o for o in objs if len(o["cells"]) > max_dot]
    groups = []
    items = [(o["colour"], set(o["cells"])) for o in objs if len(o["cells"]) <= max_dot] + [(c, {p}) for c, p in specks]
    for c, cells in items:
        near = [g for g in groups if g[0] == c and any(abs(x - qx) <= gap and abs(y - qy) <= gap for (x, y) in cells for (qx, qy) in g[1])]
        merged = set(cells)
        for g in near:
            merged |= g[1]; groups.remove(g)
        groups.append((c, merged))
    for c, g in groups:
        if len(g) < MIN_OBJ:
            continue
        xs_ = [p[0] for p in g]; ys_ = [p[1] for p in g]
        bx0, by0, bx1, by1 = min(xs_), min(ys_), max(xs_), max(ys_)
        if _hud_component(bx0, by0, bx1, by1, W, H, c in counter):
            continue
        big.append({"colour": c, "cells": frozenset(g), "pos": (bx0, by0), "bbox": (bx0, by0, bx1, by1),
                    "shape": frozenset((x - bx0, y - by0) for x, y in g)})
    return big


def _centre(obj):
    x0, y0, x1, y1 = obj["bbox"]
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    if (cx, cy) in obj["cells"]:
        return (cx, cy)
    return min(obj["cells"], key=lambda p: abs(p[0] - cx) + abs(p[1] - cy))


class ClickMixin(ProgramMixin):
    # ------------------------------------------------------------------ lifecycle
    def _click_reset(self):
        self.click_mode = False
        self.last_click = None
        self.pointer = None
        self.pointer_off = (0, 0)
        self.click_tab = collections.defaultdict(lambda: [0, 0])     # colour under click -> [responded, nothing]
        self.trigger_cls: dict = {}                                    # (colour, shape) -> "exchange" | "none"
        self.coupling_stale = False
        self.n_bg = 0
        self._objs_cur = None
        self.pending: dict = {}                                        # class -> assignment covered without a level-up
        self.tried_objects: set = set()
        self.bad_triggers = collections.defaultdict(set)               # mover -> slots pressed after which it stopped responding
        self.last_trigger = None                                       # (mover, pressed slot or None, pressed object key)
        self.click_steps = 0
        self.n_random = 0
        self.dead_clicks: set = set()
        self._prog_reset()
        self.block_tab = collections.defaultdict(lambda: [0, 0])     # colour under the pointer's box -> [ok, blocked]
        self.mover_block = collections.defaultdict(lambda: [0, 0])   # colour on a coupled mover's predicted box / corridor -> [ok, blocked]
        self.touch_count = collections.Counter()                     # colour -> responded clicks on which its pixels re-rendered (no rigid match)
        self.n_responded = 0
        self.bar_hist = collections.defaultdict(list)                # colour -> border-bar pixel counts per frame (this level)
        self.hud_colours: set = set()
        self.death_clicks: set = set()
        self.presses_this_assignment = collections.Counter()

    def _click_level_reset(self):
        self._prog_level_reset()
        self.coupling_stale = True
        self.n_bg = 0
        self.pending = {}
        self.tried_objects = set()
        self.bad_triggers = collections.defaultdict(set)
        self.last_trigger = None
        self.click_steps = 0
        self.n_random = 0
        self.dead_clicks = set()
        self.presses_this_assignment = collections.Counter()
        self.death_clicks = set()
        self.bar_hist = collections.defaultdict(list)
        for s in self.slots:
            s["w"] = None; s["w_hist"] = []; s["ctrl"] = "pointer" if s.get("ctrl") == "pointer" else None

    # ------------------------------------------------------------------ perception under clicks
    def _match_objects(self, prev_objs, cur_objs, diff):
        """changed objects matched prev -> cur by colour and translation overlap: [(prev, cur, v)], vanished, appeared."""
        touched_p = [o for o in prev_objs if any(diff[y, x] for x, y in o["cells"])]
        touched_c = [o for o in cur_objs if any(diff[y, x] for x, y in o["cells"])]
        pairs = []; used = set()
        for o in touched_p:
            best = None
            n_o = len(o["cells"])
            for j, q in enumerate(touched_c):
                if j in used or q["colour"] != o["colour"]:
                    continue
                n_q = len(q["cells"])
                if n_q < 0.85 * n_o:
                    continue
                a, ov = self._fit(q["cells"], o["shape"], near=q["pos"])
                if a is None or ov < 0.9 * n_o:                      # rigid translation (possibly merged into a larger blob)
                    continue
                if n_q > 1.18 * n_o and ov < 0.95 * n_o:
                    continue
                d = abs(a[0] - o["pos"][0]) + abs(a[1] - o["pos"][1])
                key = (-ov, d)
                if best is None or key < best[0]:
                    best = (key, j, a)
            if best is not None:
                _k, j, a = best; used.add(j)
                pairs.append((o, touched_c[j], (a[0] - o["pos"][0], a[1] - o["pos"][1])))
        matched_p = {id(o) for o, _q, _v in pairs}
        vanished = [o for o in touched_p if id(o) not in matched_p]
        appeared = [q for j, q in enumerate(touched_c) if j not in used]
        return pairs, vanished, appeared

    def _click_slot(self, o, G):
        """slot of a displaced object: anchored at its previous position; else an unanchored slot of the
        same shape and colour; else a new mover."""
        for i, s in enumerate(self.slots):
            a = s["anchor"]
            if a is not None and abs(a[0] - o["pos"][0]) <= 2 and abs(a[1] - o["pos"][1]) <= 2 and o["colour"] in s["colours"]:
                return i
        for i, s in enumerate(self.slots):
            if s["anchor"] is None and o["colour"] in s["colours"] and s.get("shape") == o["shape"]:
                return i
        self.slots.append({"mask": set(), "anchor": None, "colours": {o["colour"]}, "primary": o["colour"],
                           "rel_count": collections.Counter(), "nmask": 0, "axes": set(), "moves": 0, "placed": False,
                           "shape": o["shape"], "ctrl": None, "w": None, "w_hist": [], "hits": 0, "off_hist": [],
                           "pix_colours": collections.Counter()})
        return len(self.slots) - 1

    def _learn_click(self, G, prev_G, click, ev, anim=None):
        bg = self._bg(G)
        diff = prev_G != G
        self._update_hud(G)
        prev_objs = self._objs_cur if self._objs_cur is not None else _objects(prev_G, self._bg(prev_G), self._all_counter())
        cur_objs = _objects(G, bg, self._all_counter())
        self._objs_cur = cur_objs
        pairs, vanished, appeared = self._match_objects(prev_objs, cur_objs, diff)
        moved = [(o, q, v) for o, q, v in pairs if v != (0, 0)]
        cx, cy = click
        ccol = int(prev_G[cy, cx])
        hits = [o for o in prev_objs if o["bbox"][0] <= cx <= o["bbox"][2] and o["bbox"][1] <= cy <= o["bbox"][3]]
        on_cells = [o for o in hits if (cx, cy) in o["cells"]]
        on_obj = (min(on_cells, key=lambda o: len(o["cells"])) if on_cells else
                  (min(hits, key=lambda o: len(o["cells"])) if hits else None))
        ran = False
        if anim is not None and len(anim) > 2 and on_obj is not None:
            ran = self._learn_run(prev_G, anim, click, on_obj, ev)
        if anim is None or len(anim) <= 2:
            self._learn_toggle(prev_G, G, click, ev)
        responded = bool(moved or vanished or appeared or ran)
        self.click_tab[ccol][0 if responded else 1] += 1
        if responded:
            self.n_responded += 1
            for c in {o["colour"] for o in vanished} | {o["colour"] for o in appeared}:
                self.touch_count[c] += 1
        if not responded:
            self.dead_clicks.add((cx, cy))
        old_anchor = {i: s["anchor"] for i, s in enumerate(self.slots)}
        moves = {}
        H, W = G.shape
        for o, q, v in moved:
            i = self._click_slot(o, G)
            s = self.slots[i]
            # pixels that moved with this object: its cells plus shift-consistent changed pixels around its box
            x0, y0, x1, y1 = q["bbox"]
            if len(q["cells"]) > 1.18 * len(o["cells"]):
                a0 = (o["pos"][0] + v[0], o["pos"][1] + v[1])
                pix = {(a0[0] + dx, a0[1] + dy) for dx, dy in o["shape"]} & set(q["cells"])
                x0, y0 = a0; x1, y1 = a0[0] + max(dx for dx, dy in o["shape"]), a0[1] + max(dy for dx, dy in o["shape"])
                q = dict(q, pos=a0, bbox=(x0, y0, x1, y1), shape=o["shape"], cells=frozenset(pix))
            else:
                pix = set(q["cells"])
            for yy in range(max(0, y0 - 1), min(H, y1 + 2)):
                for xx in range(max(0, x0 - 1), min(W, x1 + 2)):
                    if G[yy, xx] == bg or (xx, yy) in pix:
                        continue
                    sx, sy = xx - v[0], yy - v[1]
                    if 0 <= sx < W and 0 <= sy < H and prev_G[sy, sx] == G[yy, xx] and diff[yy, xx]:
                        pix.add((xx, yy))
            s["moves"] += 1; s["axes"].add(0 if v[0] else 1)
            if v[0] and v[1]:
                s["axes"].add(1)
            self._update_mask(s, pix, q["pos"], G)
            s["shape"] = q["shape"]
            self.seen_level.add(i); self.discovered.add(i)
            moves[i] = v
            if s["placed"] and s["anchor"] != old_anchor.get(i):
                s["placed"] = False
        # objects that vanished with no match lose their anchor (hidden or transformed)
        for o in vanished:
            for i, s in enumerate(self.slots):
                a = s["anchor"]
                if a is not None and i not in moves and abs(a[0] - o["pos"][0]) <= 2 and abs(a[1] - o["pos"][1]) <= 2 and o["colour"] in s["colours"]:
                    s["anchor"] = None; s["placed"] = False
        # pointer: the mover whose centre landed on the click
        for i, v in moves.items():
            s = self.slots[i]
            if not s["mask"] or s["anchor"] is None:
                continue
            mw = max(dx for dx, dy in s["mask"]) + 1; mh = max(dy for dx, dy in s["mask"]) + 1
            ctr = (s["anchor"][0] + mw // 2, s["anchor"][1] + mh // 2)
            if abs(ctr[0] - cx) <= 1 and abs(ctr[1] - cy) <= 1:
                s["hits"] += 1; s["off_hist"].append((s["anchor"][0] - cx, s["anchor"][1] - cy))
        if not ABL_NO_MODEL:
            cand = [i for i, s in enumerate(self.slots) if s.get("hits", 0) >= 1]
            if cand:
                p = max(cand, key=lambda i: self.slots[i]["hits"])
                if p != self.pointer:
                    ev["pointer"] = p
                self.pointer = p
                self.slots[p]["ctrl"] = "pointer"
                self.pointer_off = collections.Counter(self.slots[p]["off_hist"]).most_common(1)[0][0]
        if on_obj is None:
            self._click_outcome_votes(prev_G, click, responded)
        ptr_old = old_anchor.get(self.pointer) if self.pointer is not None else None
        if (self.pointer is not None and self.pointer not in moves and responded and on_obj is None
                and self.slots[self.pointer]["mask"] and self.n_bg >= 1):
            # the pointer was not seen moving (occluded / merged) but the click responded: dead-reckon it
            s = self.slots[self.pointer]
            new_a = (cx + self.pointer_off[0], cy + self.pointer_off[1])
            if s["anchor"] != new_a:
                if s["anchor"] is not None:
                    moves[self.pointer] = (new_a[0] - s["anchor"][0], new_a[1] - s["anchor"][1])
                s["anchor"] = new_a; s["placed"] = False; ev["pointer_dead_reckoned"] = list(new_a)
        ptr_v = moves.get(self.pointer) if self.pointer is not None else None
        press = on_obj is not None and not (self.pointer is not None and ptr_old is not None
                                            and self._on_slot(self.pointer, (cx, cy), ptr_old))
        exchanged = []
        if press:
            cls = (on_obj["colour"], on_obj["shape"])
            self.tried_objects.add((on_obj["colour"], on_obj["pos"]))
            for j, v in moves.items():
                if j == self.pointer or ptr_old is None:
                    continue
                a = self.slots[j]["anchor"]
                if a is not None and abs(a[0] - ptr_old[0]) <= 2 and abs(a[1] - ptr_old[1]) <= 2:
                    exchanged.append(j)
            self.trigger_cls[cls] = "exchange" if exchanged else ("program" if ran else "none")
            ev["press"] = {"colour": on_obj["colour"], "effect": self.trigger_cls[cls], "exchanged": exchanged}
            if exchanged:
                self.coupling_stale = True
                if self.last_trigger is not None:
                    self.last_trigger = (self.last_trigger[0], exchanged[0], self.last_trigger[2])
        if ptr_v is not None and not exchanged and not ABL_NO_MODEL:
            if abs(ptr_v[0]) >= MIN_PROBE_SEP and abs(ptr_v[1]) >= MIN_PROBE_SEP:
                self.n_bg += 1
            for j, s in enumerate(self.slots):
                if j == self.pointer or s["anchor"] is None and j not in moves:
                    continue
                v = moves.get(j, (0, 0))
                ws = [v[k] / ptr_v[k] for k in (0, 1) if abs(ptr_v[k]) >= MIN_PROBE_SEP]
                if not ws:
                    continue
                w = float(np.mean(ws))
                s["w_hist"].append(w)
                recent = s["w_hist"][-3:]
                s["w"] = float(np.median(recent))
                if abs(s["w"]) < 0.05:
                    s["w"] = 0.0
                consistent = all(abs(x - s["w"]) <= 0.08 for x in recent)
                s["ctrl"] = "coupled" if (s["w"] and consistent and not ABL_NO_COUPLING) else None
            if abs(ptr_v[0]) >= 4 or abs(ptr_v[1]) >= 4:
                self.coupling_stale = False
            # a trigger after which the mover no longer responds is bad for that mover
            if self.last_trigger is not None:
                m, pressed, _key = self.last_trigger
                if m < len(self.slots) and pressed is not None and not self.slots[m]["w"]:
                    self.bad_triggers[m].add(pressed); ev["bad_trigger"] = [m, pressed]
                self.last_trigger = None
        if moves:
            ev["click_moves"] = {int(i): list(v) for i, v in moves.items()}
        for i, s in enumerate(self.slots):
            if s["placed"] and i in moves:
                s["placed"] = False
        return ev

    def _corridor(self, click, s, hc, n=24):
        """sample points of the segment from the click through mover s's predicted centre to the implied far end
        (mover = w * pointer + (1 - w) * far end): the straight connector a coupled mover hangs on."""
        w = s["w"]
        pw, ph = self._slot_size(s)
        dh = (click[0] + self.pointer_off[0] - hc[0], click[1] + self.pointer_off[1] - hc[1])
        mx = s["anchor"][0] + w * dh[0] + pw / 2; my = s["anchor"][1] + w * dh[1] + ph / 2
        k = 1.0 if abs(w - 0.5) < 0.05 else 0.0                     # the far end is determined only for a two-ended connector
        rx = mx + k * (mx - click[0]); ry = my + k * (my - click[1])
        ts = np.linspace(0, 1, n)
        return np.round(click[0] + ts * (rx - click[0])).astype(int), np.round(click[1] + ts * (ry - click[1])).astype(int)

    def _click_outcome_votes(self, prev_G, click, responded):
        """colours under the pointer's would-be box, and under every coupled mover's predicted box, vote for /
        against placements there (a wall the pointer cannot enter; an obstacle a coupled mover cannot enter)."""
        if self.pointer is None or not self.slots[self.pointer]["mask"]:
            return
        cx, cy = click
        H0, W0 = prev_G.shape
        mw, mh = self._slot_size(self.slots[self.pointer])
        bx, by = cx + self.pointer_off[0], cy + self.pointer_off[1]
        box = prev_G[max(0, by):min(H0, by + mh), max(0, bx):min(W0, bx + mw)]
        for c in np.unique(box):
            self.block_tab[int(c)][0 if responded else 1] += 1
        hc = self.slots[self.pointer]["anchor"]
        if hc is None:
            return
        dh = (bx - hc[0], by - hc[1])
        for j, s in enumerate(self.slots):
            if j == self.pointer or not s.get("w") or s["anchor"] is None or not s["mask"]:
                continue
            pw, ph = self._slot_size(s)
            px, py = s["anchor"][0] + int(round(s["w"] * dh[0])), s["anchor"][1] + int(round(s["w"] * dh[1]))
            box = prev_G[max(0, py):min(H0, py + ph), max(0, px):min(W0, px + pw)]
            cols = set(np.unique(box).tolist())
            xs_, ys_ = self._corridor(click, s, hc)
            inb = (xs_ >= 0) & (xs_ < W0) & (ys_ >= 0) & (ys_ < H0)
            cols |= set(prev_G[ys_[inb], xs_[inb]].tolist())
            for c in cols:
                self.mover_block[int(c)][0 if responded else 1] += 1

    def _learn_click_death(self, prev_G, click):
        """the click that preceded a GAME_OVER: deadly at that position, and a blocked vote for the colours under
        the predicted placements (an obstacle a mover must not enter)."""
        self.death_clicks.add(tuple(click)); self.dead_clicks.add(tuple(click))
        if prev_G is not None:
            self._click_outcome_votes(prev_G, click, False)

    def _bar_pixels(self, G, c):
        """pixels of colour c in thin bars along the border (rows/columns 0-1 and last two)."""
        H, W = G.shape
        n = 0
        for x in (0, 1, W - 2, W - 1):
            col = G[:, x] == c
            if col.sum() >= 4:
                n += int(col.sum())
        for y in (0, 1, H - 2, H - 1):
            row = G[y, :] == c
            if row.sum() >= 4:
                n += int(row.sum())
        return n

    def _update_hud(self, G):
        """a border bar whose length only ever shrinks (on >= 3 frames) is a budget bar; its colour is HUD."""
        for c in np.unique(G):
            c = int(c)
            if c == self._bg(G):
                continue
            n = self._bar_pixels(G, c)
            h = self.bar_hist[c]
            if h and h[-1] == n:
                continue
            h.append(n)
        self.hud_colours = set()
        for c, h in self.bar_hist.items():
            if len(h) >= 4 and all(b < a for a, b in zip(h, h[1:])) and h[0] >= 8:
                self.hud_colours.add(c)

    def _budget_colours(self):
        base = super()._budget_colours()
        return base | self.hud_colours if self.click_mode else base

    def _all_counter(self):
        return set(self.counter_colours) | self.hud_colours

    def _obstacle_colours(self, G):
        """colours a coupled mover (or its connector) was blocked on and never passed: never a mover's colour
        and never the colour of a coverable target class (targets and movers are not obstacles)."""
        movers = set()
        for s in self.slots:
            movers |= s["colours"]
        targets = {k[0] for k, v in self._target_classes(G).items() if k[1] <= 2}
        conn = self._connector_colours()
        return [c for c, (ok_, bl) in self.mover_block.items() if bl > 0 and bl >= ok_ and c not in movers and c not in targets
                and c not in conn and c not in self.hud_colours]

    def _connector_colours(self):
        """colours that re-render (no rigid match) on most responded clicks: connectors, not objects or targets."""
        if self.n_responded < 3:
            return set()
        return {c for c, n in self.touch_count.items() if n >= 0.5 * self.n_responded}

    def _on_slot(self, i, p, anchor=None):
        s = self.slots[i]; a = anchor if anchor is not None else s["anchor"]
        return a is not None and (p[0] - a[0], p[1] - a[1]) in s["mask"]

    # ------------------------------------------------------------------ control model queries
    def _clickable(self, G):
        """boolean map: pixels whose colour responded (or is untested), not on any object, not a click that
        did nothing this level, and where the pointer's mask fits on the board."""
        m = np.ones_like(G, bool)
        H, W = G.shape
        for c, (r, n) in self.click_tab.items():
            if r == 0 and n > 0:
                m &= G != c
        for o in (self._objs_cur or []):
            x0, y0, x1, y1 = o["bbox"]
            m[y0:y1 + 1, x0:x1 + 1] = False
        for x, y in self.dead_clicks:
            m[y, x] = False
        if self.pointer is not None and self.slots[self.pointer]["mask"]:
            mw, mh = self._slot_size(self.slots[self.pointer])
            ox, oy = self.pointer_off
            lo_x, lo_y = max(0, -ox), max(0, -oy)
            hi_x, hi_y = min(W, W - ox - mw + 1), min(H, H - oy - mh + 1)
            m[:, :lo_x] = False; m[:lo_y, :] = False
            if hi_x < W:
                m[:, hi_x:] = False
            if hi_y < H:
                m[hi_y:, :] = False
            blocked = [c for c, (ok_, bl) in self.block_tab.items() if bl > 0 and ok_ == 0]
            if blocked:
                wall = np.isin(G, blocked)
                # a click is blocked if any pixel of the pointer's box at that click is a wall colour
                ys, xs = np.where(wall)
                for x, y in zip(xs.tolist(), ys.tolist()):
                    m[max(0, y - oy - mh + 1):max(0, y - oy + 1), max(0, x - ox - mw + 1):max(0, x - ox + 1)] = False
        return m

    def _slot_size(self, s):
        return (max(dx for dx, dy in s["mask"]) + 1, max(dy for dx, dy in s["mask"]) + 1)

    def _slot_centre_off(self, s):
        mw = max(dx for dx, dy in s["mask"]) + 1; mh = max(dy for dx, dy in s["mask"]) + 1
        return (mw // 2, mh // 2)

    def _click_for(self, G, M, P, hc=None):
        """the click that brings mover M's anchor nearest to P under pointer + coupling (pointer anchor hc
        if given, else the pointer's current anchor): (click, predicted anchor, predicted distance) or None."""
        s = self.slots[M]
        cur = s["anchor"]
        if cur is None:
            return None
        ok = self._clickable(G)
        H, W = G.shape
        if M == self.pointer:
            c = (P[0] - self.pointer_off[0], P[1] - self.pointer_off[1])
            if 0 <= c[0] < W and 0 <= c[1] < H and ok[c[1], c[0]]:
                return c, P, 0
            return None
        if self.pointer is None or not s["w"]:
            return None
        hc = hc if hc is not None else self.slots[self.pointer]["anchor"]
        if hc is None:
            return None
        w = s["w"]
        ys, xs = np.mgrid[0:H, 0:W]
        dhx = xs + self.pointer_off[0] - hc[0]; dhy = ys + self.pointer_off[1] - hc[1]
        px = cur[0] + np.round(w * dhx).astype(int); py = cur[1] + np.round(w * dhy).astype(int)
        d = np.abs(px - P[0]) + np.abs(py - P[1])
        blocked_c = [] if ABL_NO_OBSTACLE else self._obstacle_colours(G)
        if blocked_c:
            wall = np.isin(G, blocked_c).astype(int)
            integ = np.zeros((H + 1, W + 1), int); integ[1:, 1:] = wall.cumsum(0).cumsum(1)
            for j, t in enumerate(self.slots):
                if j == self.pointer or not t.get("w") or t["anchor"] is None or not t["mask"]:
                    continue
                pw, ph = self._slot_size(t)
                qx = t["anchor"][0] + np.round(t["w"] * dhx).astype(int); qy = t["anchor"][1] + np.round(t["w"] * dhy).astype(int)
                x0 = np.clip(qx, 0, W); x1 = np.clip(qx + pw, 0, W); y0 = np.clip(qy, 0, H); y1 = np.clip(qy + ph, 0, H)
                cnt = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
                ok &= cnt == 0
                # the connector from the click through the mover to its implied far end
                wj = t["w"]; k = 1.0 if abs(wj - 0.5) < 0.05 else 0.0
                mx = t["anchor"][0] + wj * dhx + pw / 2; my = t["anchor"][1] + wj * dhy + ph / 2
                rx = mx + k * (mx - xs); ry = my + k * (my - ys)
                for tt in np.linspace(0, 1, 24):
                    sx = np.clip(np.round(xs + tt * (rx - xs)).astype(int), 0, W - 1)
                    sy = np.clip(np.round(ys + tt * (ry - ys)).astype(int), 0, H - 1)
                    ok &= wall[sy, sx] == 0
        ideal = (hc[0] - self.pointer_off[0] + (P[0] - cur[0]) / w, hc[1] - self.pointer_off[1] + (P[1] - cur[1]) / w)
        tie = np.abs(xs - ideal[0]) + np.abs(ys - ideal[1])
        score = d.astype(float) * 1000 + tie
        score[~ok] = np.inf
        if ABL_RANDOM_PLAN:
            cand = np.argwhere(ok)
            if not len(cand):
                return None
            y, x = cand[self.rng.randrange(len(cand))]
            return (int(x), int(y)), (int(px[y, x]), int(py[y, x])), int(d[y, x])
        k = int(np.argmin(score))
        y, x = divmod(k, W)
        if not np.isfinite(score[y, x]):
            return None
        d0 = abs(cur[0] - P[0]) + abs(cur[1] - P[1])
        if d[y, x] >= d0:
            return None
        return (int(x), int(y)), (int(px[y, x]), int(py[y, x])), int(d[y, x])

    def _pick_trigger(self, G, M, P):
        """object to press so that mover M can progress: known exchange class first, shared colour with M,
        then predicted progress after the exchange; never one after which M stopped responding."""
        if ABL_NO_TRIGGER:
            return None
        s = self.slots[M]
        cands = []
        conn = self._connector_colours()
        for o in (self._objs_cur or []):
            cls = (o["colour"], o["shape"])
            if self.trigger_cls.get(cls) == "none" or o["colour"] in conn:
                continue
            if self.pointer is not None and any(self._on_slot(self.pointer, p) for p in o["cells"]):
                continue
            j = next((i for i, t in enumerate(self.slots) if t["anchor"] is not None and abs(t["anchor"][0] - o["pos"][0]) <= 2
                      and abs(t["anchor"][1] - o["pos"][1]) <= 2 and o["colour"] in t["colours"]), None)
            if j is not None and (j in self.bad_triggers[M] or j == M or self.slots[j]["placed"]):
                continue
            if self.presses_this_assignment[(M, o["colour"], o["pos"])] >= 1 and j is None:
                continue                                              # pressed once for this mover already
            if self.presses_this_assignment[(M, o["colour"], o["pos"])] >= 2:
                continue
            ocols = {int(G[y, x]) for x, y in o["cells"]}
            x0, y0, x1, y1 = o["bbox"]
            inner = {int(v) for v in np.unique(G[y0:y1 + 1, x0:x1 + 1])} - {self._bg(G)}
            shared = 1 if (inner & s["colours"]) else 0
            c = _centre(o)
            hc = (c[0] + self.pointer_off[0], c[1] + self.pointer_off[1])
            r = self._click_for(G, M, P, hc=hc)
            prog = -1 if r is None else (abs(s["anchor"][0] - P[0]) + abs(s["anchor"][1] - P[1]) - r[2])
            known = 1 if self.trigger_cls.get(cls) == "exchange" else 0
            cands.append(((-known, -shared, -prog), c, o, j))
        if not cands:
            return None
        cands.sort(key=lambda t: t[0])
        return cands[0]

    def _bg_probe(self, G):
        """a background click that moves the pointer by >= MIN_PROBE_SEP on both axes (or any clickable pixel)."""
        ok = self._clickable(G)
        H, W = G.shape
        ref = None
        if self.pointer is not None and self.slots[self.pointer]["anchor"] is not None:
            a = self.slots[self.pointer]["anchor"]; ref = (a[0] - self.pointer_off[0], a[1] - self.pointer_off[1])
        elif self.last_click is not None:
            ref = self.last_click
        cand = np.argwhere(ok)
        if not len(cand):
            return (self.rng.randrange(W), self.rng.randrange(H))
        if ref is not None:
            far = [(int(x), int(y)) for y, x in cand if abs(x - ref[0]) >= MIN_PROBE_SEP and abs(y - ref[1]) >= MIN_PROBE_SEP
                   and 4 <= x < W - 4 and 4 <= y < H - 4]
            if far:
                return far[self.rng.randrange(len(far))]
        y, x = cand[self.rng.randrange(len(cand))]
        return (int(x), int(y))

    def _untried_object(self, G):
        """an object to press for discovery: untried, not the pointer, not a placed mover; shared colour with
        a target class lacking a compatible mover first, then nearest to the pointer."""
        want = set()
        classes = self._target_classes(G)
        conn = self._connector_colours()
        def lacking(cls):
            return not any(inner & s["colours"] for (_fp, _bb, inner) in classes[cls] for s in self.slots if s.get("ctrl"))
        if self.confirmed_class in classes and lacking(self.confirmed_class):
            for (_fp, _bb, inner) in classes[self.confirmed_class]:
                want |= inner
        else:
            for cls, members in classes.items():
                if cls[1] > 2 or not lacking(cls):
                    continue
                for (_fp, _bb, inner) in members:
                    want |= inner
        want -= conn | self.hud_colours
        best = None
        ptr = self.slots[self.pointer]["anchor"] if self.pointer is not None else None
        conn = self._connector_colours()
        for o in (self._objs_cur or []):
            key = (o["colour"], o["pos"])
            if key in self.tried_objects or o["colour"] in conn:
                continue
            if self.pointer is not None and self.slots[self.pointer]["anchor"] == o["pos"]:
                continue
            if any(s["placed"] and s["anchor"] == o["pos"] for s in self.slots):
                continue
            if self.trigger_cls.get((o["colour"], o["shape"])) == "none":
                continue
            x0, y0, x1, y1 = o["bbox"]
            inner = {int(v) for v in np.unique(G[y0:y1 + 1, x0:x1 + 1])} - {self._bg(G)}
            shared = 1 if inner & want else 0
            d = (abs(o["pos"][0] - ptr[0]) + abs(o["pos"][1] - ptr[1])) if ptr else -len(o["cells"])
            k = (-shared, d)
            if best is None or k < best[0]:
                best = (k, o)
        return best[1] if best else None

    # ------------------------------------------------------------------ placements for click movers
    def _click_placements(self, G, slot, members, allowed):
        """{covered subset: (anchor position, distance)}: the position centring the mask on each member."""
        if not slot["mask"] or slot["anchor"] is None:
            return {}
        mask = slot["mask"]; ax, ay = slot["anchor"]
        mw = max(dx for dx, dy in mask) + 1; mh = max(dy for dx, dy in mask) + 1
        H, W = G.shape
        out = {}
        for k in allowed:
            fp, (x0, y0, x1, y1), _inner = members[k]
            if len(fp) > 4 * len(mask):
                continue
            P = (x0 + (x1 - x0 + 1) // 2 - mw // 2, y0 + (y1 - y0 + 1) // 2 - mh // 2)
            if P[0] + mw // 2 < 0 or P[1] + mh // 2 < 0 or P[0] + mw // 2 >= W or P[1] + mh // 2 >= H:
                continue
            placed = {(P[0] + dx, P[1] + dy) for dx, dy in mask}
            cov = frozenset(j for j, (fp2, _b, _i) in enumerate(members) if placed & fp2)
            if not cov:
                continue
            d = (abs(P[0] - ax) + abs(P[1] - ay)) / 8.0
            if cov not in out or d < out[cov][1]:
                out[cov] = (P, d)
        return out

    # ------------------------------------------------------------------ policy
    def _budget_hud_count(self, G):
        cols = self._budget_colours()
        if not cols:
            return None
        H, W = G.shape
        tot = 0
        for c in cols:
            ys, xs = np.where(G == c)
            if not len(xs):
                continue
            for o in _objects(np.where(G == c, G, self._bg(G)), self._bg(G)):
                pass
            # count only pixels of thin border bars of this colour
            n = 0
            for x in (0, 1, W - 2, W - 1):
                col = (G[:, x] == c)
                if col.sum() >= 24:
                    n += int(col.sum())
            for y in (0, 1, H - 2, H - 1):
                row = (G[y, :] == c)
                if row.sum() >= 24:
                    n += int(row.sum())
            tot += n
        return tot

    def _choose_click(self, frames, latest, G):
        self.click_mode = True
        ev = self._learn(G, latest, frames)
        self.step_n += 1
        bg = self._bg(G)
        if self._objs_cur is None or self.prev_G is None:
            self._update_hud(G)
            self._objs_cur = _objects(G, bg, self._all_counter())
        hud = self._budget_hud_count(G)
        if hud is not None:
            self.counter_hist.append((self.attempt_actions, hud))
        reason = ""; click = None; M = None; pred = None
        # pending covers must still hold; a displaced mover re-opens its class
        for cls, asg in list(self.pending.items()):
            if any(self.slots[i]["anchor"] != p for i, p in asg.items()):
                del self.pending[cls]
                self.attempted_assign.discard(self._hypo_key(asg))
                ev["reopened"] = list(cls)
        if ABL_NO_MODEL:
            click = self._bg_probe(G); reason = "no model: random click"
        # ---- learn the pointer and the couplings from background clicks
        if click is None and (self.pointer is None or self.n_bg < 2 or (self.coupling_stale and not self.assignments)):
            if self.pointer is not None or self.n_probe < MAX_PROBE_NO_POINTER:
                click = self._bg_probe(G)
                reason = "probe bg" if self.pointer is None or self.n_bg < 2 else "re-measure couplings"
                if self.pointer is None:
                    self.n_probe += 1
        # ---- assignment
        if click is None:
            if not self.assignments:
                self._plan_assignments(G, ev)
            if self.assignments:
                asg = self.assignments[self.assign_idx]
                if "assignment" in ev:
                    reason = f"assignment {self.assign_idx + 1}/{len(self.assignments)} class {self.assign_class}: " + \
                             ", ".join(f"m{k}->{v}" for k, v in asg.items())
                    self.click_steps = 0; self.presses_this_assignment = collections.Counter()
                    self.attempted_assign.add(self._hypo_key(asg))
                unplaced = [i for i, p in asg.items() if self.slots[i]["anchor"] != p]
                for i, p in asg.items():
                    self.slots[i]["placed"] = self.slots[i]["anchor"] == p
                if not unplaced:
                    # covered, no level-up: keep it and try the next class
                    self.pending[self.assign_class] = dict(asg)
                    ev["pending"] = list(self.assign_class)
                    self.assignments = []; self.assign_idx = 0
                    if self._plan_assignments(G, ev):
                        asg = self.assignments[self.assign_idx]
                        reason = f"covered without level-up; next class {self.assign_class}: " + ", ".join(f"m{k}->{v}" for k, v in asg.items())
                        self.click_steps = 0
                        self.attempted_assign.add(self._hypo_key(asg))
                        unplaced = [i for i, p in asg.items() if self.slots[i]["anchor"] != p]
                    else:
                        unplaced = []
                if unplaced:
                    self.click_steps += 1
                    if self.click_steps > MAX_CLICK_STEPS:
                        self.assign_idx += 1; self.click_steps = 0
                        if self.assign_idx >= len(self.assignments):
                            self.assignments = []
                        reason = "click budget for this assignment exceeded: next"
                    else:
                        M = min(unplaced, key=lambda i: (0 if self.slots[i]["ctrl"] == "coupled" else 1 if self.slots[i]["ctrl"] == "pointer" else 2))
                        P = asg[M]
                        # side effects: a click through the pointer displaces every coupled placed mover
                        locked = [j for j, s in enumerate(self.slots) if s["placed"] and j != M and s.get("w") and j != self.pointer]
                        if self.slots[M].get("ctrl") == "program":
                            c, why = self._program_step(G, M, P, ev)
                            r = (c, None, 0) if c is not None else None
                            reason = reason or f"m{M} program: {why}"
                            if r is None:
                                ev["program_infeasible"] = why
                        else:
                            r = None if locked else self._click_for(G, M, P)
                        if r is not None:
                            click, pred, _d = r; reason = reason or f"m{M} -> {P} (at {self.slots[M]['anchor']}, w={self.slots[M]['w']})"
                        else:
                            t = None if (locked or M == self.pointer or self.slots[M].get("ctrl") == "program" or sum(self.presses_this_assignment.values()) >= 2 * MAX_PRESSES) else self._pick_trigger(G, M, P)
                            if t is not None:
                                _k, c, o, j = t
                                click = c; reason = f"m{M} stuck at {self.slots[M]['anchor']} -> press {o['colour']}@{o['pos']}"
                                self.last_trigger = (M, j, (o["colour"], o["pos"]))
                                self.tried_objects.add((o["colour"], o["pos"]))
                                self.presses_this_assignment[(M, o["colour"], o["pos"])] += 1
                                if j is not None:
                                    self.presses_this_assignment[(M, j)] += 1
                                    if self.presses_this_assignment[(M, j)] >= 2:
                                        self.bad_triggers[M].add(j)      # pressed twice for this mover without progress
                            else:
                                reason = f"m{M}: no click and no trigger ({'locked' if locked else 'stuck'}): next assignment"
                                self.assign_idx += 1; self.click_steps = 0
                                if self.assign_idx >= len(self.assignments):
                                    self.assignments = []
        # ---- discovery: press an untried object, then re-measure
        if click is None:
            o = self._untried_object(G) if not ABL_NO_TRIGGER else None
            if o is not None:
                click = _centre(o); reason = f"discover: press {o['colour']}@{o['pos']}"
                self.tried_objects.add((o["colour"], o["pos"]))
                self.coupling_stale = True
            else:
                click = self._bg_probe(G); reason = "nothing to plan: random background click"; self.n_random += 1
        # ---- act
        self.last = (6, None, None, None, None)
        self.last_key = None; self.last_key_any = 6
        self.last_click = click
        self.prev_G = G; self.prev_stats = _colour_stats(G, bg)
        self.level_actions[self.level] += 1; self.attempt_actions += 1
        rec = {"step": self.step_n, "level": self.level, "phase": "click", "click": list(click), "mover": M, "pred": list(pred) if pred else None,
               "reason": reason, "pointer": self.pointer,
               "assignment": ({int(k): list(v) for k, v in self.assignments[self.assign_idx].items()}
                              if self.assignments and self.assign_idx < len(self.assignments) else None),
               "movers": [{"i": i, "mask": len(s["mask"]), "anchor": s["anchor"], "placed": s["placed"], "colours": sorted(s["colours"]),
                           "ctrl": s.get("ctrl"), "w": s.get("w")} for i, s in enumerate(self.slots)],
               "deaths": self.deaths, "events": ev}
        self.trace.append(rec)
        if (ev and set(ev) - {"click_moves"}) or ("assignment" in reason) or self.step_n % 10 == 1 or "press" in reason:
            self.log(f"[click] {self.game} s{self.step_n} L{self.level} click={click} {reason} ev={ {k: v for k, v in ev.items() if k != 'click_moves'} }")
        return GameAction.ACTION6, {"x": int(click[0]), "y": int(click[1])}
