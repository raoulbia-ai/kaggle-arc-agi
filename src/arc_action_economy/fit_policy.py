"""Fit-the-piece policy for click games (2026-08-30; second version after the r11l trace).

Goal family observed in the level-up probe: put a piece INTO its matching outline/cup.
Nothing here is specific to any game. The priors are core-knowledge ones:
  * a hollow shape is a place something fits; a piece of the same colour belongs there;
  * clicking somewhere moves things by a rule you can measure: probe a few clicks, fit
    piece_centre ~= a + k * click per axis, invert it to land the piece;
  * if the inverted click is impossible (off the board) or does not work, the configuration
    must change first: click on another movable thing, then measure again;
  * bounded attempts everywhere; when a piece never responds, try the next piece; when all
    pieces fail, try the next target.
Everything is tracked by appearance (colour, size bucket); ids are not stable frame to frame.
"""
from __future__ import annotations
import os
import random

from .goal import resolve, sig
from .regions import Region, find_regions, fit_distance, fits

PROBE_OFFSETS = [(0, 0), (12, 0), (0, 12)]        # distinct clicks so both axes can be fitted
MAX_SOLVES, MAX_STRUCTURAL, WAIT_FIT = 3, 7, 4


def centre(o):
    xs = [x for x, _ in o.cells]; ys = [y for _, y in o.cells]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def region_key(r: Region):
    return (r.kind, r.colour, r.x0, r.y0, r.w, r.h)


class FitPolicy:
    def __init__(self, game: str, rng: random.Random, border: int, log=print):
        self.game, self.rng, self.border, self.log = game, rng, border, log
        self.level = None
        self.trace = [] if os.getenv("ARC_FIT_TRACE") else None
        self._last_xy = None
        self._fresh()

    def _fresh(self):
        self.moved_sigs: dict = {}
        self.tried_regions: set = set()
        self.region = None
        self.piece_sig = None
        self.pieces_tried: set = set()
        self._reset_piece_state()

    def _reset_piece_state(self):
        self.samples: list = []            # (click xy, piece centre after)
        self.probes: list = []
        self.solves = 0
        self.structural = 0
        self.structural_hyps: list = []
        self.last = None                   # (xy, dist before)
        self.fit_steps = 0
        self.no_response = 0
        self.probed = False

    # ---- bookkeeping from transitions
    def observe_transitions(self, transitions):
        for pobjs, act, cobjs, *_ in transitions[-1:]:
            p = {o.oid: o for o in pobjs}
            for c in cobjs:
                if c.oid in p and p[c.oid].colour == c.colour and (p[c.oid].x0, p[c.oid].y0) != (c.x0, c.y0):
                    self.moved_sigs[sig(c)] = self.moved_sigs.get(sig(c), 0) + 1
            if act.startswith("click") and self.trace is not None:
                big = lambda objs: {f"{o.colour}/{len(o.cells)}": centre(o) for o in objs if len(o.cells) >= 4}
                self.trace.append({"act": act, "click": self._last_xy, "before": big(pobjs), "after": big(cobjs)})

    # ---- selection
    def _regions(self, objs):
        by = {o.oid: o for o in objs}
        def static(r):                      # made of things that move (a rod's dots) -> not a target
            return all(self.moved_sigs.get(sig(by[m]), 0) < 3 for m in r.members if m in by)
        return [r for r in find_regions(objs) if static(r) and len(r.interior) >= 4]

    def _pick_region(self, objs):
        cands = [r for r in self._regions(objs) if region_key(r) not in self.tried_regions]
        if not cands:
            return None
        colours = {o.colour for o in objs if len(o.cells) >= 4}
        cands.sort(key=lambda r: (r.kind != "outline", r.colour not in colours, -len(r.interior)))
        return cands[0]

    def _pick_piece(self, objs):
        """Colour-matched solid objects first (whether or not they have moved yet), then movers."""
        solids = [o for o in objs if len(o.cells) >= 4]
        cands = []
        if self.region is not None:
            cands += [sig(o) for o in solids if o.colour == self.region.colour and len(o.cells) <= 4 * len(self.region.interior)]
        cands += [s for s, _ in sorted(self.moved_sigs.items(), key=lambda kv: -kv[1]) if s[1] >= 1]
        seen, out = set(), []
        for s in cands:
            if s not in seen and s not in self.pieces_tried:
                seen.add(s); out.append(s)
        return out[0] if out else None

    def _movers(self, objs, piece):
        """Things whose clicking may change the configuration: every solid object near the piece,
        movers first, then the rest (an anchor has not moved precisely because it is the anchor)."""
        ms = [o for o in objs if 4 <= len(o.cells) <= 60 and sig(o) != self.piece_sig]
        px, py = centre(piece)
        ms.sort(key=lambda o: (sig(o) not in self.moved_sigs, abs(centre(o)[0] - px) + abs(centre(o)[1] - py)))
        return ms[:6]

    def _click(self, x, y, lab):
        b = self.border
        xy = (max(0, min(63, int(round(x)) + b)), max(0, min(63, int(round(y)) + b)))
        self.last = (xy, self._d); self._last_xy = xy
        return {"name": "click", "x": xy[0], "y": xy[1], "term": f"click:fit-{lab}"}

    # ---- response model
    def _solve(self):
        pts = {}
        for xy, c in self.samples:
            pts[xy] = c
        if len(pts) < 2:
            return None, None
        xs = list(pts.items()); out, ks = [], []
        for ax in (0, 1):
            u = [xy[ax] - self.border for xy, _ in xs]; v = [c[ax] for _, c in xs]
            mu, mv = sum(u) / len(u), sum(v) / len(v)
            var = sum((a - mu) ** 2 for a in u)
            if var < 1e-6:
                return None, None
            k = sum((a - mu) * (b - mv) for a, b in zip(u, v)) / var
            ks.append(k)
            if abs(k) < 0.08:
                return None, ks
            out.append((self.region.centre[ax] - (mv - k * mu)) / k)
        return (out[0], out[1]), ks

    def _is_cursor(self):
        pts = {xy: c for xy, c in self.samples}
        return len(pts) >= 2 and all(abs(c[0] - (xy[0] - self.border)) < 2.5 and abs(c[1] - (xy[1] - self.border)) < 2.5
                                     for xy, c in pts.items())

    # ---- the step
    def step(self, objs, levels_now: int, cands):
        if not any(c["name"] == "click" for c in cands):
            return None
        if self.level != levels_now:                     # new level: new board
            self.level = levels_now; self._fresh()
            self.log(f"[fit] {self.game}: level {levels_now} -- fresh start; regions {[(r.kind, r.colour, (r.x0, r.y0), (r.w, r.h)) for r in self._regions(objs)]}")
        if self.region is None:
            self.region = self._pick_region(objs)
            if self.region is None:
                return None
            self.pieces_tried = set(); self.piece_sig = self._pick_piece(objs); self._reset_piece_state()
            if self.piece_sig is None:
                self.tried_regions.add(region_key(self.region)); self.region = None
                return None
            self.log(f"[fit] {self.game}: target {self.region.describe()} | piece {self.piece_sig}")
        piece = resolve(objs, self.piece_sig)
        if piece is None:
            self.no_response += 1
            if self.no_response > 6:
                return self._next_piece(objs, "piece not visible")
            return None
        self._d = d = fit_distance(piece, self.region)
        if self.last is not None:
            self.samples.append((self.last[0], centre(piece)))
        # 1. fits: wait for the engine to count it; if nothing happens, this was not the goal
        if fits(piece, self.region):
            self.fit_steps += 1
            self.log(f"[fit] {self.game}: piece {self.piece_sig} FITS {self.region.describe()} (d={d:.1f}) wait {self.fit_steps}")
            if self.fit_steps > WAIT_FIT:
                self.tried_regions.add(region_key(self.region)); self.region = None
                return None
            self.last = None
            return {"name": "click", "x": int(self.region.centre[0]) + self.border, "y": int(self.region.centre[1]) + self.border, "term": "click:fit-wait"}
        # 2. probes: distinct clicks around the target so the response can be measured
        if not self.probes and not self.probed:
            rx, ry = self.region.centre
            self.probes = [(rx + dx, ry + dy) for dx, dy in PROBE_OFFSETS]; self.probed = True
        if self.probes:
            x, y = self.probes.pop(0)
            return self._click(x, y, "probe")
        # 3. solve from the measured response
        solve, ks = self._solve()
        if solve is None and ks is not None:             # measured, and the piece does not follow the click
            return self._next_piece(objs, f"no response (k={[round(k, 2) for k in ks]})")
        if ks is not None and all(abs(k - 1) < 0.12 for k in ks) and self._is_cursor():
            return self._next_piece(objs, "this is the cursor, not a piece")
        if solve is not None:
            x, y = solve
            on_board = 0 <= x < 60 and 0 <= y < 60
            if on_board and self.solves < MAX_SOLVES:
                self.solves += 1
                self.log(f"[fit] {self.game}: model k={[round(k, 2) for k in ks]} -> click ({x:.0f},{y:.0f}) (solve {self.solves}, d={d:.1f})")
                return self._click(x, y, "solve")
            # 4. impossible or failed: change the configuration (click a movable thing), then re-measure
            if self.structural < MAX_STRUCTURAL:
                if not self.structural_hyps:
                    self.structural_hyps = [(centre(o)[0], centre(o)[1], f"mover-{o.colour}") for o in self._movers(objs, piece)]
                    self.structural_hyps.append((centre(piece)[0], centre(piece)[1], "piece"))
                if self.structural_hyps:
                    x, y, lab = self.structural_hyps.pop(0); self.structural += 1
                    self.samples, self.probes, self.solves, self.probed = [], [], 0, False
                    self.log(f"[fit] {self.game}: solve {'off-board' if not on_board else 'failed'} ({x:.0f},{y:.0f}) -> structural click {lab} ({self.structural}/{MAX_STRUCTURAL}), re-measure (d={d:.1f})")
                    spec = self._click(x, y, "structural-" + lab); self.last = None   # no sample from this click
                    return spec
        return self._next_piece(objs, "attempts exhausted")

    def _next_piece(self, objs, why):
        self.log(f"[fit] {self.game}: piece {self.piece_sig} on {self.region.describe()}: {why} -> next piece")
        self.pieces_tried.add(self.piece_sig); self.piece_sig = self._pick_piece(objs); self._reset_piece_state()
        if self.piece_sig is None:
            self.log(f"[fit] {self.game}: no piece left for {self.region.describe()} -> next target")
            self.tried_regions.add(region_key(self.region)); self.region = None
        return None
