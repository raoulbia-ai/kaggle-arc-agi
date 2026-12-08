"""ProgramMixin -- a trigger that EXECUTES A PROGRAM (2026-08-30/31, tn36).

A press whose animation moves an object step by step, with a cursor visiting a sequence of
regions, is a program trigger: the regions are instruction SLOTS, a slot's appearance (its pixel
patch) is its STATE, and each state is a step of the mover -- learned exactly like a key's step
vector, attributed frame by frame to the slot the cursor is on.  Clicking inside a slot changes
its state (a learned transition table keyed by (state, click offset), shared across slots).  The
mover returns to its start after the run unless the level ends, so the mover is transient: its
persistent anchor is its start position.

Nothing here is specific to a game: which object is the button, where the slots are, how many
there are, what the glyphs mean, which click offsets change them, and the step of each state are
all measured in-episode.  Generic priors: a cursor is a component that appears in a frame and is
gone or elsewhere in the next; the mover's step during the cursor's visit belongs to that slot;
the same glyph means the same step everywhere.

Planning reuses the parent's Dijkstra over step vectors (`_plan`) with the glyph states as the
action labels, pads the path with a no-op state, writes the program by shortest toggle paths and
presses the button; every run re-measures the table (a blocked step updates passability).
"""
from __future__ import annotations

import collections
import os

import numpy as np

ABL_NO_PROGRAM = os.getenv("ARC_CLICK_NO_PROGRAM") == "1"       # never learn a program trigger
ABL_RANDOM_ROUTING = os.getenv("ARC_CLICK_RANDOM_ROUTING") == "1"  # steps attributed to a random slot
ABL_RANDOM_PROGRAM = os.getenv("ARC_CLICK_RANDOM_PROGRAM") == "1"  # the planner's program replaced by a random one
MAX_PROBE_NO_POINTER = 3


class ProgramMixin:
    def _prog_reset(self):
        self.prog = None                       # {"button": (colour, pos), "click": (x, y), "slots": [...], "order": [...], "mover": i}
        self.step_tab = collections.defaultdict(collections.Counter)   # state -> Counter of observed steps
        self.toggle_tab = {}                   # (state, offset) -> new state
        self.tried_off = set()                 # (state, offset) tried
        self.known_states = set()
        self.n_probe = 0
        self.prog_presses = 0

    def _prog_level_reset(self):
        self.prog = None                       # slots and the mover are re-discovered; glyph semantics persist
        self.n_probe = 0
        self.prog_presses = 0

    # ------------------------------------------------------------------ perception
    def _patch(self, G, bbox):
        x0, y0, x1, y1 = bbox
        return tuple(G[y0:y1 + 1, x0:x1 + 1].flatten().tolist())

    def _learn_run(self, prev_G, anim, click, on_obj, ev):
        """a press with an animation: cursor regions in order, the mover's step per visited region."""
        from .click_control import _objects
        if ABL_NO_PROGRAM:
            return False
        bg = self._bg(prev_G)
        counter = self._all_counter()
        frames = [np.asarray(f) for f in anim]
        objs = [_objects(F, bg, counter) for F in frames]
        prev_objs = _objects(prev_G, bg, counter)
        visits = []                            # (cursor bbox, (prev obj, cur obj, step) of the mover or None)
        seq = [prev_G] + frames
        seq_objs = [prev_objs] + objs
        final_cells = {q["cells"] for q in seq_objs[-1]} | {q["cells"] for q in prev_objs}
        prev_shapes = {(o["colour"], o["shape"]) for o in prev_objs}
        for i in range(1, len(seq)):
            A, B = seq[i - 1], seq[i]
            pairs, vanished, appeared = self._match_objects(seq_objs[i - 1], seq_objs[i], A != B)
            moved = [(o, q, v) for o, q, v in pairs if v != (0, 0)]
            # the cursor: a transient component (absent before and after the run) of a shape the scene
            # did not have, not the button; the mover: a displaced object whose shape the scene has
            def fresh(q):                      # its pixels did not have this colour before the run (not a cut-up persistent object)
                return sum(1 for x, y in q["cells"] if prev_G[y, x] == q["colour"]) < 0.5 * len(q["cells"])
            cursors = [q for q in seq_objs[i] if q["cells"] not in final_cells and (q["colour"], q["shape"]) not in prev_shapes
                       and fresh(q)
                       and not (on_obj["bbox"][0] <= q["pos"][0] <= on_obj["bbox"][2] and on_obj["bbox"][1] <= q["pos"][1] <= on_obj["bbox"][3])]
            if not cursors:
                continue
            cur = max(cursors, key=lambda q: len(q["cells"]))
            mv = None
            for o, q, v in moved:
                if len(o["cells"]) >= 6 and (o["colour"], o["shape"]) in prev_shapes and o["cells"] != cur["cells"]:
                    mv = (o, q, v); break
            visits.append((cur["bbox"], mv))
        if len(visits) < 2 or sum(1 for _bb, mv in visits if mv is not None) < 1:
            return False
        # slots in visiting order (a bbox revisited is the same slot)
        slots = []
        for bb, _mv in visits:
            if bb not in slots:
                slots.append(bb)
        if len(slots) < 2:
            return False
        # the mover: the object displaced during the run; its persistent anchor = its start
        mover_i = None
        for bb, mv in visits:
            if mv is not None:
                o, q, v = mv
                mover_i = self._click_slot(o, prev_G) if mover_i is None else mover_i
                break
        if mover_i is None and self.prog is not None:
            mover_i = self.prog.get("mover")
        if mover_i is not None:
            s = self.slots[mover_i]
            o = next((mv[0] for bb, mv in visits if mv is not None), None)
            if o is not None:
                if not s["mask"]:
                    self._update_mask(s, set(o["cells"]), o["pos"], prev_G)
                s["anchor"] = o["pos"]
                s["shape"] = o["shape"]; s["ctrl"] = "program"; s["moves"] += 1
                self.seen_level.add(mover_i); self.discovered.add(mover_i)
        self.prog = {"button": (on_obj["colour"], on_obj["pos"]), "click": tuple(click), "slots": slots, "mover": mover_i}
        # attribute steps: the state of the visited slot (pre-press appearance) -> the mover's step
        pos = self.slots[mover_i]["anchor"] if mover_i is not None else None
        rng_slots = list(range(len(slots)))
        for bb, mv in visits:
            st = self._patch(prev_G, bb)
            self.known_states.add(st)
            v = mv[2] if mv is not None else (0, 0)
            tgt = st
            if ABL_RANDOM_ROUTING:
                tgt = self._patch(prev_G, slots[self.rng.choice(rng_slots)])
            self.step_tab[tgt][v] += 1
            # passability from the run: a state that usually moves but did not here is blocked at this position
            if pos is not None and self.step_tab.get(st):
                mode = self.step_tab[st].most_common(1)[0][0]
                if mode != (0, 0):
                    self.vec = {st: mode}
                    dest_c, mid_c = self._edge_features(prev_G, pos, st)
                    self.pass_tab[(st, dest_c, mid_c)][0 if v != (0, 0) else 1] += 1
                    pos = (pos[0] + v[0], pos[1] + v[1])
        ev["program"] = {"button": list(on_obj["pos"]), "slots": len(slots), "mover": mover_i,
                         "steps": {str(k)[:12]: {str(v): n for v, n in c.most_common(2)} for k, c in list(self.step_tab.items())[:8]}}
        return True

    def _slot_at(self, p):
        if not self.prog:
            return None
        for j, (x0, y0, x1, y1) in enumerate(self.prog["slots"]):
            if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
                return j
        return None

    def _learn_toggle(self, prev_G, G, click, ev):
        """a click inside a slot: (state, offset) -> new state (also no-ops); states seen become known."""
        if not self.prog:
            return
        j = self._slot_at(click)
        if j is None:
            return
        bb = self.prog["slots"][j]
        before, after = self._patch(prev_G, bb), self._patch(G, bb)
        off = (click[0] - bb[0], click[1] - bb[1])
        self.toggle_tab[(before, off)] = after
        self.tried_off.add((before, off))
        self.known_states.add(before); self.known_states.add(after)
        if after != before:
            ev["toggle"] = {"slot": j, "off": list(off)}

    # ------------------------------------------------------------------ planning
    def _toggle_path(self, s, t):
        """shortest sequence of offsets taking state s to state t through the learned transitions."""
        if s == t:
            return []
        prev = {s: None}; q = collections.deque([s])
        while q:
            u = q.popleft()
            for (st, off), nxt in self.toggle_tab.items():
                if st != u or nxt == u or nxt in prev:
                    continue
                prev[nxt] = (u, off); q.append(nxt)
                if nxt == t:
                    path = []; c = t
                    while prev[c] is not None:
                        c, o = prev[c]; path.append(o)
                    return path[::-1]
        return None

    def _explore_offset(self, G, j):
        """an untried click inside slot j on a glyph pixel (a pixel differing from the slot's dominant colour)."""
        bb = self.prog["slots"][j]
        st = self._patch(G, bb)
        x0, y0, x1, y1 = bb
        patch = G[y0:y1 + 1, x0:x1 + 1]
        dom = collections.Counter(patch.flatten().tolist()).most_common(1)[0][0]
        cands = [(int(x), int(y)) for y, x in np.argwhere(patch != dom)]
        cands.sort(key=lambda o: (o[1], o[0]))
        for off in cands:
            if (st, off) not in self.tried_off:
                return (bb[0] + off[0], bb[1] + off[1])
        return None

    def _program_step(self, G, M, P, ev):
        """next click towards placing mover M at P through the program: a toggle, an exploration, or the press."""
        if not self.prog or self.prog.get("mover") != M:
            return None, "no program for this mover"
        slots = self.prog["slots"]; n = len(slots)
        now = [self._patch(G, bb) for bb in slots]
        for st in now:
            self.known_states.add(st)
        # 1. every known state needs a measured step: make an unmeasured one appear, then press
        unmeasured = [st for st in self.known_states if st not in self.step_tab]
        if any(st in unmeasured for st in now):
            return self.prog["click"], "press: measure new states"
        if unmeasured:
            t = unmeasured[0]
            for j, st in enumerate(now):
                path = self._toggle_path(st, t)
                if path:
                    return (slots[j][0] + path[0][0], slots[j][1] + path[0][1]), f"toggle slot {j} towards unmeasured state"
        # 2. explore unknown toggles on the first slot while transitions are few
        for j in range(n):
            c = self._explore_offset(G, j)
            if c is not None and len(self.toggle_tab) < 12:
                return c, f"explore toggle slot {j}"
        # 3. plan with the measured steps
        vec = {st: c.most_common(1)[0][0] for st, c in self.step_tab.items() if c.most_common(1)[0][0] != (0, 0)}
        noop = [st for st, c in self.step_tab.items() if c.most_common(1)[0][0] == (0, 0)]
        if not vec:
            return None, "no moving state known"
        s = self.slots[M]
        if s["anchor"] is None:
            return None, "mover position unknown"
        saved_vec, saved_active = self.vec, self.active
        self.vec = vec; self.active = M
        try:
            path = self._plan(G, s["anchor"], P)
        finally:
            self.vec, self.active = saved_vec, saved_active
        if path is None or len(path) > n or (len(path) < n and not noop):
            return None, f"no program of <= {n} steps to {P}" if path is None or len(path) > n else "no no-op state to pad"
        program = list(path) + [noop[0]] * (n - len(path))
        if ABL_RANDOM_PROGRAM:
            program = [self.rng.choice(list(self.step_tab)) for _ in range(n)]
        for j, (st, want) in enumerate(zip(now, program)):
            if st == want:
                continue
            tp = self._toggle_path(st, want)
            if tp:
                return (slots[j][0] + tp[0][0], slots[j][1] + tp[0][1]), f"write slot {j}"
            c = self._explore_offset(G, j)
            if c is not None:
                return c, f"explore toggle slot {j} (need a path {str(st)[:8]}->{str(want)[:8]})"
            return None, "slot state unreachable with known toggles"
        self.prog_presses += 1
        ev["program_run"] = {"path": len(path), "slots": n}
        return self.prog["click"], f"press: run program ({len(path)} steps)"
