"""IV-2 movement-as-transport (docs/iv/iv2-spec-prereg.md component 2/3 support).

Pure planning helpers over VALIDATED/CANDIDATE movement operators: BFS a unit-step
action sequence that brings the mover adjacent to a target colour, and find an
in-place delay unit (a movement action predicted blocked by its own learned scope,
else an opposite-move pair).  Arrival is always verified by the caller on the real
grid - these plans are hypotheses built from learned rules, nothing more.
"""
from __future__ import annotations

import collections

import numpy as np

from .twins import bg_colour

UNIT = {(-1, 0), (1, 0), (0, 1), (0, -1)}


def mover_colour(fams, G0=None):
    """The controllable colour: the one with the most unit-move evidence.  Accepts the
    SAME optimistic evidence as move_ops.  When a reference grid is supplied, candidates
    must be MOVER-SIZED (<= 8 px): on boards where walls outnumber floor, the floor
    itself becomes an "object" whose complement mirrors every move and outvotes the
    real avatar - scenery-scale colours are never the controllable piece."""
    votes = collections.Counter()
    for fam in fams.values():
        for ef in fam.events.values():
            e = ef.event
            if len(e) != 4 or e[1] != "moved" or (abs(e[2]) + abs(e[3])) != 1:
                continue
            n = len(ef.obs)
            pres = sum(1 for _, p in ef.obs.values() if p)
            if ef.status in ("VALIDATED", "CANDIDATE") or (n >= 6 and pres >= 0.5 * n):
                votes[e[0]] += 1
    ranked = votes.most_common()
    if G0 is not None and ranked:
        import numpy as _np
        Ga = _np.asarray(G0)
        small = [(c, n) for c, n in ranked if 0 < int((Ga == c).sum()) <= 8]
        if small:
            ranked = small
    for c, n in ranked[:1]:
        if n >= 2:
            return c
    return None


def move_ops(fams, mover):
    """action sig -> (dy, dx, event_family) for unit-step moves of the mover colour.
    Adopted rules preferred; an UNSEPARATED/LEARNING move event still qualifies as an
    OPTIMISTIC op when it moves in a majority of tested states (its scope may be
    C1/C2-inexpressible - e.g. blocked by a colour SET) - transport plans are verified
    on the real grid anyway, so optimism costs retries, never correctness."""
    ops = {}
    best = {}
    for sig, fam in fams.items():
        for ef in fam.events.values():
            e = ef.event
            if len(e) != 4 or e[0] != mover or e[1] != "moved" or (e[2], e[3]) not in UNIT:
                continue
            n = len(ef.obs)
            pres = sum(1 for _, p in ef.obs.values() if p)
            adopted = ef.status in ("VALIDATED", "CANDIDATE")
            if adopted or (n >= 6 and pres >= 0.5 * n):
                score = (1 if adopted else 0, pres / max(1, n))
                if sig not in best or score > best[sig]:
                    best[sig] = score
                    ops[sig] = (e[2], e[3], ef)
    return ops


def mover_pos(G, mover):
    ys, xs = np.where(np.asarray(G) == mover)
    return (int(ys[0]), int(xs[0])) if len(ys) else None


def adjacent_cells(G, target_colour, start=None, floor=None):
    """walkable cells 4-adjacent to any cell of target_colour (mover's cell allowed).
    `floor` is the empirically observed walkable colour (what a vacated cell shows);
    background-by-frequency is only the fallback - on boards where walls outnumber
    floor the two DIFFER and frequency inverts the maze."""
    G = np.asarray(G)
    bg = floor if floor is not None else bg_colour(G)
    goals = set()
    H, W = G.shape
    for (ty, tx) in zip(*np.where(G == target_colour)):
        for dy, dx in UNIT:
            y, x = ty + dy, tx + dx
            if 0 <= y < H and 0 <= x < W and (int(G[y, x]) == bg or (y, x) == start):
                goals.add((int(y), int(x)))
    return goals


def bfs_steps(G, mover, ops, target_colour, goal_cells=None, floor=None):
    """Unit-step action sequence from the mover's position to any goal cell (default:
    any walkable cell 4-adjacent to target_colour).  Passable = floor cells (observed
    walkable colour; frequency-bg fallback).  None if unreachable."""
    G = np.asarray(G)
    bg = floor if floor is not None else bg_colour(G)
    start = mover_pos(G, mover)
    if start is None:
        return None
    goals = set(goal_cells) if goal_cells is not None \
        else adjacent_cells(G, target_colour, start, floor=floor)
    if not goals:
        return None
    if start in goals:
        return ()
    H, W = G.shape
    prev = {start: None}
    q = collections.deque([start])
    while q:
        cur = q.popleft()
        for sig, (dy, dx, _ef) in sorted(ops.items(), key=lambda kv: repr(kv[0])):
            nxt = (cur[0] + dy, cur[1] + dx)
            if nxt in prev or not (0 <= nxt[0] < H and 0 <= nxt[1] < W):
                continue
            if int(G[nxt[0], nxt[1]]) != bg:
                continue
            prev[nxt] = (cur, sig)
            if nxt in goals:
                steps = []
                p = nxt
                while prev[p] is not None:
                    p, s = prev[p]
                    steps.append(s)
                return tuple(reversed(steps))
            q.append(nxt)
    return None


def inert_sigs(fams, pad, ops):
    """Actions with strong global inertness evidence (>=8 obs, >=95% empty effects),
    excluding the pad and movement ops - safe in-place delay units of any length."""
    out = []
    for sig, fam in fams.items():
        if sig == pad or sig in ops or len(fam.obs) < 8:
            continue
        empty = sum(1 for _, fx in fam.obs.values() if not fx)
        if empty / len(fam.obs) >= 0.95:
            out.append(sig)
    return sorted(out, key=repr)


def delay_steps(G, feats, mover, ops, n, inert=(), floor=None):
    """n in-place delay actions at the mover's current position: a movement op whose own
    learned scope predicts NO move here (wall push); else a globally-inert non-pad
    action; else opposite-move pairs (even n only - grid parity makes odd in-place
    delays impossible without one of the first two).  None if n cannot be produced."""
    if n == 0:
        return ()
    for sig, (dy, dx, ef) in sorted(ops.items(), key=lambda kv: repr(kv[0])):
        if ef.predict(feats) is False:
            return (sig,) * n
    # geometric wall-push: the neighbouring cell is not background and the learned rule
    # does not positively claim the move works there.  If the cell turns out walkable
    # the mover drifts - the caller's adjacency verification catches that.
    G = np.asarray(G)
    bg = floor if floor is not None else bg_colour(G)
    pos = mover_pos(G, mover)
    if pos is not None:
        H, W = G.shape
        for sig, (dy, dx, ef) in sorted(ops.items(), key=lambda kv: repr(kv[0])):
            ny, nx = pos[0] + dy, pos[1] + dx
            if 0 <= ny < H and 0 <= nx < W and int(G[ny, nx]) != bg \
                    and ef.predict(feats) is not True:
                return (sig,) * n
    if inert:
        return (inert[0],) * n
    by_vec = {(dy, dx): sig for sig, (dy, dx, _ef) in ops.items()}
    for (dy, dx), sig in sorted(by_vec.items()):
        opp = by_vec.get((-dy, -dx))
        if opp and n % 2 == 0:
            return (sig, opp) * (n // 2)
    return None


def push_plan(G, floor, mover, dirs, obj_colour, target_cell):
    """Single-object Sokoban route: BFS over object positions, edges = pushes in the
    available push directions `dirs` (dy,dx tuples), requiring the pusher's cell
    (behind the object) to be PLAYER-REACHABLE around the current object position and
    the destination cell walkable.  Returns [(direction, count), ...] segments to bring
    the object onto target_cell, or None."""
    G = np.asarray(G)
    H, W = G.shape
    walk = (G == floor)
    ys, xs = np.where(G == obj_colour)
    if not len(ys):
        return None
    start_obj = (int(ys[0]), int(xs[0]))
    p0 = mover_pos(G, mover)
    if p0 is None:
        return None

    def reachable(frm, obj):
        seen = {frm}
        q = collections.deque([frm])
        while q:
            c = q.popleft()
            for dy, dx in UNIT:
                n = (c[0] + dy, c[1] + dx)
                if n in seen or not (0 <= n[0] < H and 0 <= n[1] < W):
                    continue
                if n == obj or not (walk[n] or n == target_cell):
                    continue
                seen.add(n)
                q.append(n)
        return seen

    # state: (obj position, player position class) - player class folded into
    # reachability checks per expansion (sufficient at these board sizes)
    best = {start_obj: (None, None, p0)}
    q = collections.deque([start_obj])
    while q:
        obj = q.popleft()
        _, _, pcur = best[obj]
        reach = reachable(pcur, obj)
        for d in dirs:
            behind = (obj[0] - d[0], obj[1] - d[1])
            dest = (obj[0] + d[0], obj[1] + d[1])
            if dest in best:
                continue
            if not (0 <= dest[0] < H and 0 <= dest[1] < W):
                continue
            if not (walk[dest] or dest == target_cell):
                continue
            if not (0 <= behind[0] < H and 0 <= behind[1] < W) or behind not in reach:
                continue
            best[dest] = (obj, d, obj)      # player ends on the object's old cell
            if dest == target_cell:
                segs = []
                cur = dest
                while best[cur][0] is not None:
                    prev, d2, _p = best[cur]
                    if segs and segs[-1][0] == d2:
                        segs[-1] = (d2, segs[-1][1] + 1)
                    else:
                        segs.append((d2, 1))
                    cur = prev
                return list(reversed(segs))
            q.append(dest)
    return None


def dkey(a, b):
    return f"d{min(a, b)}_{max(a, b)}"
