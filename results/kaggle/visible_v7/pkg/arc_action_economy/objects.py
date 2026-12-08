"""Object-level perception and rendering (PRD v3 R1). Model-free, exact.

v2 asked one small model to see the board, reason about the rule and draw the
result, from 359 examples. Only the reasoning needs learning (F22). This module
does the seeing and the drawing with plain code, and exposes the middle step as
a short text *transaction* the model can learn.

    board --perceive--> objects --(model)--> objects' --render--> board'

Everything here is exactly invertible, and that is verified on every recorded
frame by scripts/verify_objects.py before anything trains:

    render(perceive(board)) == board
    apply(transactions(a, b), a) == b

Coordinates are in the CROPPED frame (encoding.BORDER already removed), the
same frame v2 deltas use, so `transition_delta` and `cell_metrics` apply
unchanged to rendered output. The scoring bridge is therefore the v2 one.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .encoding import decode_grid, encode_grid

OBJFMT_VERSION = "objfmt1"          # 4-connectivity; "objfmt2" = 8-connectivity (see perceive)


def fmt_version(conn8: bool) -> str:
    return "objfmt2" if conn8 else OBJFMT_VERSION


@dataclass
class Obj:
    oid: str
    colour: int
    cells: frozenset  # of (x, y) in board coordinates

    @property
    def x0(self) -> int:
        return min(x for x, _ in self.cells)

    @property
    def y0(self) -> int:
        return min(y for _, y in self.cells)

    @property
    def shape(self) -> frozenset:
        """cells relative to the bbox origin -- what an object looks like, anywhere"""
        x0, y0 = self.x0, self.y0
        return frozenset((x - x0, y - y0) for x, y in self.cells)

    @property
    def wh(self) -> tuple[int, int]:
        xs = [x for x, _ in self.cells]
        ys = [y for _, y in self.cells]
        return max(xs) - min(xs) + 1, max(ys) - min(ys) + 1

    def moved(self, dx: int, dy: int) -> "Obj":
        return Obj(self.oid, self.colour, frozenset((x + dx, y + dy) for x, y in self.cells))


def _ids():
    """A, B, ..., Z, AA, AB, ... -- short, stable, readable in a prompt."""
    n = 0
    while True:
        s, k = "", n
        while True:
            s = chr(65 + k % 26) + s
            k = k // 26 - 1
            if k < 0:
                break
        yield s
        n += 1


def _NB8(x, y):
    return ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1),
            (x + 1, y + 1), (x + 1, y - 1), (x - 1, y + 1), (x - 1, y - 1))


def background(board: np.ndarray) -> int:
    vals, counts = np.unique(board, return_counts=True)
    return int(vals[counts.argmax()])


def perceive(board, bg: int | None = None, conn8: bool = False) -> list[Obj]:
    """Connected components of each non-background colour.

    conn8=True uses 8-neighbour connectivity. Measured on re86: 4-connectivity
    shatters striped sprites into many 1-cell objects that merge and split as
    they move (5.4 transaction lines per step, half of them shape changes);
    8-connectivity gives 3.5 lines per step with moves preserved. Merging
    colours into one object was also measured and is worse: a merged blob
    changes shape whenever any part of it changes, so moves vanish (156 vs 582
    on re86) and touching sprites fuse (toy4_push).

    Two touching regions of different colours are different objects. Ids are
    assigned in reading order (top-left first) so perception of a single frame
    is deterministic; `track()` makes them stable across frames.
    """
    g = np.asarray(board)
    if bg is None:
        bg = background(g)
    h, w = g.shape
    seen = np.zeros_like(g, dtype=bool)
    objs = []
    for y in range(h):
        for x in range(w):
            if seen[y, x] or g[y, x] == bg:
                continue
            col = int(g[y, x])
            comp, q = [], deque([(x, y)])
            seen[y, x] = True
            while q:
                cx, cy = q.popleft()
                comp.append((cx, cy))
                for nx, ny in _NB8(cx, cy) if conn8 else ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < w and 0 <= ny < h and not seen[ny, nx] and g[ny, nx] == col:
                        seen[ny, nx] = True
                        q.append((nx, ny))
            objs.append(Obj("?", col, frozenset(comp)))
    # reading order: top edge, then left edge, then colour -- deterministic
    objs.sort(key=lambda o: (o.y0, o.x0, o.colour))
    for o, oid in zip(objs, _ids()):
        o.oid = oid
    return objs


def render(objs: list[Obj], shape: tuple[int, int], bg: int) -> np.ndarray:
    out = np.full(shape, bg, dtype=np.int16)
    for o in objs:
        for x, y in o.cells:
            out[y, x] = o.colour
    return out


def track(prev: list[Obj], cur: list[Obj]) -> list[Obj]:
    """Re-label `cur` so objects that merely moved keep their id from `prev`.

    Match on (colour, shape), nearest origin first. Unmatched current objects
    get fresh ids not used in `prev`. This is what makes a transaction like
    "A (34,21)->(37,21)" meaningful across frames (R1.2).
    """
    used_prev, out = set(), []
    cands = sorted(
        ((abs(c.x0 - p.x0) + abs(c.y0 - p.y0), pi, ci)
         for pi, p in enumerate(prev) for ci, c in enumerate(cur)
         if p.colour == c.colour and p.shape == c.shape),
    )
    assigned: dict[int, str] = {}
    for _, pi, ci in cands:
        if pi in used_prev or ci in assigned:
            continue
        used_prev.add(pi)
        assigned[ci] = prev[pi].oid
    taken = {p.oid for p in prev}
    # An object that APPEARS mid-segment has no history, so a reading-order
    # letter would be arbitrary and differ between playthroughs ("M appeared"
    # here, "N appeared" there -- 23 of the 23 novel triples on ar25 were of this
    # kind). It is named by what it looks like instead: colour and size, with a
    # numeric suffix only if two identical-looking objects appear at once.
    # Appearance-based names for mid-segment appearances ("0_1x1#4") were tried
    # on 2026-08-24: the numeric suffix needed to keep ids unique varies between
    # playthroughs, so check_ids fell to 0.949 (ar25) / 0.923 (re86) and novelty
    # barely moved. Reverted to fresh reading-order letters, which pass check 1.
    fresh = (i for i in _ids() if i not in taken)
    for ci, c in enumerate(cur):
        out.append(Obj(assigned.get(ci) or next(fresh), c.colour, c.cells))
    return out


# ---------------------------------------------------------------------------
# transactions: the text the model reads and writes
# ---------------------------------------------------------------------------

def describe(objs: list[Obj]) -> str:
    """The observation line: `A 9@(34,21) 3x8 | B 4@(37,21) 3x8`."""
    parts = []
    for o in sorted(objs, key=lambda o: o.oid):
        w, h = o.wh
        parts.append(f"{o.oid} {o.colour}@({o.x0},{o.y0}) {w}x{h}")
    return " | ".join(parts) if parts else "empty"


def _mask_text(o: Obj) -> str:
    """Exact shape of one object as a small RLE grid: 1 = cell present, 0 = empty.

    Binary on purpose. The first version painted the object's own colour on 0,
    and objects of colour 0 -- which exist on cn04, ls20 and wa30 -- then
    decoded as solid rectangles. Caught by the G1 round-trip on the first frame.
    """
    w, h = o.wh
    g = np.zeros((h, w), dtype=np.int16)
    for x, y in o.shape:
        g[y, x] = 1
    return encode_grid(g)


def _mask_parse(text: str, colour: int, x0: int, y0: int) -> frozenset:
    g = decode_grid(text)
    ys, xs = np.nonzero(g == 1)
    return frozenset((int(x) + x0, int(y) + y0) for x, y in zip(xs, ys))


def transactions(prev: list[Obj], cur: list[Obj]) -> str:
    """What changed, as one line the model can learn to produce.

        A (34,21)->(37,21)              moved, same shape
        B gone                          disappeared
        C = 9@(10,4) 3x3:0*9            appeared or changed shape: full mask
        none                            nothing changed

    `cur` must already be `track()`ed against `prev`.
    """
    p = {o.oid: o for o in prev}
    c = {o.oid: o for o in cur}
    lines = []
    for oid in sorted(set(p) | set(c)):
        a, b = p.get(oid), c.get(oid)
        if a and not b:
            lines.append(f"{oid} gone")
        elif b and (not a or a.colour != b.colour or a.shape != b.shape):
            lines.append(f"{oid} = {b.colour}@({b.x0},{b.y0}) {_mask_text(b)}")
        elif a.cells != b.cells:
            lines.append(f"{oid} ({a.x0},{a.y0})->({b.x0},{b.y0})")
    return " | ".join(lines) if lines else "none"


def apply(text: str, prev: list[Obj]) -> list[Obj]:
    """Inverse of `transactions`. Raises ValueError on anything malformed."""
    objs = {o.oid: o for o in prev}
    text = text.strip()
    if text == "none" or text == "":
        return list(prev)
    for line in text.split(" | "):
        toks = line.strip().split(" ", 1)
        if len(toks) != 2:
            raise ValueError(f"bad transaction {line!r}")
        oid, rest = toks
        if rest == "gone":
            if oid not in objs:
                raise ValueError(f"gone: unknown object {oid}")
            del objs[oid]
        elif rest.startswith("= "):
            head, mask = rest[2:].split(" ", 1)
            colour, pos = head.split("@")
            x0, y0 = (int(v) for v in pos.strip("()").split(","))
            objs[oid] = Obj(oid, int(colour), _mask_parse(mask, int(colour), x0, y0))
        elif "->" in rest:
            src, dst = rest.split("->")
            sx, sy = (int(v) for v in src.strip("()").split(","))
            dx, dy = (int(v) for v in dst.strip("()").split(","))
            if oid not in objs:
                raise ValueError(f"move: unknown object {oid}")
            o = objs[oid]
            if (o.x0, o.y0) != (sx, sy):
                raise ValueError(f"move: {oid} is at ({o.x0},{o.y0}) not ({sx},{sy})")
            objs[oid] = o.moved(dx - sx, dy - sy)
        else:
            raise ValueError(f"bad transaction {line!r}")
    return list(objs.values())


def parse_ok(text: str, prev: list[Obj]) -> bool:
    try:
        apply(text, prev)
        return True
    except (ValueError, IndexError, KeyError):
        return False
