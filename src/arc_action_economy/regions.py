"""Regions: hollow targets a piece can fit INTO (2026-08-30, fit-the-piece build).

Perception splits a dotted outline into 1-px objects and sees a cup as one concave object;
neither is a "target" to the goal machinery. This module finds them:
  * outline regions: >= 6 small same-colour objects within reach of each other whose bounding
    box is at least 5x5 -- the interior is the bbox minus the members;
  * hollow regions: one concave object (cells < 60% of its bbox, bbox >= 4x4) -- the interior is
    the bbox minus the object.
A piece FITS a region when all its cells lie in the interior.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Region:
    rid: str
    colour: int
    x0: int
    y0: int
    w: int
    h: int
    interior: frozenset
    kind: str                 # "outline" | "hollow"
    members: tuple = ()       # oids of the objects forming it

    @property
    def centre(self):
        return (self.x0 + self.w / 2.0, self.y0 + self.h / 2.0)

    def describe(self):
        return f"{self.rid} {self.kind}-{self.colour}@({self.x0},{self.y0}) {self.w}x{self.h}"


def _near(a, b, d=3):
    return (max(0, b.x0 - (a.x0 + a.wh[0]), a.x0 - (b.x0 + b.wh[0])) <= d and
            max(0, b.y0 - (a.y0 + a.wh[1]), a.y0 - (b.y0 + b.wh[1])) <= d)


def find_regions(objs, min_members: int = 6, small: int = 3) -> list[Region]:
    regions = []
    # 1. outlines from clusters of small same-colour objects
    smalls = [o for o in objs if len(o.cells) <= small]
    seen = set()
    for o in smalls:
        if o.oid in seen:
            continue
        grp, stack = [], [o]; seen.add(o.oid)
        while stack:
            cur = stack.pop(); grp.append(cur)
            for p in smalls:
                if p.oid not in seen and p.colour == cur.colour and _near(cur, p):
                    seen.add(p.oid); stack.append(p)
        if len(grp) >= min_members:
            cells = set().union(*(g.cells for g in grp))
            xs = [x for x, _ in cells]; ys = [y for _, y in cells]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            w, h = x1 - x0 + 1, y1 - y0 + 1
            on_rim = sum(1 for x, y in cells if x in (x0, x1) or y in (y0, y1))
            # a ring: most members on the bbox rim OR a small diamond-ish bbox; not a jagged edge
            ringish = on_rim >= 0.6 * len(cells) or (w <= 12 and h <= 12)
            if w >= 5 and h >= 5 and w <= 24 and h <= 24 and ringish:
                interior = frozenset((x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)) - cells
                regions.append(Region(f"R{len(regions)}", grp[0].colour, x0, y0, w, h, interior, "outline",
                                      tuple(g.oid for g in grp)))
    # 2. hollow objects (cups, frames)
    for o in objs:
        w, h = o.wh
        # piece-sized cups/frames only: big concave blobs (walls, obstacles) are not targets
        if 4 <= w <= 12 and 4 <= h <= 12 and len(o.cells) < 0.6 * w * h and len(o.cells) >= 6:
            interior = frozenset((x, y) for x in range(o.x0, o.x0 + w) for y in range(o.y0, o.y0 + h)) - o.cells
            regions.append(Region(f"R{len(regions)}", o.colour, o.x0, o.y0, w, h, interior, "hollow", (o.oid,)))
    return regions


def fits(piece, region: Region, frac: float = 0.8) -> bool:
    inside = sum(1 for c in piece.cells if c in region.interior)
    return inside >= frac * len(piece.cells)


def fit_distance(piece, region: Region) -> float:
    xs = [x for x, _ in piece.cells]; ys = [y for _, y in piece.cells]
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    rx, ry = region.centre
    return abs(cx - rx) + abs(cy - ry)
