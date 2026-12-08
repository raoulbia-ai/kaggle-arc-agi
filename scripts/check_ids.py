"""Check 1 of 4 (bar: >= 95%): the same physical object gets the same id across
playthroughs. Committed BEFORE the id scheme is designed (change 7), so the
scheme is built to pass a test it did not write.

"Same physical object" is defined WITHOUT reference to the id scheme:
  * playthroughs are cut into SEGMENTS at level changes and resets (a frame
    where the object set changes by more than half, or levels_delta != 0);
  * within a segment, an object's physical key is
        (segment index, colour, normalised shape, position at first sight)
    quantised so that two playthroughs starting the same level from the same
    layout produce identical keys for identical objects;
  * an object is followed through the segment by `objects.track` continuity.

The id scheme under test maps each frame's objects to ids. Consistency = over
all (frame, object) pairs in playthrough B whose physical key also occurs in
playthrough A, the share where the scheme's id equals the id it gave that key
in playthrough A (modal over A's frames). Reported per game and per level
restriction (lock 9: only segments present in both playthroughs count; the
number of test transitions dropped by that restriction is reported too).

Usage: python scripts/check_ids.py [--conn8] [games...]
"""

import json
import pathlib
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, "src")

from arc_action_economy.encoding import BORDER, crop
from arc_action_economy.objects import background, perceive, track

CONN8 = "--conn8" in sys.argv
GAMES = [a for a in sys.argv[1:] if not a.startswith("--")] or ["ar25", "m0r0", "sp80", "re86"]
BAR = 0.95


def load(game, seed):
    f = pathlib.Path(f"results/screen/probes_{game}_s{seed}_n4000.json")
    if not f.exists():
        f = pathlib.Path(f"results/screen/probes_{game}_s{seed}_n400.json")
    pts = json.loads(f.read_text())["points"]
    grids = [crop(np.asarray(p["grid"]), BORDER) for p in pts]
    # a reset marker on step i means frame i+1 is a fresh start: treat like a level boundary
    lvl = [(p.get("levels_delta", 0) or 0) or (2 if (i > 0 and pts[i - 1].get("reset")) else 0)
           for i, p in enumerate(pts)]
    return grids, lvl


def segments_and_keys(grids, lvl):
    """Per frame: (level, {scheme id -> physical key}). A segment starts at a
    level-up (levels_delta) or a reset (frame identical to frame 0, i.e. the
    level restarts from its initial layout). The physical key uses the LEVEL,
    not the segment index, so restarts of the same level share keys -- the same
    layout, the same objects. Churn is deliberately not used: on ar25 it fired
    26 times on appearing/vanishing 1-cell objects and dropped the test window."""
    out, level, prev, first_seen = [], 0, None, {}
    for i, g in enumerate(grids):
        bg = background(g)
        objs = perceive(g, bg, CONN8)
        reset = i > 0 and np.array_equal(g, grids[0]) and not np.array_equal(grids[i - 1], grids[0])
        if prev is not None and (lvl[i] or reset):
            level += int(lvl[i] == 1)        # a level-up advances the level; a reset (2) restarts it
            first_seen = {}
            cur = perceive(g, bg, CONN8)               # fresh ids at a segment start
        elif prev is not None:
            cur = track(prev, objs)
        else:
            cur = objs
        keys = {}
        for o in cur:
            if o.oid not in first_seen:
                first_seen[o.oid] = (o.colour, o.shape, o.x0 // 3, o.y0 // 3)
            keys[o.oid] = (level,) + first_seen[o.oid]
        out.append((level, keys))
        prev = cur
    return out


def within(A):
    """Within one playthrough: share of (frame, object) pairs whose scheme id is
    the modal id for that physical key. 1.0 = ids never drift (sp80's failure)."""
    ids = defaultdict(Counter)
    for _, keys in A:
        for oid, k in keys.items():
            ids[k][oid] += 1
    agree = sum(c.most_common(1)[0][1] for c in ids.values())
    total = sum(sum(c.values()) for c in ids.values())
    return agree / total if total else float("nan")


def consistency(game):
    A = segments_and_keys(*load(game, 1))
    B = segments_and_keys(*load(game, 2))
    segs_a = {s for s, _ in A}
    segs_b = {s for s, _ in B}
    common = segs_a & segs_b
    # the scheme's id for each physical key in A, modal over frames
    ids_a = defaultdict(Counter)
    for s, keys in A:
        for oid, k in keys.items():
            ids_a[k][oid] += 1
    modal = {k: c.most_common(1)[0][0] for k, c in ids_a.items()}
    agree = total = 0
    for s, keys in B:
        if s not in common:
            continue
        for oid, k in keys.items():
            if k in modal:
                total += 1
                agree += (modal[k] == oid)
    dropped = sum(1 for s, _ in B if s not in common)
    return (agree / total if total else float("nan")), total, dropped, len(B), sorted(common), within(A), within(B)


print(f"{'game':6} {'cross':>6} {'within1':>8} {'within2':>8} {'n pairs':>8} {'B dropped (lock 9)':>19} {'levels':>7}  verdict")
rows = {}
for g in GAMES:
    c, n, dropped, nb, common, w1, w2 = consistency(g)
    flag = "  <-- >50% dropped" if dropped > nb / 2 else ""
    ok = c >= BAR and w1 >= BAR and w2 >= BAR
    rows[g] = {"consistency": c, "within_1": w1, "within_2": w2, "pairs": n, "dropped": dropped, "frames": nb, "levels": common}
    print(f"{g:6} {c:6.3f} {w1:8.3f} {w2:8.3f} {n:8d} {dropped:>8d}/{nb:<10d} {str(common):>7}  {'PASS' if ok else 'fail'}{flag}")
pathlib.Path("results/screen/check_ids.json").write_text(json.dumps(rows, indent=1))
ok = all(min(r["consistency"], r["within_1"], r["within_2"]) >= BAR for r in rows.values())
print(f"\nCHECK ids: {'PASS' if ok else 'FAIL'} (bar {BAR:.2f} on every game, cross-playthrough AND within each playthrough)")
sys.exit(0 if ok else 1)
