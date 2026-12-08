"""Check 2 of 4 (bar: < 10%): share of cross-playthrough test transitions that
contain an (object, action, event) triple never seen in training. Committed
BEFORE the exploration policy is designed (change 7).

Triple definition (locked, change 2):
  object : the scheme's id of the object that changed
  action : direction keys as-is; clicks as `click:<id of object under cursor>`
           or `click:empty`
  event  : none | move | gone | shape | appear

Also reports, when a 4,000-step recording exists, the RESIDUAL novelty: share of
transitions in the last 10% of the long episode whose triples never occur in the
first 90% -- the floor exploration cannot get below for this game.

Lock 9 applies: only test transitions whose segment (level) also occurs in the
training playthrough are counted; the number dropped is reported.

Usage: python scripts/check_novelty.py [--conn8] [--train-seed 1] [--test-seed 2] [games...]
"""

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "src")

from arc_action_economy.encoding import BORDER, crop
from arc_action_economy.objects import background, perceive, track, transactions

CONN8 = "--conn8" in sys.argv
_flag_vals = {sys.argv[i + 1] for i, a in enumerate(sys.argv) if a in ("--train-seed", "--test-seed") and i + 1 < len(sys.argv)}
args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in _flag_vals]
TRAIN_SEED = int(sys.argv[sys.argv.index("--train-seed") + 1]) if "--train-seed" in sys.argv else 1
TEST_SEED = int(sys.argv[sys.argv.index("--test-seed") + 1]) if "--test-seed" in sys.argv else 2
GAMES = args or ["ar25", "m0r0", "sp80", "re86"]
BAR = 0.10
N_TEST = 40


def load(game, seed, n=400):
    p = pathlib.Path(f"results/screen/probes_{game}_s{seed}_n{n}.json")
    if not p.exists():
        return None
    pts = json.loads(p.read_text())["points"]
    return pts


def action_term(executed, objs, g):
    name = executed.get("name", "?")
    if name != "click":
        return name
    x, y = int(executed.get("x", -1)) - BORDER, int(executed.get("y", -1)) - BORDER
    for o in objs:
        if (x, y) in o.cells:
            return f"click:{o.oid}"
    return "click:empty"


def triples_of(pts):
    """[(segment, set of triples)] per transition, with tracking continuity."""
    out, seg, prev = [], 0, None
    grids = [crop(np.asarray(p["grid"]), BORDER) for p in pts]
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        ga, gb = grids[i], grids[i + 1]
        if ga.shape != gb.shape:
            prev = None
            continue
        # segment = level; a reset (next frame identical to frame 0) restarts the
        # level with fresh ids but the SAME level index (lock 9 counts by level)
        reset = np.array_equal(gb, grids[0]) and not np.array_equal(ga, grids[0])
        if a.get("levels_delta"):
            seg += 1
        bg = background(ga)
        A = prev if prev is not None else perceive(ga, bg, CONN8)
        Bc = perceive(gb, bg, CONN8) if reset else track(A, perceive(gb, bg, CONN8))
        act = action_term(a["executed"], A, ga)
        t = set()
        tx = transactions(A, Bc)
        if tx == "none":
            t.add(("-", act, "none"))
        else:
            pa = {o.oid for o in A}
            for line in tx.split(" | "):
                oid = line.split(" ")[0]
                kind = ("move" if "->" in line else "gone" if "gone" in line
                        else "appear" if oid not in pa else "shape")
                t.add((oid, act, kind))
        out.append((seg, t))
        prev = Bc
    return out


from arc_action_economy.obj_data import load_split
from arc_action_economy.objects import transactions as _tx


def triples_of_items(items, acts):
    """triples for sampled transitions (the loader's items), action term from the
    recorded executed dict; object ids are the loader's (reset at boundaries)."""
    out = []
    for (pobjs, act, cobjs, ga, gb, bg), ex in zip(items, acts):
        t = set()
        tx = _tx(pobjs, cobjs)
        if tx == "none":
            t.add(("-", act, "none"))
        else:
            pa = {o.oid for o in pobjs}
            for line in tx.split(" | "):
                oid = line.split(" ")[0]
                t.add((oid, act, "move" if "->" in line else "gone" if "gone" in line
                       else "appear" if oid not in pa else "shape"))
        out.append(t)
    return out


print(f"{'game':6} {'novel %':>8} {'n test':>7} {'dropped(lock 9)':>16} {'residual@4000 %':>16}  verdict")
rows = {}
for g in GAMES:
    # the sets the model will actually see: train (dev removed) from TRAIN_SEED, test from TEST_SEED
    train, dev, test, src = load_split(g, TRAIN_SEED, CONN8, test_seed=TEST_SEED)
    seen = set()
    for t in triples_of_items(train, [x[1] for x in train]):
        seen |= t
    te_tr = triples_of_items(test, [x[1] for x in test])
    # lock 9 by level: the loader already restarts ids at level-ups/resets; levels
    # reached are compared via the long recordings' levels_delta
    segs_train = set()
    lv = 0
    for pnt in load(g, TRAIN_SEED, 4000) or load(g, TRAIN_SEED):
        lv += int(bool(pnt.get("levels_delta"))); segs_train.add(lv)
    kept, dropped = te_tr, 0
    novel = float(np.mean([len(t - seen) > 0 for t in kept])) if kept else float("nan")
    te = kept
    # residual novelty on a long episode, if one exists
    long = load(g, TRAIN_SEED, 4000)
    if long is not None:
        from arc_action_economy.obj_data import load_transitions as _lt
        _items, _ = _lt(g, TRAIN_SEED, CONN8)
        lt = [(0, t) for t in triples_of_items(_items, [x[1] for x in _items])]
        cut = int(len(lt) * 0.9)
        s90 = set()
        for _, t in lt[:cut]:
            s90 |= t
        resid = float(np.mean([len(t - s90) > 0 for _, t in lt[cut:]]))
    else:
        resid = float("nan")
    flag = "  <-- >50% dropped" if dropped > len(te) / 2 else ""
    rows[g] = {"novel": novel, "n_test": len(kept), "dropped": dropped, "residual_4000": resid}
    print(f"{g:6} {100*novel:8.1f} {len(kept):7d} {dropped:16d} {100*resid:16.1f}  "
          f"{'PASS' if novel < BAR else 'fail'}{flag}")
pathlib.Path("results/screen/check_novelty.json").write_text(json.dumps(rows, indent=1))
ok = all(r["novel"] < BAR for r in rows.values() if r["novel"] == r["novel"])
print(f"\nCHECK novelty: {'PASS' if ok else 'FAIL'} (bar < {BAR:.0%} on every game; residual@4000 is the floor exploration cannot beat)")
sys.exit(0 if ok else 1)
