"""Day-1 measurement (change 0): where do the heuristic's wrong cells come from?

The ten-line heuristic ("move every object that has ever moved by this button's
mean vector") is the bar. Its errors are attributed, cell by cell, to either
  MOVE  -- a proposed object that was blocked, moved by another vector, or a
           move it failed to propose
  SHAPE -- appear / vanish / shape-change events the heuristic cannot express
on the memo's F1 basis (held-out window of playthrough 1, all transitions),
cell-weighted.

Switch rule, locked before the number existed: if on >= 2 of the 4 real games
more than 50% of wrong cells are SHAPE, the residual formulation is A (override
lines) instead of B (per-object verdicts). One formulation for all four games.

Usage: python scripts/error_mix.py [--conn8] [games...]
"""

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "src")

from arc_action_economy.encoding import transition_delta
from arc_action_economy.obj_data import floors, load_transitions, split
from arc_action_economy.objects import apply, render, transactions

CONN8 = "--conn8" in sys.argv
GAMES = [a for a in sys.argv[1:] if not a.startswith("--")] or ["ar25", "m0r0", "sp80", "re86"]


def cells(delta):
    return {(int(x), int(y)) for x, y, _ in (tuple(map(int, c.split(","))) for c in delta.split())} if delta else set()


def mean_move_pred(items, t):
    """Reproduce obj_data.floors' mean-move heuristic for one transition."""
    train, _ = split(items)
    moves, mobile = {}, set()
    for pobjs, act, cobjs, *_ in train:
        p = {o.oid: o for o in pobjs}
        for c in cobjs:
            if c.oid in p and p[c.oid].shape == c.shape and p[c.oid].cells != c.cells:
                moves.setdefault(act, []).append((c.x0 - p[c.oid].x0, c.y0 - p[c.oid].y0))
                mobile.add((c.colour, c.shape))
    mean = {a: tuple(int(round(v)) for v in np.mean(v, axis=0)) for a, v in moves.items()}
    pobjs, act, *_ = t
    dx, dy = mean.get(act, (0, 0))
    movers = [o for o in pobjs if (o.colour, o.shape) in mobile]
    if (dx, dy) == (0, 0) or not movers:
        return "none"
    return " | ".join(f"{o.oid} ({o.x0},{o.y0})->({o.x0+dx},{o.y0+dy})" for o in movers)


print(f"{'game':6} {'wrong cells':>11} {'MOVE %':>7} {'SHAPE %':>8}  {'>50% shape?':>11}")
table = {}
for g in GAMES:
    items, _ = load_transitions(g, 1, CONN8)
    _, test = split(items)
    move_err = shape_err = 0
    for t in test:
        pobjs, act, cobjs, ga, gb, bg = t
        truth = cells(transition_delta(ga, gb))
        try:   # the scorer treats an off-board move as an empty prediction; match it
            pred = cells(transition_delta(ga, render(apply(mean_move_pred(items, t), pobjs), ga.shape, bg)))
        except (ValueError, IndexError, KeyError):
            pred = set()
        # cells of the truth that come from shape/gone/appear lines
        lines = transactions(pobjs, cobjs).split(" | ")
        shape_lines = " | ".join(l for l in lines if "->" not in l and l != "none") or "none"
        shape_cells = cells(transition_delta(ga, render(apply(shape_lines, pobjs), ga.shape, bg)))
        # objects that had a shape-type line (for attributing false positives)
        shape_objs = {l.split(" ")[0] for l in lines if "->" not in l and l != "none"}
        fn = truth - pred
        fp = pred - truth
        shape_err += len(fn & shape_cells)
        move_err += len(fn - shape_cells)
        for c in fp:
            owner = next((o.oid for o in pobjs if (c[0], c[1]) in o.cells), None)
            if owner in shape_objs:
                shape_err += 1
            else:
                move_err += 1
    tot = move_err + shape_err
    sh = shape_err / tot if tot else float("nan")
    table[g] = {"wrong_cells": tot, "move_pct": 100 * (1 - sh), "shape_pct": 100 * sh}
    print(f"{g:6} {tot:11d} {100*(1-sh):7.1f} {100*sh:8.1f}  {'YES' if sh > 0.5 else 'no':>11}")
n_shape = sum(1 for v in table.values() if v["shape_pct"] > 50)
print(f"\ngames with >50% SHAPE errors: {n_shape} of {len(table)}  ->  formulation "
      f"{'A (override lines)' if n_shape >= 2 else 'B (per-object verdict + override hatch)'}")
pathlib.Path("results/screen/error_mix.json").write_text(json.dumps(table, indent=1))
