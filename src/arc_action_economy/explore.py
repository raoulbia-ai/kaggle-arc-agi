"""Rule-seeking exploration on the real engine (bounded iteration, change 2 / lock 5).

Random play never covered the games: 26 of 40 cross-playthrough test transitions
on ar25 contained an (object, action, event) triple training had never produced,
and both learned arms failed on exactly those (F25). This recorder chooses
actions to make new triples happen, and is the ONE policy used for every
playthrough, training and test alike (lock 5) -- otherwise "novelty" would
compare a curious recorder against a random one.

Policy (fixed before any recording; seeds only change the random draws):
  * candidate actions = the engine's available direction keys, plus one click per
    visible object (its centre) and one click on empty background;
  * an action's name is the locked triple's action term: the key itself, or
    `click:<object id>` / `click:empty`;
  * with probability PERSIST, repeat the previous action while it changed
    something (rules fire on contact, not on the first press);
  * otherwise pick the candidate whose (action term) has produced the FEWEST
    distinct (object, event) outcomes so far, ties broken at random -- a cheap
    count-based novelty bonus;
  * with probability EPSILON act uniformly at random, so nothing is unreachable.

Output: the probes_*.json format the rest of the code reads, 4,000 consecutive
frames, with `levels_delta` and a `reset` flag on the step after which the engine
was reset (GAME_OVER or WIN), so loaders can cut segments and never learn the
transition into a reset as a game rule.
"""

from __future__ import annotations

import json
import pathlib
import random

import numpy as np

from .actions import SEMANTIC_TO_ACTION, ACTION_TO_SEMANTIC
from .encoding import BORDER, crop
from .objects import background, perceive, track, transactions

PERSIST = 0.5
EPSILON = 0.15
STEPS = 4000


def _candidates(frame, objs, rng):
    names = []
    for a in frame.available_actions:
        try:
            from arcengine.enums import GameAction
            ga = a if isinstance(a, GameAction) else GameAction.from_id(int(a))
        except Exception:                                   # noqa: BLE001
            continue
        if ga == SEMANTIC_TO_ACTION["reset"]:
            continue
        names.append(ACTION_TO_SEMANTIC[ga])
    cands = []
    for n in names:
        if n != "click":
            cands.append({"name": n, "term": n})
    if "click" in names:
        for o in objs:
            xs = [x for x, _ in o.cells]
            ys = [y for _, y in o.cells]
            cx, cy = int(np.median(xs)), int(np.median(ys))
            if (cx, cy) not in o.cells:
                cx, cy = next(iter(o.cells))
            cands.append({"name": "click", "x": cx + BORDER, "y": cy + BORDER, "term": f"click:{o.oid}"})
        cands.append({"name": "click", "x": rng.randrange(BORDER, 64 - BORDER),
                      "y": rng.randrange(BORDER, 64 - BORDER), "term": "click:empty"})
    return cands or [{"name": "up", "term": "up"}]


def explore(arc, game: str, steps: int = STEPS, seed: int = 1) -> dict:
    rng = random.Random(seed)
    env = arc.make(game)
    frame = env.reset()
    points = []
    outcomes: dict[str, set] = {}          # action term -> set of (object id, event) seen
    prev_spec, prev_changed, prev_objs = None, False, None

    for step in range(steps):
        full = np.asarray(frame.frame[-1])
        g = crop(full, BORDER)
        bg = background(g)
        objs = track(prev_objs, perceive(g, bg)) if prev_objs is not None else perceive(g, bg)
        cands = _candidates(frame, objs, rng)

        if prev_spec is not None and prev_changed and rng.random() < PERSIST \
                and any(c["term"] == prev_spec["term"] for c in cands):
            spec = next(c for c in cands if c["term"] == prev_spec["term"])
        elif rng.random() < EPSILON:
            spec = rng.choice(cands)
        else:
            k = min(len(outcomes.get(c["term"], ())) for c in cands)
            spec = rng.choice([c for c in cands if len(outcomes.get(c["term"], ())) == k])

        action = SEMANTIC_TO_ACTION[spec["name"]]
        data = {"x": spec["x"], "y": spec["y"]} if spec["name"] == "click" else None
        prev_levels = frame.levels_completed
        frame = env.step(action, data=data)
        full2 = np.asarray(frame.frame[-1])
        g2 = crop(full2, BORDER)
        changed = bool((full != full2).any())

        # what did this action do, in the locked triple's terms?
        if g2.shape == g.shape:
            cur = track(objs, perceive(g2, bg))
            tx = transactions(objs, cur)
            ev = set()
            if tx == "none":
                ev.add(("-", "none"))
            else:
                pa = {o.oid for o in objs}
                for line in tx.split(" | "):
                    oid = line.split(" ")[0]
                    ev.add((oid, "move" if "->" in line else "gone" if "gone" in line
                            else "appear" if oid not in pa else "shape"))
            outcomes.setdefault(spec["term"], set()).update(ev)
        else:
            cur = None

        state = str(frame.state)
        reset = "NOT_FINISHED" not in state
        points.append({"step": step, "grid": full.tolist(),
                       "executed": {k: v for k, v in spec.items() if k != "term"},
                       "term": spec["term"], "actual_changed": changed,
                       "levels_delta": frame.levels_completed - prev_levels, "reset": reset})
        if reset:
            frame = env.reset()
            prev_objs, prev_spec, prev_changed = None, None, False
            continue
        prev_objs, prev_spec, prev_changed = cur, spec, changed

    return {"type": "probe_record", "game": game, "seed": seed, "policy": "explore-v1",
            "persist": PERSIST, "epsilon": EPSILON, "points": points,
            "terms_seen": {k: len(v) for k, v in outcomes.items()}}


def record(arc, game: str, seed: int, steps: int = STEPS, out_dir="results/screen") -> pathlib.Path:
    rec = explore(arc, game, steps, seed)
    p = pathlib.Path(out_dir) / f"probes_{game}_s{seed}_n{steps}.json"
    p.write_text(json.dumps(rec))
    return p
