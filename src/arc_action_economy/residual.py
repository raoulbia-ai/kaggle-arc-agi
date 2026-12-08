"""Residual target, formulation B (locked 2026-08-24): the heuristic proposes,
the model only corrects.

    prompt   O: <objects>            perception, by code
             A: <action>
             H: A (34,21)->(37,21) | C (10,4)->(13,4)     the heuristic's proposal
             R:
    answer    A ok | C stop                               per proposed object:
                                                          ok | stop | ->(x,y)
              ... + J = 9@(26,22) 4x12:...                optional override lines
                                                          for anything the proposal
                                                          does not cover

Why: a ten-line mean-move heuristic already beats both learned arms on every
real game (F25). What it cannot do -- blocked moves, pushes, conditionals -- is
exactly what a 3B model learned into its weights on the toy games. So the model
is asked only for that. The bar is the heuristic itself (lock 3): a model that
always answers "ok" scores exactly the heuristic, and the per-object "ok" rate
is printed so that collapse is visible (blind spot c).

The heuristic is fitted on the TRAINING set only (mobile kinds and mean vectors
per action), then applied identically for all three arms and the floor.
"""

from __future__ import annotations

import re

import numpy as np

from .objects import Obj, describe, transactions

OK, STOP = "ok", "stop"
RESIDUAL_VERSION = "residualB1"


class Heuristic:
    """'Move every object of a kind that has ever moved, by this button's mean vector.'"""

    def __init__(self, train_items):
        moves, mobile = {}, set()
        for pobjs, act, cobjs, *_ in train_items:
            p = {o.oid: o for o in pobjs}
            for c in cobjs:
                if c.oid in p and p[c.oid].shape == c.shape and p[c.oid].cells != c.cells:
                    moves.setdefault(act, []).append((c.x0 - p[c.oid].x0, c.y0 - p[c.oid].y0))
                    mobile.add((c.colour, c.shape))
        self.mean = {a: tuple(int(round(v)) for v in np.mean(v, axis=0)) for a, v in moves.items()}
        self.mobile = mobile

    def propose(self, pobjs, act) -> list[tuple[str, tuple[int, int], tuple[int, int]]]:
        """[(oid, (x0,y0), (x1,y1))] -- the objects it would move and where to."""
        dx, dy = self.mean.get(act, (0, 0))
        if (dx, dy) == (0, 0):
            return []
        return [(o.oid, (o.x0, o.y0), (o.x0 + dx, o.y0 + dy))
                for o in sorted(pobjs, key=lambda o: o.oid) if (o.colour, o.shape) in self.mobile]

    def propose_text(self, pobjs, act) -> str:
        prop = self.propose(pobjs, act)
        return " | ".join(f"{o} ({a[0]},{a[1]})->({b[0]},{b[1]})" for o, a, b in prop) or "none"


def prompt(pobjs, act, heur: Heuristic) -> str:
    return f"O: {describe(pobjs)}\nA: {act}\nH: {heur.propose_text(pobjs, act)}\nR:"


def target(pobjs, cobjs, act, heur: Heuristic) -> str:
    """The correction the model must learn: verdicts on each proposed object,
    then override lines for every true change the proposal did not produce."""
    prop = heur.propose(pobjs, act)
    truth_lines = transactions(pobjs, cobjs)
    truth = {} if truth_lines == "none" else {l.split(" ")[0]: l for l in truth_lines.split(" | ")}
    verdicts, covered = [], set()
    for oid, a, b in prop:
        line = truth.get(oid)
        if line is None:
            verdicts.append(f"{oid} {STOP}")
        elif "->" in line:
            dst = line.split("->")[1].strip("()")
            x1, y1 = (int(v) for v in dst.split(","))
            verdicts.append(f"{oid} {OK}" if (x1, y1) == b else f"{oid} ->({x1},{y1})")
            covered.add(oid)
        else:
            verdicts.append(f"{oid} {STOP}")       # it did something else; the override says what
    extra = [l for oid, l in truth.items() if oid not in covered]
    text = " | ".join(verdicts) if verdicts else "none"
    if extra:
        text += " + " + " | ".join(extra)
    return " " + text


def apply_answer(answer: str, pobjs, act, heur: Heuristic) -> str:
    """Turn the model's correction back into a full transaction line (the v2
    format), so rendering and cell_metrics apply unchanged. Raises ValueError on
    anything malformed -- scored as a parse failure, never as 'ok'."""
    prop = heur.propose(pobjs, act)
    answer = answer.strip()
    verdict_part, _, extra = answer.partition(" + ")
    lines = []
    if verdict_part and verdict_part != "none":
        seen = {}
        for tok in verdict_part.split(" | "):
            parts = tok.strip().split(" ", 1)
            if len(parts) != 2:
                raise ValueError(f"bad verdict {tok!r}")
            seen[parts[0]] = parts[1]
        for oid, a, b in prop:
            v = seen.get(oid)
            if v is None:
                raise ValueError(f"no verdict for proposed {oid}")
            if v == OK:
                lines.append(f"{oid} ({a[0]},{a[1]})->({b[0]},{b[1]})")
            elif v == STOP:
                continue
            elif v.startswith("->("):
                x1, y1 = (int(s) for s in v[3:].rstrip(")").split(","))
                lines.append(f"{oid} ({a[0]},{a[1]})->({x1},{y1})")
            else:
                raise ValueError(f"bad verdict {v!r}")
    elif prop and answer != "none":
        raise ValueError("proposal present but no verdicts")
    if extra:
        lines.extend(l.strip() for l in extra.split(" | "))
    return " | ".join(lines) if lines else "none"


_HEADER_ONLY = re.compile(r"^(\w+) = (\d+)@\((-?\d+),(-?\d+)\) (\d+)x(\d+)\s*:?\s*$")


def complete_headers(answer: str) -> str:
    """Play-time decoding stops at the first ':' (before a run-length mask). A new-object line
    left as a bare header `A = 1@(7,19) 21x24` becomes a filled box: the policy needs where and
    how big, not the pixels."""
    if " + " not in answer:
        return answer
    head, _, extra = answer.partition(" + ")
    lines = []
    for l in extra.split(" | "):
        m = _HEADER_ONLY.match(l.strip())
        if m:
            w, h = int(m.group(5)), int(m.group(6))
            l = f"{m.group(1)} = {m.group(2)}@({m.group(3)},{m.group(4)}) {w}x{h}:1*{w * h}"
        lines.append(l.strip())
    return head + " + " + " | ".join(lines)


def all_ok_answer(pobjs, act, heur: Heuristic) -> str:
    """The floor: agree with every proposal. Scores exactly the heuristic."""
    prop = heur.propose(pobjs, act)
    return " " + (" | ".join(f"{o} {OK}" for o, _, _ in prop) if prop else "none")
