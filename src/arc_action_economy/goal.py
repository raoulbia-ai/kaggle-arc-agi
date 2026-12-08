"""Goal guessing (2026-08-30, "how to win" track): ask the LM *what the objective is*.

Everything before this used the LM as a dynamics engine only. Humans finish ARC-AGI-3
levels in tens of actions because they guess the goal from how the board looks (reach the
exit, collect the item, match the pattern) and test the guess. A 3B LM has read enough
game descriptions to make the same kind of guess. This module makes it cheap and testable:

  identify_player(transitions)      -> the object the keys move (most moves under key actions)
  guess_target(base, tok, objs, ...) -> one forward pass: which object is the goal to reach?
                                       forced choice over the object ids by next-token logits,
                                       so it is one call, always parseable, ~0.5 s on any GPU.
The policy that uses it lives in agent_play.PlayAgent (ARC_GOAL=1): greedy descent of the
predicted player-to-target distance under the heuristic dynamics, with a droppable guess
(reached the target, no level-up -> try the next-best object).
"""
from __future__ import annotations

import torch

from .objects import describe

KEYS = ("up", "down", "left", "right")


def sig(o):
    """Appearance signature: what a human tracks -- colour and rough size, not the frame's id
    (a sprite's exact shape changes when holes/decorations inside it change)."""
    n = len(o.cells)
    return (o.colour, 0 if n < 4 else 1 if n < 16 else 2 if n < 64 else 3)


def identify_player(transitions):
    """Appearance (colour, shape) that moved most often under key actions.
    Ids are not stable frame to frame in live play (ar25 re-labels every step), so the
    player is identified by appearance; among appearances that move about as often as the
    top mover, the LARGEST wins (a sprite's holes move with it and count as movers too)."""
    moves: dict = {}
    for pobjs, act, cobjs, *_ in transitions:
        if act not in KEYS:
            continue
        p = {o.oid: o for o in pobjs}
        moved = set()                                          # a signature counts once per transition:
        for c in cobjs:                                        # a sprite's 20 holes must not outvote the sprite
            if c.oid in p and p[c.oid].colour == c.colour and (p[c.oid].x0, p[c.oid].y0) != (c.x0, c.y0) \
                    and abs(len(p[c.oid].cells) - len(c.cells)) <= max(1, len(c.cells) // 4):
                moved.add(sig(c))
        for k in moved:
            moves[k] = moves.get(k, 0) + 1
    if not moves:
        return None
    top = max(moves.values())
    co = [k for k, n in moves.items() if n >= 0.5 * top]
    return max(co, key=lambda k: (k[1], moves[k]))            # largest size bucket among co-movers


def resolve(objs, signature, near=None, max_dist: int = 16):
    """The object in this frame with this appearance, nearest to `near` (x0, y0) if given."""
    if signature is None:
        return None
    cands = [o for o in objs if sig(o) == signature]
    if not cands:
        return None
    if near is None:
        return cands[0]
    best = min(cands, key=lambda o: abs(o.x0 - near[0]) + abs(o.y0 - near[1]))
    return best if abs(best.x0 - near[0]) + abs(best.y0 - near[1]) <= max_dist or len(cands) == 1 else None


def gap(a, b) -> int:
    """Manhattan gap between two objects' bounding boxes (0 = touching/overlapping)."""
    ax0, ay0 = a.x0, a.y0; aw, ah = a.wh
    bx0, by0 = b.x0, b.y0; bw, bh = b.wh
    dx = max(0, bx0 - (ax0 + aw), ax0 - (bx0 + bw))
    dy = max(0, by0 - (ay0 + ah), ay0 - (by0 + bh))
    return dx + dy


def centre(o):
    xs = [x for x, _ in o.cells]; ys = [y for _, y in o.cells]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def goal_prompt(objs, player: str | None, exclude=()) -> tuple[str, list[str]]:
    """`player` is an oid in this frame (or None); `exclude` = appearance signatures already tried."""
    cands = [o.oid for o in sorted(objs, key=lambda o: o.oid) if o.oid != player and sig(o) not in exclude]
    who = (f"The player controls object {player}; the arrow keys move it." if player
           else "The player acts by clicking on objects.")
    p = ("You are playing an unknown puzzle game on a 64x64 grid. Each object is listed as "
         "id colour@(x,y) widthxheight.\n"
         f"Objects: {describe(objs)}\n{who}\n"
         "The level is completed by interacting with one particular object -- an exit, a key, a "
         "target, a switch or an item to collect. Which object is that most likely to be? "
         f"Choose one of: {', '.join(cands)}.\nAnswer: ")
    return p, cands


@torch.no_grad()
def guess_target(base, tok, objs, player: str | None, exclude=(), k: int = 3) -> list[str]:
    """Top-k candidate target oids by next-token log-prob of ' <id>' after the prompt."""
    prompt, cands = goal_prompt(objs, player, exclude)
    if not cands:
        return []
    ids = tok(prompt, return_tensors="pt").input_ids.to(base.device)
    logits = base(ids).logits[0, -1].float()
    scores = {}
    for c in cands:
        t = tok(" " + c, add_special_tokens=False).input_ids
        scores[c] = float(logits[t[0]]) if t else float("-inf")
    return sorted(cands, key=lambda c: -scores[c])[:k]


def plan_first_action(objs, player: str, target: str, moves: dict, shape, max_nodes: int = 20000, mode: str = "touch"):
    """BFS over player positions using the heuristic's step vectors; other objects are
    obstacles, the target is the goal (touching it = done). Returns the first action of a
    shortest path, or None if the target is unreachable under these dynamics."""
    from collections import deque
    by = {o.oid: o for o in objs}
    if player not in by or target not in by:
        return None
    p, t = by[player], by[target]
    h, w = shape
    blocked = set()
    for o in objs:
        if o.oid not in (player, target):
            blocked |= o.cells
    tcells = t.cells
    tx0, ty0 = t.x0, t.y0; tw, th = t.wh
    pcells = [(x - p.x0, y - p.y0) for x, y in p.cells]      # shape relative to origin
    pw, ph = p.wh
    steps = [(a, v) for a, v in moves.items() if a in KEYS and v != (0, 0)]
    if not steps:
        return None

    def touching(x0, y0):
        if mode == "overlap":                                  # sit on it: origins (nearly) coincide
            return abs(x0 - tx0) + abs(y0 - ty0) <= 1
        dx = max(0, tx0 - (x0 + pw), x0 - (tx0 + tw)); dy = max(0, ty0 - (y0 + ph), y0 - (ty0 + th))
        return dx + dy <= 1

    def free(x0, y0):
        for cx, cy in pcells:
            x, y = x0 + cx, y0 + cy
            if x < 0 or y < 0 or x >= w or y >= h or (x, y) in blocked:
                return False
        return True

    start = (p.x0, p.y0)
    if touching(*start):
        return None
    prev = {start: None}; q = deque([start]); n = 0
    while q and n < max_nodes:
        cur = q.popleft(); n += 1
        for a, (dx, dy) in steps:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in prev or not free(*nxt):
                continue
            prev[nxt] = (cur, a)
            if touching(*nxt):
                # walk back to the first action
                node = nxt
                while prev[node][0] != start:
                    node = prev[node][0]
                return prev[node][1]
            q.append(nxt)
    return None
