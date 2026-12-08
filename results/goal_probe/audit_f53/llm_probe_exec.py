"""F54: execute the frozen LLM's proposed discriminating experiments (P1/P2/P3) as scripted probes.

Observational only: the frozen agent is not modified.  Each probe implements the cheapest
LLM-proposed experiment from llm_prospective_f53.json and records frame-diff evidence.
The A-arm comparison is the frozen agent's own behaviour on the same games (F53/F54 runs):
did the explicit policy generate this evidence itself within its budget?

Run:  OPERATION_MODE=OFFLINE python results/goal_probe/audit_f53/llm_probe_exec.py
"""
import collections
import json
import sys

sys.path.insert(0, "src")
import numpy as np
from arc_agi import Arcade, OperationMode
from arcengine import GameAction

arc = Arcade(operation_mode=OperationMode.OFFLINE)
OUT = {}


def mk(g):
    card = arc.open_scorecard(tags=["llm-probe-f54"])
    env = arc.make(g, scorecard_id=card)
    return env, env.reset()


def grid(fr):
    return np.asarray(fr.frame[-1])


def step(env, aid, data=None):
    return env.step(GameAction.ACTION6 if aid == 6 else GameAction.from_id(aid), data=data)


def moved_pixels(G0, G1):
    d = np.argwhere(G0 != G1)
    return d


# ---------------------------------------------------------------- P3 sp80: switch-transfer condition
# LLM H1/E1: control transfer may need a positional precondition (e.g. blocks adjacent).
# Probe: reach level 2 with the frozen agent (deterministic, seed 0), then:
#   (a) baseline: press 5, press one arrow, diff -> which block moved;
#   (b) walk the active block along each direction, pressing 5 + test-arrow at each step,
#       and record whether a DIFFERENT block ever starts moving.
def probe_sp80():
    from arc_action_economy.goal_agent import GoalAgent
    env, fr = mk("sp80")
    agent = GoalAgent(seed=0)
    agent.reset("sp80")
    frames = [fr]
    n = 0
    while fr.levels_completed < 1 and n < 700:
        if "GAME_OVER" in str(fr.state):
            fr = env.reset(); frames.append(fr); n += 1; continue
        act, data = agent.choose_action(frames, fr)
        fr = env.step(act, data=data); frames.append(fr); n += 1
    res = {"reached_L2_at": n, "levels": fr.levels_completed}
    if fr.levels_completed < 1:
        res["error"] = "did not reach level 2"
        return res

    def which_block_moves(fr):
        """press an arrow (then undo) and return the bounding box of what moved"""
        G0 = grid(fr)
        fr1 = step(env, 1)
        mv = moved_pixels(G0, grid(fr1))
        fr2 = step(env, 2)      # undo
        bb = None
        if len(mv):
            bb = [int(mv[:, 0].min()), int(mv[:, 1].min()), int(mv[:, 0].max()), int(mv[:, 1].max())]
        return fr2, bb

    fr, bb0 = which_block_moves(fr)
    res["baseline_moving_block_bbox"] = bb0
    transfers = []
    # walk in each direction up to 8 steps; at each step press 5 then identify the moving block
    for walk_key in (1, 2, 3, 4):
        # re-centre: 4 opposite presses after each excursion to limit drift
        for i in range(8):
            fr = step(env, walk_key)
            if "GAME_OVER" in str(fr.state):
                fr = env.reset()
                res.setdefault("deaths", 0)
                res["deaths"] = res.get("deaths", 0) + 1
                break
            fr = step(env, 5)                       # the switch attempt under a new position
            fr, bb = which_block_moves(fr)
            if bb is not None and bb0 is not None and (abs(bb[0] - bb0[0]) > 8 or abs(bb[1] - bb0[1]) > 8):
                transfers.append({"walk_key": walk_key, "step": i, "bbox": bb})
                break
        else:
            opp = {1: 2, 2: 1, 3: 4, 4: 3}[walk_key]
            for _ in range(8):
                fr = step(env, opp)
            continue
        break
    res["transfer_events"] = transfers
    res["final_levels"] = fr.levels_completed
    return res


# ---------------------------------------------------------------- P2 dc22: interaction changes passability
# LLM H1/E1: door/lever-like objects -- interacting may open routes.  The frozen agent NEVER
# clicked on dc22 (keys present -> nav path only).  Probe: click one cell of each distinct
# non-background colour; after each click, diff the board BEYOND the click cell and re-test
# a movement key; record any change.
def probe_dc22():
    env, fr = mk("dc22")
    G = grid(fr)
    vals, counts = np.unique(G, return_counts=True)
    bg = int(vals[np.argmax(counts)])
    res = {"bg": bg, "clicks": []}
    for c in vals:
        if int(c) == bg:
            continue
        cells = np.argwhere(G == c)
        y, x = cells[len(cells) // 2]
        G0 = grid(fr)
        fr = step(env, 6, {"x": int(x), "y": int(y)})
        if "GAME_OVER" in str(fr.state):
            fr = env.reset()
            res["clicks"].append({"colour": int(c), "result": "GAME_OVER"})
            continue
        d = moved_pixels(G0, grid(fr))
        far = [p for p in d.tolist() if abs(p[0] - int(y)) + abs(p[1] - int(x)) > 3]
        res["clicks"].append({"colour": int(c), "changed_px": len(d), "changed_far_px": len(far)})
        G = grid(fr)
    res["levels"] = fr.levels_completed
    return res


# ---------------------------------------------------------------- P1 ft09: click sequences (paths / connections)
# LLM H1/H3: reward may come from click SEQUENCES (lines / connecting like-coloured regions),
# not isolated clicks.  Probe: (a) click along a horizontal and a vertical line; (b) click the
# straight segment between centroids of two same-coloured components.  Compare change rate with
# the frozen agent's spread-click baseline (0.15) and record any level change.
def probe_ft09():
    env, fr = mk("ft09")
    G0 = grid(fr)
    vals, counts = np.unique(G0, return_counts=True)
    bg = int(vals[np.argmax(counts)])
    res = {"bg": bg, "phases": []}

    def click_seq(pts, name):
        nonlocal fr
        ch = 0; n = 0; lv0 = fr.levels_completed
        for (y, x) in pts:
            Gb = grid(fr)
            fr = step(env, 6, {"x": int(x), "y": int(y)})
            n += 1
            if "GAME_OVER" in str(fr.state):
                fr = env.reset()
                continue
            if (Gb != grid(fr)).any():
                ch += 1
        res["phases"].append({"name": name, "clicks": n, "changed": ch,
                              "levels_delta": fr.levels_completed - lv0})

    H, W = G0.shape
    click_seq([(H // 2, x) for x in range(2, W - 2, 2)], "horizontal line")
    click_seq([(y, W // 2) for y in range(2, H - 2, 2)], "vertical line")
    # connect two components of the same (most object-like) colour (4-connected flood fill, no scipy)
    def components(mask):
        seen = np.zeros_like(mask, bool)
        comps = []
        for (y, x) in np.argwhere(mask):
            if seen[y, x]:
                continue
            stack = [(y, x)]; seen[y, x] = True; comp = []
            while stack:
                cy, cx = stack.pop(); comp.append((cy, cx))
                for ny, nx in ((cy+1, cx), (cy-1, cx), (cy, cx+1), (cy, cx-1)):
                    if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; stack.append((ny, nx))
            comps.append(np.array(comp))
        return comps

    best = None
    for c in vals:
        if int(c) == bg:
            continue
        comps = components(G0 == c)
        if len(comps) >= 2:
            comps.sort(key=len)
            c1 = comps[-1].mean(axis=0)
            c2 = comps[-2].mean(axis=0)
            best = (int(c), c1, c2)
            break
    if best:
        c, c1, c2 = best
        pts = [tuple(np.round(c1 + (c2 - c1) * t).astype(int)) for t in np.linspace(0, 1, 12)]
        click_seq(pts, f"connect colour {c} components")
    res["levels"] = fr.levels_completed
    return res


for name, fn in (("sp80", probe_sp80), ("dc22", probe_dc22), ("ft09", probe_ft09)):
    try:
        OUT[name] = fn()
    except Exception as e:                                   # noqa: BLE001
        OUT[name] = {"error": f"{type(e).__name__}: {e}"}
    print(name, json.dumps(OUT[name], default=str)[:600])

json.dump(OUT, open("results/goal_probe/audit_f53/llm_probe_results.json", "w"), indent=1, default=str)
