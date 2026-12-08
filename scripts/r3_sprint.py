"""r11l L3 breakthrough sprint (2026-09-07): clone -> branch -> dissect.

Phase A: drive the frozen agent to L2 completion (fast on r11l); snapshot at L3 entry.
Phase C0: policy-continuation branches (reseeded rng).
Phase C2: dissect a winning branch (actions + level-up window).
Usage: python scripts/r3_sprint.py [seed] [phases...] (env ARC_R3_WINSEED for C2)
"""
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, "src"); sys.path.insert(0, "submission")
os.environ.setdefault("ARC_LNX_MODE", "off")
os.environ["OPERATION_MODE"] = "OFFLINE"

from arc_agi import Arcade, OperationMode          # noqa: E402
from arcengine import GameAction                   # noqa: E402
from arc_action_economy.lnx5_agent import LNX5Agent  # noqa: E402

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
PHASES = sys.argv[2:] or ["A", "C0"]
STOP = int(os.getenv("ARC_R3_STOP", "2"))


def census(G):
    c, n = np.unique(G, return_counts=True)
    return {int(a): int(b) for a, b in zip(c, n)}


_PKL = os.environ.get("ARC_R3_PKL")
if _PKL and os.path.exists(_PKL) and "A" in PHASES:
    import pickle as _pkl
    with open(_PKL, "rb") as _fh:
        BASE_ENV, BASE_FR = _pkl.load(_fh)
    env, fr = BASE_ENV, BASE_FR
    BASE_AGENT, BASE_FRAMES = None, [BASE_FR]
    agent, frames = None, [BASE_FR]
    G3 = np.asarray(fr.frame[-1])
    print(f"[A] BASE loaded from pickle {_PKL}; census {census(G3)}")
    PHASES = [p for p in PHASES if p != "A"]

arc = None
if "A" in PHASES or not (_PKL and os.path.exists(_PKL)):
    arc = Arcade(operation_mode=OperationMode.OFFLINE)
    env = arc.make("r11l", scorecard_id=arc.open_scorecard(tags=["r3sprint"]))
    agent = LNX5Agent(seed=SEED)
if arc is not None:
    agent.log = lambda *a: None
    fr = env.reset(); frames = [fr]
    agent.reset("r11l")
    for i in range(9000):
        st = str(fr.state)
        if "WIN" in st or fr.levels_completed >= STOP:
            break
        if "GAME_OVER" in st:
            fr = env.reset(); frames.append(fr); continue
        a, d = agent.choose_action(frames, fr)
        fr = env.step(a, data=d); frames.append(fr)
    assert fr.levels_completed >= STOP, f"seed {SEED}: only {fr.levels_completed} levels in 9000"
    BASE_ENV, BASE_AGENT, BASE_FR, BASE_FRAMES = env, agent, fr, frames
    G3 = np.asarray(fr.frame[-1])
    print(f"[A] L{STOP + 1} entry reached at step {i} (seed {SEED}); census {census(G3)}")
    if _PKL and not os.path.exists(_PKL):
        import pickle as _pkl
        try:
            with open(_PKL, "wb") as _fh:
                _pkl.dump((BASE_ENV, BASE_FR), _fh)
            print(f"[A] BASE pickled to {_PKL}")
        except Exception as _ex:
            print(f"[A] pickle failed: {_ex}")

if "C0" in PHASES:
    import random as _r
    wins = []
    for b in range(int(os.getenv('ARC_R3_BRANCHES', '12'))):
        e = copy.deepcopy(BASE_ENV); ag = copy.deepcopy(BASE_AGENT)
        ag.log = lambda *a: None; ag.rng = _r.Random(200 + b)
        f = BASE_FR; fs = list(BASE_FRAMES); lv0 = f.levels_completed
        for i in range(int(os.getenv('ARC_R3_HORIZON', '1500'))):
            st = str(f.state)
            if "WIN" in st or f.levels_completed > lv0:
                break
            if "GAME_OVER" in st:
                f = e.reset(); fs.append(f); continue
            a, d = ag.choose_action(fs, f)
            f = e.step(a, data=d); fs.append(f)
        g = f.levels_completed - lv0
        wins.append(g)
        print(f"[C0] branch {b} (rng {200 + b}): +{g}")
    print(f"[C0] {sum(1 for g in wins if g > 0)}/{len(wins)} branches advanced past L{STOP}")

if "C2" in PHASES:
    import random as _r
    ws = int(os.getenv("ARC_R3_WINSEED", "200"))
    e = copy.deepcopy(BASE_ENV); ag = copy.deepcopy(BASE_AGENT)
    ag.log = lambda *a: None; ag.rng = _r.Random(ws)
    f = BASE_FR; fs = list(BASE_FRAMES); lv0 = f.levels_completed
    acts = []
    while f.levels_completed <= lv0 and len(acts) < 1500 and "WIN" not in str(f.state):
        st = str(f.state)
        if "GAME_OVER" in st:
            f = e.reset(); fs.append(f); acts.append((0, None)); continue
        a, d = ag.choose_action(fs, f)
        f = e.step(a, data=d); fs.append(f)
        acts.append((int(getattr(a, "value", 0)), d))
    print(f"[C2] branch rng {ws}: +{f.levels_completed - lv0} after {len(acts)} actions")
    print("[C2] last 20 actions:", [(a, (d or {}).get('x'), (d or {}).get('y')) if d else a
                                    for a, d in acts[-20:]])
    if ag.lnx_levelups:
        print("[C2] window:", json.dumps(ag.lnx_levelups[-1])[:500])
    json.dump(acts, open(f"results/goal_probe/r11l_l3_branch_{ws}.json", "w"))

if "R1" in PHASES:
    # progress-signal branch search at L3 entry: rank branches by anomalous state events.
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    def census(G):
        c, n = np.unique(G, return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    c0 = census(G0)
    bg = max(c0, key=c0.get)

    def branch(kind, seed, horizon=1200):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        ag = copy.deepcopy(BASE_AGENT); ag.log = lambda *a: None
        import random as _rr
        ag.rng = _rr.Random(seed)
        f = BASE_FR; fs = list(BASE_FRAMES); lv0 = f.levels_completed
        mins = dict(c0); news = set(); big = 0; deaths = 0
        Gp = G0
        for i in range(horizon):
            st = str(f.state)
            if "WIN" in st or f.levels_completed > lv0:
                break
            if "GAME_OVER" in st:
                deaths += 1; f = e.reset(); fs.append(f); continue
            if kind == "policy":
                a, d = ag.choose_action(fs, f)
            elif kind == "randclick":
                if rng.random() < 0.7:
                    x, y = rng.randrange(64), rng.randrange(64)
                    a = GameAction.from_id(6); a.set_data({"x": x, "y": y}); d = {"x": x, "y": y}
                else:
                    a, d = GameAction.from_id(5 if 5 in [int(getattr(q,'value',q)) for q in (f.available_actions or [])] else 6), None
                    if getattr(a, 'value', 0) == 6:
                        a.set_data({"x": 0, "y": 0}); d = {"x": 0, "y": 0}
            else:  # rare-class clicks + interact
                G = np.asarray(f.frame[-1])
                cc = census(G)
                rares = [c for c, n in sorted(cc.items(), key=lambda t: t[1]) if c != bg][:3]
                if rares and rng.random() < 0.8:
                    m = np.isin(G, rares)
                    ys, xs = np.where(m)
                    j = rng.randrange(len(ys))
                    a = GameAction.from_id(6); a.set_data({"x": int(xs[j]), "y": int(ys[j])})
                    d = {"x": int(xs[j]), "y": int(ys[j])}
                else:
                    a, d = GameAction.from_id(6), {"x": rng.randrange(64), "y": rng.randrange(64)}
                    a.set_data(d)
            f = e.step(a, data=d); fs.append(f)
            if not f.frame:
                continue
            G = np.asarray(f.frame[-1])
            if G.shape == Gp.shape and int((G != Gp).sum()) > 150:
                big += 1
            cc = census(G)
            for c, n in cc.items():
                if c not in c0:
                    news.add(int(c))
                mins[c] = min(mins.get(c, n), n)
            Gp = G
        elim = [c for c, n in mins.items() if n == 0 and c0.get(c, 0) > 0]
        return dict(kind=kind, seed=seed, gained=f.levels_completed - lv0, deaths=deaths,
                    big=big, new=sorted(news), elim=sorted(elim))

    for kind in ("policy", "randclick", "rare"):
        for k in range(8):
            r = branch(kind, 2000 + k)
            flag = " <<<" if (r["gained"] or r["elim"] or r["new"]) else ""
            print(f"[R1] {kind:9} s{2000 + k}: +{r['gained']} deaths={r['deaths']} big={r['big']} "
                  f"new={r['new']} elim={r['elim']}{flag}")

if "R2" in PHASES:
    # one-action intervention grid: click each colour class from clean L3 entry
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    def census(G):
        c, n = np.unique(G, return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    c0 = census(G0)
    for colour in sorted(c0):
        cells = np.argwhere(G0 == colour)
        rng = _r.Random(9)
        picks = [cells[rng.randrange(len(cells))] for _ in range(min(4, len(cells)))]
        outs = []
        for y, x in picks:
            e = copy.deepcopy(BASE_ENV)
            a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
            f = e.step(a, data={"x": int(x), "y": int(y)})
            if "GAME_OVER" in str(f.state):
                outs.append("DEATH")
            elif f.levels_completed > BASE_FR.levels_completed:
                outs.append("LEVEL!")
            elif f.frame:
                G = np.asarray(f.frame[-1])
                dpx = int((G != G0).sum())
                cc = census(G)
                delta = {c: cc.get(c, 0) - c0.get(c, 0) for c in set(cc) | set(c0)
                         if cc.get(c, 0) != c0.get(c, 0)}
                outs.append(f"{dpx}px {delta}" if dpx else "inert")
        print(f"[R2] click colour {colour:2} (n={c0[colour]:4}): {outs}")
    # also each key press once
    for aid in (1, 2, 3, 4, 5):
        e = copy.deepcopy(BASE_ENV)
        f = e.step(GameAction.from_id(aid))
        st = "DEATH" if "GAME_OVER" in str(f.state) else (
            f"{int((np.asarray(f.frame[-1]) != G0).sum())}px" if f.frame else "?")
        print(f"[R2] press {aid}: {st}")

if "R3" in PHASES:
    # class-elimination programs under the colour-0 budget
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    def census(G):
        c, n = np.unique(G, return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}

    def program(target, seed, horizon=140):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        deaths = 0
        for i in range(horizon):
            st = str(f.state)
            if "WIN" in st or f.levels_completed > lv0:
                return f"LEVEL after {i}", deaths
            if "GAME_OVER" in st:
                deaths += 1; f = e.reset(); continue
            G = np.asarray(f.frame[-1])
            cells = np.argwhere(G == target)
            if not len(cells):
                # class empty: report state and wait a few steps for a transition
                for _ in range(5):
                    f = e.step(GameAction.from_id(5))
                    if f.levels_completed > lv0 or "WIN" in str(f.state):
                        return f"LEVEL after empty @{i}", deaths
                return f"class {target} EMPTY @{i}, no level (census {census(np.asarray(f.frame[-1])) if f.frame else '?'})", deaths
            y, x = cells[rng.randrange(len(cells))]
            a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
            f = e.step(a, data={"x": int(x), "y": int(y)})
        G = np.asarray(f.frame[-1]) if f.frame else None
        left = int((G == target).sum()) if G is not None else -1
        return f"budget/horizon out, {left} of class {target} left", deaths

    for target in (1, 14, 15, 3, 10, 6):
        for k in range(2):
            res, deaths = program(target, 3000 + k)
            print(f"[R3] eliminate colour {target:2} run {k}: {res} (deaths {deaths})")

if "R4" in PHASES:
    import random as _r
    def comps_of(G, colour):
        m = (G == colour); seen = np.zeros_like(m); out = []
        ys, xs = np.where(m)
        for x0, y0 in zip(xs.tolist(), ys.tolist()):
            if seen[y0, x0]:
                continue
            stack = [(x0, y0)]; seen[y0, x0] = True; cells = []
            while stack:
                cx, cy = stack.pop(); cells.append((cx, cy))
                for nx in (cx-1, cx, cx+1):
                    for ny in (cy-1, cy, cy+1):
                        if 0 <= nx < 64 and 0 <= ny < 64 and m[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; stack.append((nx, ny))
            out.append(cells)
        return out

    def program4(seed, horizon=200):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        deaths = 0; best_left = 99
        for i in range(horizon):
            st = str(f.state)
            if "WIN" in st or f.levels_completed > lv0:
                return f"LEVEL @{i}", deaths, best_left
            if "GAME_OVER" in st:
                deaths += 1; f = e.reset(); continue
            G = np.asarray(f.frame[-1])
            comps = comps_of(G, 1)
            left = sum(len(c) for c in comps)
            best_left = min(best_left, left)
            if not comps:
                for _ in range(6):
                    f = e.step(GameAction.from_id(5))
                    if f.levels_completed > lv0 or "WIN" in str(f.state):
                        return f"LEVEL after empty @{i}", deaths, 0
                from collections import Counter
                G2 = np.asarray(f.frame[-1])
                cs = dict(zip(*[list(map(int, u)) for u in np.unique(G2, return_counts=True)]))
                return f"EMPTY @{i} no level; census {cs}", deaths, 0
            comp = max(comps, key=len)
            x, y = comp[rng.randrange(len(comp))]
            a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
            f = e.step(a, data={"x": int(x), "y": int(y)})
        return "horizon out", deaths, best_left

    for k in range(4):
        res, deaths, best = program4(4000 + k)
        print(f"[R4] run {k}: {res} (deaths {deaths}, best_left {best})")

if "R5" in PHASES:
    import random as _r
    def cen(G):
        c, n = np.unique(G, return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    # (a) death persistence: remove some 1s, die deliberately (spend budget), recount
    e = copy.deepcopy(BASE_ENV); rng = _r.Random(5)
    f = BASE_FR
    G = np.asarray(f.frame[-1]); n1_before = int((G == 1).sum())
    for _ in range(3):
        G = np.asarray(f.frame[-1]); cells = np.argwhere(G == 1)
        if not len(cells): break
        y, x = cells[rng.randrange(len(cells))]
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        f = e.step(a, data={"x": int(x), "y": int(y)})
    G = np.asarray(f.frame[-1]); n1_mid = int((G == 1).sum())
    d = 0
    while "GAME_OVER" not in str(f.state) and d < 300:
        f = e.step(GameAction.from_id(1)); d += 1
    f = e.reset()
    G = np.asarray(f.frame[-1]); n1_after = int((G == 1).sum())
    print(f"[R5a] colour-1: before {n1_before} -> after clicks {n1_mid} -> after death+reset {n1_after}"
          f" ({'PERSISTS' if n1_after == n1_mid else 'RESETS'})")
    # (b) clear 1s then click colour-6 then 5; watch
    def clear_then_six(seed):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        for i in range(200):
            if "GAME_OVER" in str(f.state):
                f = e.reset(); continue
            if f.levels_completed > lv0:
                return f"LEVEL(clearing) @{i}"
            G = np.asarray(f.frame[-1])
            cells = np.argwhere(G == 1)
            if not len(cells):
                break
            y, x = cells[rng.randrange(len(cells))]
            a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
            f = e.step(a, data={"x": int(x), "y": int(y)})
        G = np.asarray(f.frame[-1])
        for y, x in np.argwhere(G == 6):
            a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
            f = e.step(a, data={"x": int(x), "y": int(y)})
            if f.levels_completed > lv0 or "WIN" in str(f.state):
                return "LEVEL(six-click)"
            if "GAME_OVER" in str(f.state):
                f = e.reset()
            f = e.step(GameAction.from_id(5))
            if f.levels_completed > lv0 or "WIN" in str(f.state):
                return "LEVEL(six+5)"
        G2 = np.asarray(f.frame[-1]) if f.frame else None
        return f"no level; census {cen(G2) if G2 is not None else '?'}"
    for k in range(3):
        print(f"[R5b] run {k}: {clear_then_six(5000 + k)}")

if "R6" in PHASES:
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    def cen(G):
        c, n = np.unique(G, return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    c0 = cen(G0)
    # (a) null program: does colour-3 (or others) move with actions alone?
    for prog, name in (([1] * 40, "press1 x40"), ([5] * 40, "press5 x40")):
        e = copy.deepcopy(BASE_ENV); f = BASE_FR
        for aid in prog:
            f = e.step(GameAction.from_id(aid))
            if "GAME_OVER" in str(f.state):
                f = e.reset(); break
        G = np.asarray(f.frame[-1])
        cc = cen(G)
        d = {c: cc.get(c, 0) - c0.get(c, 0) for c in set(cc) | set(c0) if cc.get(c, 0) != c0.get(c, 0)}
        print(f"[R6a] {name}: delta {d}")
    # (b) which click operator moves colour-3?  6 reps each, random cells
    for colour in (1, 10, 14, 15, 5, 2, 0):
        drops3 = []; drops0 = []
        for k in range(6):
            e = copy.deepcopy(BASE_ENV); rng = _r.Random(100 + k)
            f = BASE_FR
            for j in range(8):                       # 8 clicks of this class
                G = np.asarray(f.frame[-1])
                cells = np.argwhere(G == colour)
                if not len(cells):
                    break
                y, x = cells[rng.randrange(len(cells))]
                a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
                f = e.step(a, data={"x": int(x), "y": int(y)})
                if "GAME_OVER" in str(f.state):
                    f = e.reset(); break
            G = np.asarray(f.frame[-1])
            cc = cen(G)
            drops3.append(cc.get(3, 0) - c0.get(3, 0))
            drops0.append(cc.get(0, 0) - c0.get(0, 0))
        print(f"[R6b] 8x click colour {colour:2}: d3 {drops3} d0 {drops0}")

if "R7" in PHASES:
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    def cen(G):
        c, n = np.unique(G, return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    c0 = cen(G0)

    def adj_mask(G, c, d):
        mc = (G == c); md = (G == d)
        grow = np.zeros_like(md)
        grow[:-1] |= md[1:]; grow[1:] |= md[:-1]
        grow[:, :-1] |= md[:, 1:]; grow[:, 1:] |= md[:, :-1]
        grow[:-1, :-1] |= md[1:, 1:]; grow[1:, 1:] |= md[:-1, :-1]
        grow[:-1, 1:] |= md[1:, :-1]; grow[1:, :-1] |= md[:-1, 1:]
        return mc & grow, mc & ~grow

    for src in (1, 0, 10):
        for mode in ("adj3", "nonadj3"):
            reps = []
            for k in range(4):
                e = copy.deepcopy(BASE_ENV); rng = _r.Random(200 + k)
                f = BASE_FR
                for j in range(8):
                    G = np.asarray(f.frame[-1])
                    madj, mnon = adj_mask(G, src, 3)
                    m = madj if mode == "adj3" else mnon
                    cells = np.argwhere(m)
                    if not len(cells):
                        break
                    y, x = cells[rng.randrange(len(cells))]
                    a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
                    f = e.step(a, data={"x": int(x), "y": int(y)})
                    if "GAME_OVER" in str(f.state):
                        f = e.reset(); break
                G = np.asarray(f.frame[-1]); cc = cen(G)
                reps.append((cc.get(3, 0) - c0.get(3, 0), cc.get(0, 0) - c0.get(0, 0)))
            print(f"[R7] 8x click {src}-{mode}: (d3, d0) {reps}")

if "R8" in PHASES:
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    def cen(G):
        c, n = np.unique(G, return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    def adjm(G, c, d):
        mc = (G == c); md = (G == d)
        g = np.zeros_like(md)
        g[:-1] |= md[1:]; g[1:] |= md[:-1]; g[:, :-1] |= md[:, 1:]; g[:, 1:] |= md[:, :-1]
        g[:-1, :-1] |= md[1:, 1:]; g[1:, 1:] |= md[:-1, :-1]
        g[:-1, 1:] |= md[1:, :-1]; g[1:, :-1] |= md[:-1, 1:]
        return mc & g

    def program(seed, horizon=75):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        best3 = 99; trace = []
        for i in range(horizon):
            st = str(f.state)
            if "WIN" in st or f.levels_completed > lv0:
                return f"LEVEL @{i}", best3, trace[-6:]
            if "GAME_OVER" in st:
                return f"death @{i}", best3, trace[-6:]
            G = np.asarray(f.frame[-1])
            n3 = int((G == 3).sum()); best3 = min(best3, n3)
            if n3 == 0:
                for _ in range(6):
                    f = e.step(GameAction.from_id(5))
                    if f.levels_completed > lv0 or "WIN" in str(f.state):
                        return f"LEVEL after 3-clear @{i}", 0, trace[-6:]
                cc = cen(np.asarray(f.frame[-1]))
                return f"3 CLEARED @{i}, no level; census {cc}", 0, trace[-6:]
            t1 = np.argwhere(adjm(G, 1, 3))
            t10 = np.argwhere(adjm(G, 10, 3))
            if len(t1):
                y, x = t1[rng.randrange(len(t1))]; tag = "1adj3"
            elif len(t10):
                y, x = t10[rng.randrange(len(t10))]; tag = "10adj3"
            else:
                cells = np.argwhere(G == 10)
                if not len(cells):
                    return f"stuck @{i}", best3, trace[-6:]
                y, x = cells[rng.randrange(len(cells))]; tag = "10any"
            trace.append(tag)
            a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
            f = e.step(a, data={"x": int(x), "y": int(y)})
        return "horizon", best3, trace[-6:]

    for k in range(4):
        res, best3, tail = program(6000 + k)
        print(f"[R8] run {k}: {res} (best3 {best3}) tail {tail}")

if "R9" in PHASES:
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    def cen(G):
        c, n = np.unique(G, return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    def comps(G, colour):
        m = (G == colour); seen = np.zeros_like(m); out = []
        ys, xs = np.where(m)
        for x0, y0 in zip(xs.tolist(), ys.tolist()):
            if seen[y0, x0]:
                continue
            stack = [(x0, y0)]; seen[y0, x0] = True; cells = []
            while stack:
                cx, cy = stack.pop(); cells.append((cx, cy))
                for nx in (cx-1, cx, cx+1):
                    for ny in (cy-1, cy, cy+1):
                        if 0 <= nx < 64 and 0 <= ny < 64 and m[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; stack.append((nx, ny))
            out.append(cells)
        return out

    def program(seed, horizon=75):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        per_click = []
        for i in range(horizon):
            st = str(f.state)
            if "WIN" in st or f.levels_completed > lv0:
                return f"LEVEL @{i}", per_click
            if "GAME_OVER" in st:
                return f"death @{i}", per_click
            G = np.asarray(f.frame[-1])
            n3 = int((G == 3).sum())
            if n3 == 0:
                for _ in range(6):
                    f = e.step(GameAction.from_id(5))
                    if f.levels_completed > lv0 or "WIN" in str(f.state):
                        return f"LEVEL after clear @{i}", per_click
                return f"3 CLEARED @{i} no level; {cen(np.asarray(f.frame[-1]))}", per_click
            best = None
            for comp in sorted(comps(G, 3), key=len, reverse=True):
                cs = set(comp)
                near1 = [(x, y) for y, x in np.argwhere(G == 1)
                         if any((x+dx, y+dy) in cs for dx in (-1, 0, 1) for dy in (-1, 0, 1))]
                if near1:
                    best = (near1[rng.randrange(len(near1))], len(comp)); break
            if best is None:
                cells = np.argwhere(G == 10)
                if not len(cells):
                    return f"stuck @{i}", per_click
                y, x = cells[rng.randrange(len(cells))]
            else:
                (x, y), _sz = best
            a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
            f = e.step(a, data={"x": int(x), "y": int(y)})
            G2 = np.asarray(f.frame[-1]) if f.frame else G
            per_click.append(int((G == 3).sum()) - int((G2 == 3).sum()))
        return "horizon", per_click

    for k in range(4):
        res, pc = program(7000 + k)
        print(f"[R9] run {k}: {res} | d3-per-click {pc[:20]}")

if "R10" in PHASES:
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])

    def life(kind, seed, horizon=150):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        budgets = []
        for i in range(horizon):
            st = str(f.state)
            if "WIN" in st or f.levels_completed > lv0:
                return f"LEVEL @{i}", budgets
            if "GAME_OVER" in st:
                return f"death @{i}", budgets
            G = np.asarray(f.frame[-1])
            budgets.append(int((G == 0).sum()))
            if kind == "press":
                a, d = GameAction.from_id(1 + i % 4), None
            elif kind == "bgclick":
                cells = np.argwhere(G == 5)
                y, x = cells[rng.randrange(len(cells))]
                a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)}); d = {"x": int(x), "y": int(y)}
            elif kind == "expensive":
                cells = np.argwhere(G == 0)
                if not len(cells):
                    a, d = GameAction.from_id(1), None
                else:
                    y, x = cells[rng.randrange(len(cells))]
                    a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)}); d = {"x": int(x), "y": int(y)}
            else:  # adj-kill mix (the exact R9-style regime that died @60)
                a, d = GameAction.from_id(1), None
                cells = np.argwhere(G == 1)
                if len(cells):
                    y, x = cells[rng.randrange(len(cells))]
                    a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)}); d = {"x": int(x), "y": int(y)}
            f = e.step(a, data=d)
        return "survived-horizon", budgets

    for kind in ("press", "bgclick", "expensive", "oneclick"):
        for k in range(2):
            res, b = life(kind, 8000 + k)
            tail = b[-3:] if b else []
            print(f"[R10] {kind:9} run {k}: {res}; budget start {b[0] if b else '?'} "
                  f"tail {tail}; spent {b[0] - b[-1] if b else '?'} over {len(b)} actions")

if "R11" in PHASES:
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])

    def death_forensics(kind, seed):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        last = None
        for i in range(150):
            st = str(f.state)
            if "GAME_OVER" in st:
                return i, last
            if f.levels_completed > lv0:
                return f"LEVEL@{i}", last
            G = np.asarray(f.frame[-1])
            if kind == "bgclick":
                cells = np.argwhere(G == 5)
            else:
                cells = np.argwhere(G == 1)
            if not len(cells):
                cells = np.argwhere(G == 5)
            y, x = cells[rng.randrange(len(cells))]
            n3 = G[max(0, y-2):y+3, max(0, x-2):x+3]
            last = {"i": i, "cell": (int(x), int(y)), "colour": int(G[y, x]),
                    "win5x5": sorted(int(v) for v in np.unique(n3)),
                    "d_to_3": int(np.abs(np.argwhere(G == 3) - [y, x]).sum(axis=1).min())
                    if (G == 3).any() else None}
            a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
            f = e.step(a, data={"x": int(x), "y": int(y)})
        return "horizon", last

    for kind in ("bgclick", "oneclick"):
        for k in range(5):
            step, last = death_forensics(kind, 8100 + k)
            print(f"[R11] {kind:8} run {k}: death@{step} last-click {last}")

if "R12" in PHASES:
    import random as _r
    # capture the dying bgclick run's exact clicks, then prefix-replay + no-op padding
    def capture(seed):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; clicks = []
        for i in range(150):
            if "GAME_OVER" in str(f.state):
                return clicks
            G = np.asarray(f.frame[-1])
            cells = np.argwhere(G == 5)
            y, x = cells[rng.randrange(len(cells))]
            clicks.append((int(x), int(y)))
            a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
            f = e.step(a, data={"x": int(x), "y": int(y)})
        return clicks

    def replay(clicks, pad=80):
        e = copy.deepcopy(BASE_ENV); f = BASE_FR
        for j, (x, y) in enumerate(clicks):
            a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
            f = e.step(a, data={"x": x, "y": y})
            if "GAME_OVER" in str(f.state):
                return f"death during prefix @{j}"
        for j in range(pad):
            f = e.step(GameAction.from_id(1))
            if "GAME_OVER" in str(f.state):
                return f"death @pad+{j}"
        return "survived pad"

    clicks = capture(8100)
    print(f"[R12] captured dying run: {len(clicks)} clicks (death after last)")
    for n in range(len(clicks), max(-1, len(clicks) - 6), -1):
        print(f"[R12] prefix {n:2} + noop pad: {replay(clicks[:n])}")
    print(f"[R12] prefix  0 + noop pad: {replay([])}")
    for n in (4, 8):
        print(f"[R12] prefix {n:2} + noop pad: {replay(clicks[:n])}")

if "R13" in PHASES:
    # invisible-mine test: are early-death click cells lethal as the FIRST action?
    for cell in ((25, 57), (38, 59), (29, 56), (23, 42), (43, 50)):
        e = copy.deepcopy(BASE_ENV)
        a = GameAction.from_id(6); a.set_data({"x": cell[0], "y": cell[1]})
        f = e.step(a, data={"x": cell[0], "y": cell[1]})
        st = "DEATH" if "GAME_OVER" in str(f.state) else "ok"
        print(f"[R13] first-action click {cell}: {st}")
    # control: 5 random bg cells that never appeared in death forensics
    import random as _r
    rng = _r.Random(3)
    G0 = np.asarray(BASE_FR.frame[-1])
    n = 0
    for _ in range(30):
        x, y = rng.randrange(64), rng.randrange(64)
        if G0[y, x] != 5:
            continue
        e = copy.deepcopy(BASE_ENV)
        a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
        f = e.step(a, data={"x": x, "y": y})
        if "GAME_OVER" in str(f.state):
            print(f"[R13] control bg ({x},{y}): DEATH")
        n += 1
        if n >= 10:
            break
    print(f"[R13] {n} random bg controls tested (deaths printed above if any)")

if "R14" in PHASES:
    # (cell, time) hazard test: kill happened at total-action 13 on cell (25,57) in R12.
    # Arm A: 12 no-ops then click (25,57).  Arm B: 12 no-ops then click a far control cell.
    for name, cell in (("killer(25,57)", (25, 57)), ("control(10,20)", (10, 20)),
                       ("killer@t20", (25, 57))):
        e = copy.deepcopy(BASE_ENV); f = BASE_FR
        pads = 12 if name != "killer@t20" else 19
        for _ in range(pads):
            f = e.step(GameAction.from_id(1))
        a = GameAction.from_id(6); a.set_data({"x": cell[0], "y": cell[1]})
        f = e.step(a, data={"x": cell[0], "y": cell[1]})
        st = "DEATH" if "GAME_OVER" in str(f.state) else "ok"
        print(f"[R14] {pads} noops then click {name}: {st}")

if "R15" in PHASES:
    import random as _r
    def capture(seed):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; clicks = []
        for i in range(150):
            if "GAME_OVER" in str(f.state):
                return clicks
            G = np.asarray(f.frame[-1])
            cells = np.argwhere(G == 5)
            y, x = cells[rng.randrange(len(cells))]
            clicks.append((int(x), int(y)))
            a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
            f = e.step(a, data={"x": int(x), "y": int(y)})
        return clicks

    clicks = capture(8100)
    pre, killer = clicks[:-1], clicks[-1]
    print(f"[R15] prefix {len(pre)} clicks; killer {killer}")

    def run(seq, then=None):
        e = copy.deepcopy(BASE_ENV); f = BASE_FR
        for item in seq:
            if item is None:
                f = e.step(GameAction.from_id(1))
            else:
                a = GameAction.from_id(6); a.set_data({"x": item[0], "y": item[1]})
                f = e.step(a, data={"x": item[0], "y": item[1]})
            if "GAME_OVER" in str(f.state):
                return "death-in-prefix"
        if then is not None:
            a = GameAction.from_id(6); a.set_data({"x": then[0], "y": then[1]})
            f = e.step(a, data={"x": then[0], "y": then[1]})
            if "GAME_OVER" in str(f.state):
                return "DEATH"
        return "safe"

    print(f"[R15] full prefix + killer: {run(pre, killer)}")
    for i in range(len(pre)):
        rem = run(pre[:i] + pre[i+1:], killer)
        sub = run(pre[:i] + [None] + pre[i+1:], killer)
        print(f"[R15] -click{i} {pre[i]}: removed={rem} noop-subst={sub}")

if "R16" in PHASES:
    import random as _r
    N4 = [(29, 50), (47, 62), (56, 52), (43, 54)]
    KILLER = (25, 57)

    def run(seq, then=None):
        e = copy.deepcopy(BASE_ENV); f = BASE_FR
        for item in seq:
            if item is None:
                f = e.step(GameAction.from_id(1))
            else:
                a = GameAction.from_id(6); a.set_data({"x": item[0], "y": item[1]})
                f = e.step(a, data={"x": item[0], "y": item[1]})
            if "GAME_OVER" in str(f.state):
                return "death-in-prefix"
        if then is not None:
            a = GameAction.from_id(6); a.set_data({"x": then[0], "y": then[1]})
            f = e.step(a, data={"x": then[0], "y": then[1]})
            if "GAME_OVER" in str(f.state):
                return "DEATH"
        return "safe"

    print(f"[R16] minimal 4 + killer: {run(N4, KILLER)}")
    import itertools
    perms = list(itertools.permutations(N4))[:6]
    for p in perms:
        print(f"[R16] order {p[:2]}...: {run(list(p), KILLER)}")
    # which 5th clicks kill after the 4?
    for fifth in ((25, 57), (30, 55), (50, 58), (20, 50), (40, 60), (10, 57),
                  (25, 30), (57, 25), (32, 40), (25, 50)):
        print(f"[R16] 4 + fifth {fifth}: {run(N4, fifth)}")
    # do 3 of the 4 + killer ever kill? (already know: no).  Do 4-in-zone OTHER cells arm it?
    ALT4 = [(30, 55), (50, 58), (40, 60), (20, 50)]
    print(f"[R16] ALT4 (other lower-band cells) + killer: {run(ALT4, KILLER)}")

if "R17" in PHASES:
    # F74 validation: can the generic learner recover the zone rule from experience alone?
    import random as _r
    from arc_action_economy.f74_memory import EventMemory
    mem = EventMemory()

    def bg_life(seed, restrict=None):
        """random bg-click life; records into mem; returns died?"""
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR
        for i in range(59):
            if "GAME_OVER" in str(f.state):
                return True
            G = np.asarray(f.frame[-1])
            cells = np.argwhere(G == 5)
            if restrict == "top":
                cells = cells[cells[:, 0] < 40]
            y, x = cells[rng.randrange(len(cells))]
            mem.record_click((int(x), int(y)))
            a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
            f = e.step(a, data={"x": int(x), "y": int(y)})
        return "GAME_OVER" in str(f.state)

    # training: lethal bg lives + safe top-restricted lives + no-op lives
    for k in range(6):
        died = bg_life(8100 + k)
        mem.life_ended(died)
        print(f"[R17] train bg life {k}: {'death' if died else 'safe'}")
    for k in range(4):
        died = bg_life(8200 + k, restrict="top")
        mem.life_ended(died)
        print(f"[R17] train top-only life {k}: {'death' if died else 'safe'}")
    mem.life_ended(False)   # no-op life (0 clicks)
    print(f"[R17] learned rules: {mem.rules}")
    print(f"[R17] sharpest: {mem.sharpest_rule()}")

    # held-out: R16 ground truth (fresh-life replays through the memory)
    N4 = [(29, 50), (47, 62), (56, 52), (43, 54)]
    ALT4 = [(30, 55), (50, 58), (40, 60), (20, 50)]
    tests = []
    for fifth, actual in (((25, 57), True), ((30, 55), True), ((50, 58), True),
                          ((20, 50), True), ((40, 60), True), ((25, 50), True),
                          ((10, 57), False), ((25, 30), False), ((57, 25), False),
                          ((32, 40), False)):
        mem.counts.clear(); mem.history = []
        for c in N4:
            mem.record_click(c)
        tests.append((f"N4+{fifth}", mem.predict_lethal(fifth), actual))
    mem.counts.clear()
    for c in ALT4:
        mem.record_click(c)
    tests.append(("ALT4+killer", mem.predict_lethal((25, 57)), True))
    mem.counts.clear()
    for c in N4[:3]:
        mem.record_click(c)
    tests.append(("only3+killer", mem.predict_lethal((25, 57)), False))
    ok = sum(1 for _n, p, a in tests if p == a)
    for n, p, a in tests:
        print(f"[R17] held-out {n}: predict={'LETHAL' if p else 'safe'} actual={'LETHAL' if a else 'safe'} {'OK' if p == a else 'WRONG'}")
    print(f"[R17] HELD-OUT SCORE: {ok}/{len(tests)}")

if "R18" in PHASES:
    # Phase 3: guarded safe life.  Train from experience (deaths), then live-veto.
    import random as _r
    from arc_action_economy.f74_memory import EventMemory
    mem = EventMemory()

    def bg_life(seed, guard=False, restrict=None):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR
        vetoes = 0
        for i in range(59):
            if "GAME_OVER" in str(f.state):
                return True, i, vetoes
            G = np.asarray(f.frame[-1])
            cells = np.argwhere(G == 5)
            if restrict == "top":
                cells = cells[cells[:, 0] < 40]
            for _try in range(30):
                y, x = cells[rng.randrange(len(cells))]
                if not guard or not mem.predict_lethal_g((int(x), int(y)), G, (1, 3, 6, 14, 15)):
                    break
                vetoes += 1
            mem.record_click((int(x), int(y)), G, (1, 3, 6, 14, 15))
            a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
            f = e.step(a, data={"x": int(x), "y": int(y)})
        return "GAME_OVER" in str(f.state), 59, vetoes

    # experience phase: unguarded lives (the agent learns from its own deaths)
    for k in range(6):
        died, step, _ = bg_life(8100 + k)
        mem.life_ended(died)
    for k in range(4):
        died, step, _ = bg_life(8200 + k, restrict="top")
        mem.life_ended(died)
    print(f"[R18] learned from experience: {mem.rules}")
    # guarded lives on FRESH rng banks
    for k in range(15):
        died, step, vetoes = bg_life(9500 + k, guard=True)
        mem.life_ended(died)
        print(f"[R18] guarded life {k}: {'DEATH @' + str(step) if died else 'SURVIVED to ' + str(step)} (vetoes {vetoes})")
    # unguarded controls on the same banks
    m2 = EventMemory()
    for k in range(5):
        died, step, _ = bg_life(9500 + k)
        print(f"[R18] unguarded control {k}: {'death @' + str(step) if died else 'survived'}")

if "R19" in PHASES:
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    six = [(int(x), int(y)) for y, x in np.argwhere(G0 == 6)]
    print(f"[R19] colour-6 cells: {six}")
    for c in (1, 10):
        cells = np.argwhere(G0 == c)
        if len(cells):
            d = min(max(abs(int(x) - sx), abs(int(y) - sy))
                    for y, x in cells for sx, sy in six)
            print(f"[R19] nearest colour-{c} to a 6: chebyshev {d}")

    def cen(G):
        c, n = np.unique(G, return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}

    def sixdelta(G):
        return [(int(x), int(y)) for y, x in np.argwhere(G == 6)]

    def arm(kind, seed):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        # construct a 1 next to 6 by clicking the nearest 10 to a 6 (creates 1s nearby)
        log = []
        for attempt in range(6):
            G = np.asarray(f.frame[-1])
            ones = np.argwhere(G == 1)
            near1 = [(int(x), int(y)) for y, x in ones
                     if any(max(abs(int(x) - sx), abs(int(y) - sy)) <= 1 for sx, sy in sixdelta(G))]
            if kind == "A" and near1:
                x, y = near1[0]; log.append(f"click 1adj6 ({x},{y})")
            elif kind == "A":
                tens = np.argwhere(G == 10)
                cand = sorted(((max(abs(int(x) - sx), abs(int(y) - sy)), int(x), int(y))
                               for y, x in tens for sx, sy in sixdelta(G)))
                if not cand:
                    return "no-10-near-6", log
                _d, x, y = cand[0]; log.append(f"click 10-near-6 ({x},{y}) d={_d}")
            elif kind == "B":
                ones2 = [(int(x), int(y)) for y, x in ones
                         if all(max(abs(int(x) - sx), abs(int(y) - sy)) > 4 for sx, sy in sixdelta(G))]
                if not ones2:
                    return "no-far-1", log
                x, y = ones2[rng.randrange(len(ones2))]; log.append(f"click 1-far ({x},{y})")
            else:
                x, y = sixdelta(G)[0]; log.append(f"click 6 ({x},{y})")
            pre6 = sixdelta(G); prec = cen(G)
            a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
            f = e.step(a, data={"x": x, "y": y})
            if f.levels_completed > lv0 or "WIN" in str(f.state):
                return "LEVEL!", log
            if "GAME_OVER" in str(f.state):
                return "death", log
            G2 = np.asarray(f.frame[-1])
            post6 = sixdelta(G2); postc = cen(G2)
            if post6 != pre6:
                d = {c: postc.get(c, 0) - prec.get(c, 0) for c in set(postc) | set(prec)
                     if postc.get(c, 0) != prec.get(c, 0)}
                return f"SIX CHANGED {pre6}->{post6}; delta {d}", log
            if kind in ("B", "C"):
                return "done (no six change)", log
        return "six unchanged after constructions", log

    for kind in ("A", "B", "C"):
        for k in range(2):
            res, log = arm(kind, 9900 + k)
            print(f"[R19] arm {kind} run {k}: {res} | {log[:4]}")

if "R20" in PHASES:
    G0 = np.asarray(BASE_FR.frame[-1])
    def sixpos(f):
        G = np.asarray(f.frame[-1])
        return [(int(x), int(y)) for y, x in np.argwhere(G == 6)]
    def cen(G):
        c, n = np.unique(np.asarray(G), return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    def delta(Ga, Gb):
        ca, cb = cen(Ga), cen(Gb)
        return {c: cb.get(c, 0) - ca.get(c, 0) for c in set(ca) | set(cb)
                if cb.get(c, 0) != ca.get(c, 0)}

    # control 1: pure move action (no click)
    e = copy.deepcopy(BASE_ENV)
    f = e.step(GameAction.from_id(1))
    print(f"[R20] ctrl MOVE: six {sixpos(BASE_FR)} -> {sixpos(f)} delta {delta(BASE_FR.frame[-1], f.frame[-1])}")

    # control 2: click empty background far from everything rare
    e = copy.deepcopy(BASE_ENV)
    far = None
    for y, x in np.argwhere(G0 == 0):
        if all(max(abs(int(x) - sx), abs(int(y) - sy)) > 8 for sx, sy in sixpos(BASE_FR)):
            far = (int(x), int(y)); break
    a = GameAction.from_id(6); a.set_data({"x": far[0], "y": far[1]})
    f = e.step(a, data={"x": far[0], "y": far[1]})
    print(f"[R20] ctrl BGCLICK {far}: six {sixpos(BASE_FR)} -> {sixpos(f)} delta {delta(BASE_FR.frame[-1], f.frame[-1])}")

    # chase: repeatedly click the mobile six, trace trajectory
    for tgt in (0, 1):
        e = copy.deepcopy(BASE_ENV); f = BASE_FR
        lv0 = f.levels_completed
        mobile = sixpos(f)[tgt]
        traj = [mobile]; other0 = sixpos(f)[1 - tgt]
        verdict = "cap"
        for step in range(20):
            cur = sixpos(f)
            if len(cur) != 2:
                verdict = f"SIX COUNT {len(cur)} at step {step}"; break
            # mobile = the cell closest to last known mobile position
            mobile = min(cur, key=lambda p: max(abs(p[0]-traj[-1][0]), abs(p[1]-traj[-1][1])))
            a = GameAction.from_id(6); a.set_data({"x": mobile[0], "y": mobile[1]})
            f = e.step(a, data={"x": mobile[0], "y": mobile[1]})
            st = str(f.state)
            if f.levels_completed > lv0:
                verdict = f"LEVEL! at step {step}"; break
            if "GAME_OVER" in st:
                verdict = f"death at step {step}"; break
            new = sixpos(f)
            moved = [p for p in new if p not in cur]
            traj.append(moved[0] if moved else mobile)
            if moved and max(abs(moved[0][0]-other0[0]), abs(moved[0][1]-other0[1])) <= 1:
                verdict = f"CONTACT with other six at step {step}"
                # one more click to see what contact does
                a = GameAction.from_id(6); a.set_data({"x": moved[0][0], "y": moved[0][1]})
                f = e.step(a, data={"x": moved[0][0], "y": moved[0][1]})
                verdict += f" | post-contact: six={sixpos(f)} lv={f.levels_completed} st={f.state}"
                break
        print(f"[R20] chase tgt{tgt} (other at {other0}): {verdict}")
        print(f"[R20]   traj: {traj}")
        print(f"[R20]   final six {sixpos(f)} lv {f.levels_completed} state {f.state}")

if "R21" in PHASES:
    G0 = np.asarray(BASE_FR.frame[-1])
    def nb(G, cx, cy, r=4):
        G = np.asarray(G)
        return "\n".join(" ".join(f"{G[y][x]:2d}" for x in range(max(0,cx-r), min(64,cx+r+1)))
                         for y in range(max(0,cy-r), min(64,cy+r+1)))
    for label, (cx, cy) in [("origin", (27,15)), ("seat", (31,15)), ("static", (44,37))]:
        print(f"[R21] {label} ({cx},{cy}) neighbourhood:\n{nb(G0,cx,cy)}")

    def cen(G):
        c, n = np.unique(np.asarray(G), return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    def delta(Ga, Gb):
        ca, cb = cen(Ga), cen(Gb)
        return {c: cb.get(c, 0) - ca.get(c, 0) for c in set(ca) | set(cb)
                if cb.get(c, 0) != ca.get(c, 0)}
    def sixpos(f):
        G = np.asarray(f.frame[-1])
        return [(int(x), int(y)) for y, x in np.argwhere(G == 6)]

    # seat the six with two clicks, then probe operators from clones of the seated state
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    for _ in range(3):
        m = sixpos(f)[0]
        a = GameAction.from_id(6); a.set_data({"x": m[0], "y": m[1]})
        f = e.step(a, data={"x": m[0], "y": m[1]})
    seat = sixpos(f)[0]
    print(f"[R21] seated at {seat}, lv {f.levels_completed}")
    SEAT_ENV, SEAT_FR = e, f
    probes = [("press5", 5, None)] + \
             [(f"arrow{i}", i, None) for i in (1,2,3,4)] + \
             [("click static6", 6, sixpos(f)[1]),
              ("click seatL", 6, (seat[0]-1, seat[1])),
              ("click seatR", 6, (seat[0]+1, seat[1])),
              ("click seatU", 6, (seat[0], seat[1]-1)),
              ("click seatD", 6, (seat[0], seat[1]+1))]
    for name, aid, xy in probes:
        e2 = copy.deepcopy(SEAT_ENV)
        a = GameAction.from_id(aid)
        if xy is not None:
            a.set_data({"x": xy[0], "y": xy[1]})
            f2 = e2.step(a, data={"x": xy[0], "y": xy[1]})
        else:
            f2 = e2.step(a)
        d = delta(SEAT_FR.frame[-1], f2.frame[-1])
        interesting = {c: v for c, v in d.items() if not (c in (0,5) and abs(v) <= 8)}
        print(f"[R21] probe {name}: lv {f2.levels_completed} st {str(f2.state).split('.')[-1]} six {sixpos(f2)} delta {d}{' <== NOVEL' if interesting or f2.levels_completed>SEAT_FR.levels_completed else ''}")

if "R22" in PHASES:
    def cen(G):
        c, n = np.unique(np.asarray(G), return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    def delta(Ga, Gb):
        ca, cb = cen(Ga), cen(Gb)
        return {c: cb.get(c, 0) - ca.get(c, 0) for c in set(ca) | set(cb)
                if cb.get(c, 0) != ca.get(c, 0)}
    def entities(f):
        G = np.asarray(f.frame[-1])
        sx = [(int(x), int(y)) for y, x in np.argwhere(G == 6)]
        return sx, cen(G)

    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    hist = [cen(np.asarray(f.frame[-1]))]
    log = []
    def click(x, y, tag):
        global f
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        prev = np.asarray(f.frame[-1]).copy()
        f = e.step(a, data={"x": int(x), "y": int(y)})
        d = delta(prev, f.frame[-1])
        hist.append(cen(np.asarray(f.frame[-1])))
        sx, _ = entities(f)
        log.append((tag, d, sx, f.levels_completed, str(f.state).split('.')[-1]))
        return d

    # spawn x5 on the 15-entity core, tracking its position as it may move
    for i in range(5):
        G = np.asarray(f.frame[-1])
        cores = [(int(x), int(y)) for y, x in np.argwhere(G == 6)]
        c15 = max(cores, key=lambda p: p[0] + p[1])   # the 15-entity is lower-right initially
        click(c15[0], c15[1], f"spawn{i}")
    # lure x8: click far in the direction of the densest 1-cluster from the 14-entity
    for i in range(8):
        G = np.asarray(f.frame[-1])
        cores = [(int(x), int(y)) for y, x in np.argwhere(G == 6)]
        if not cores:
            break
        c14 = min(cores, key=lambda p: p[0] + p[1])
        ones = np.argwhere(G == 1)
        if not len(ones):
            log.append((f"lure{i}", "NO ONES LEFT", cores, f.levels_completed, str(f.state))); break
        oy, ox = ones.mean(axis=0)
        tx = int(np.clip(c14[0] + 3*np.sign(ox - c14[0]) + (ox - c14[0]), 0, 63))
        ty = int(np.clip(c14[1] + 3*np.sign(oy - c14[1]) + (oy - c14[1]), 0, 63))
        click(tx, ty, f"lure{i}->({tx},{ty})")

    for tag, d, sx, lv, st in log:
        print(f"[R22] {tag}: delta {d} six {sx} lv {lv} st {st}")
    # monotone counter scan
    allc = set().union(*hist)
    for c in sorted(allc):
        series = [h.get(c, 0) for h in hist]
        inc = all(b >= a for a, b in zip(series, series[1:]))
        dec = all(b <= a for a, b in zip(series, series[1:]))
        if (inc or dec) and series[0] != series[-1]:
            print(f"[R22] MONOTONE colour {c}: {series}")

if "R23" in PHASES:
    def cen(G):
        c, n = np.unique(np.asarray(G), return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    acts = 0; refills = 0
    while acts < 90:
        G = np.asarray(f.frame[-1])
        c0 = cen(G)
        cores = [(int(x), int(y)) for y, x in np.argwhere(G == 6)]
        c14 = min(cores, key=lambda p: p[0] + p[1]) if cores else None
        ones = [(int(x), int(y)) for y, x in np.argwhere(G == 1)]
        tens = [(int(x), int(y)) for y, x in np.argwhere(G == 10)]
        if ones and c14:
            # click the 1 farthest along a dense direction: nearest 1 to entity
            tx, ty = min(ones, key=lambda p: max(abs(p[0]-c14[0]), abs(p[1]-c14[1])))
        elif tens:
            tx, ty = tens[0]
        else:
            c15 = max(cores, key=lambda p: p[0] + p[1]); tx, ty = c15
        a = GameAction.from_id(6); a.set_data({"x": tx, "y": ty})
        f = e.step(a, data={"x": tx, "y": ty}); acts += 1
        st = str(f.state)
        c1 = cen(np.asarray(f.frame[-1]))
        d0 = c1.get(0, 0) - c0.get(0, 0)
        if d0 > 0:
            refills += 1
        if acts % 10 == 0 or "GAME_OVER" in st or f.levels_completed > lv0:
            print(f"[R23] act {acts}: budget0={c1.get(0,0)} ones={c1.get(1,0)} tens={c1.get(10,0)} "
                  f"c14={c1.get(14,0)} refills={refills} lv={f.levels_completed} st={st.split('.')[-1]}")
        if "GAME_OVER" in st:
            print(f"[R23] DEAD at action {acts}"); break
        if f.levels_completed > lv0:
            print(f"[R23] LEVEL UP at action {acts}!"); break
    else:
        print(f"[R23] ALIVE past {acts} actions — horizon model FALSIFIED (starvation clock, eat to refill)")

if "R24" in PHASES:
    G0 = np.asarray(BASE_FR.frame[-1])
    def cen(G):
        c, n = np.unique(np.asarray(G), return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    def one_click(x, y):
        e = copy.deepcopy(BASE_ENV)
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        f = e.step(a, data={"x": int(x), "y": int(y)})
        ca, cb = cen(G0), cen(np.asarray(f.frame[-1]))
        d = {c: cb.get(c, 0) - ca.get(c, 0) for c in set(ca) | set(cb) if cb.get(c, 0) != ca.get(c, 0)}
        moved = d.get(14, 0) != 0 or d.get(1, 0) not in (0,) or d.get(0, 0) != -1
        return d, moved

    ent = (27, 15)
    ones = [(int(x), int(y)) for y, x in np.argwhere(G0 == 1)]
    ones = sorted(ones, key=lambda p: max(abs(p[0]-ent[0]), abs(p[1]-ent[1])))
    print(f"[R24] entity at {ent}; all 16 ones by distance:")
    for x, y in ones:
        d, moved = one_click(x, y)
        dist = max(abs(x-ent[0]), abs(y-ent[1]))
        print(f"[R24] click 1 at ({x},{y}) dist {dist}: {'EFFECT ' + str(d) if moved else 'nothing'}")
    # known-effective references
    for tag, (x, y) in [("core14", (27,15)), ("core15", (44,37)), ("R19B-cell", (34,16)), ("R19A-cell", (40,40))]:
        d, moved = one_click(x, y)
        print(f"[R24] click {tag} ({x},{y}): {'EFFECT ' + str(d) if moved else 'nothing'} | colour at cell = {int(G0[y][x])}")

if "R25" in PHASES:
    import hashlib
    G0 = np.asarray(BASE_FR.frame[-1])
    def cen(G):
        c, n = np.unique(np.asarray(G), return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    print(f"[R25] BASE hash {hashlib.md5(G0.tobytes()).hexdigest()[:10]} census {cen(G0)}")
    print(f"[R25] six {[ (int(x),int(y)) for y,x in np.argwhere(G0==6)]}")
    e = copy.deepcopy(BASE_ENV)
    a = GameAction.from_id(6); a.set_data({"x": 29, "y": 13})
    f = e.step(a, data={"x": 29, "y": 13})
    cb = cen(np.asarray(f.frame[-1])); ca = cen(G0)
    print(f"[R25] click(29,13) delta {{c: cb.get(c,0)-ca.get(c,0) for c in set(ca)|set(cb) if cb.get(c,0)!=ca.get(c,0)}}".replace('{c:','')[:0] or
          f"[R25] click(29,13) delta { {c: cb.get(c,0)-ca.get(c,0) for c in set(ca)|set(cb) if cb.get(c,0)!=ca.get(c,0)} }")

if "R26" in PHASES:
    G0 = np.asarray(BASE_FR.frame[-1])
    def diffcells(Ga, Gb):
        Ga, Gb = np.asarray(Ga), np.asarray(Gb)
        out = collections.defaultdict(list)
        for y, x in np.argwhere(Ga != Gb):
            out[(int(Ga[y][x]), int(Gb[y][x]))].append((int(x), int(y)))
        return dict(out)
    import collections
    print("[R26] BASE region x14..48 y8..42:")
    sym = {0:'#',1:'o',2:'A',3:'3',5:'.',6:'@',10:'t',14:'E',15:'F'}
    for y in range(8, 43):
        print("[R26] " + "".join(sym.get(int(G0[y][x]), '?') for x in range(14, 49)))
    for tag, (x, y) in [("left(24,15)", (24,15)), ("right(33,16)", (33,16)),
                        ("core14(27,15)", (27,15)), ("core15(44,37)", (44,37))]:
        e = copy.deepcopy(BASE_ENV)
        a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
        f = e.step(a, data={"x": x, "y": y})
        d = diffcells(G0, f.frame[-1])
        print(f"[R26] click {tag}:")
        for (ca, cb), cells in sorted(d.items()):
            cells = sorted(cells)
            print(f"[R26]   {ca}->{cb} ({len(cells)}): {cells if len(cells)<=20 else cells[:20]+['...']}")

if "R27" in PHASES:
    def cen(G):
        c, n = np.unique(np.asarray(G), return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    def cores_of(f):
        G = np.asarray(f.frame[-1])
        return [(int(x), int(y)) for y, x in np.argwhere(G == 6)]
    def ent14(f):
        # 14-entity core: the 6 surrounded by 14s
        G = np.asarray(f.frame[-1])
        best = None
        for cx, cy in cores_of(f):
            n14 = sum(1 for dx in (-1,0,1) for dy in (-1,0,1)
                      if 0<=cx+dx<64 and 0<=cy+dy<64 and G[cy+dy][cx+dx]==14)
            n15 = sum(1 for dx in (-1,0,1) for dy in (-1,0,1)
                      if 0<=cx+dx<64 and 0<=cy+dy<64 and G[cy+dy][cx+dx]==15)
            if n14 > n15: best = (cx, cy)
        return best
    def ent15(f):
        G = np.asarray(f.frame[-1])
        for cx, cy in cores_of(f):
            n15 = sum(1 for dx in (-1,0,1) for dy in (-1,0,1)
                      if 0<=cx+dx<64 and 0<=cy+dy<64 and G[cy+dy][cx+dx]==15)
            if n15 >= 4: return (cx, cy)
        return None

    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    for step in range(45):
        G = np.asarray(f.frame[-1])
        p14, p15 = ent14(f), ent15(f)
        if p14 is None or p15 is None:
            print(f"[R27] step {step}: entity vanished p14={p14} p15={p15} lv={f.levels_completed} st={f.state}")
            break
        d0 = max(abs(p14[0]-p15[0]), abs(p14[1]-p15[1]))
        ones = [(int(x), int(y)) for y, x in np.argwhere(G == 1)]
        cands = [("core15", p15), ("core14", p14)]
        for c in sorted(ones, key=lambda p: max(abs(p[0]-p15[0]), abs(p[1]-p15[1])))[:3]:
            cands.append(("crumb-near15", c))
        for c in sorted(ones, key=lambda p: max(abs(p[0]-p14[0]), abs(p[1]-p14[1])))[:3]:
            cands.append(("crumb-near14", c))
        best = None
        for tag, (x, y) in cands:
            e2 = copy.deepcopy(e)
            a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
            f2 = e2.step(a, data={"x": x, "y": y})
            if "GAME_OVER" in str(f2.state):
                continue
            if f2.levels_completed > lv0:
                best = (10**6, tag, (x, y), e2, f2); break
            q14, q15 = ent14(f2), ent15(f2)
            if q14 is None or q15 is None:
                score = 10**5   # entity merged/vanished = interesting
            else:
                d1 = max(abs(q14[0]-q15[0]), abs(q14[1]-q15[1]))
                b1 = cen(np.asarray(f2.frame[-1])).get(0, 0)
                score = (d0 - d1) * 100 + b1
            if best is None or score > best[0]:
                best = (score, tag, (x, y), e2, f2)
        if best is None:
            print(f"[R27] step {step}: ALL candidates lethal, d={d0}"); break
        score, tag, xy, e, f = best
        b = cen(np.asarray(f.frame[-1])).get(0, 0)
        p14n = ent14(f)
        if step % 3 == 0 or score >= 10**5 or f.levels_completed > lv0:
            print(f"[R27] step {step}: {tag}{xy} d {d0}->{max(abs(p14n[0]-ent15(f)[0]),abs(p14n[1]-ent15(f)[1])) if p14n and ent15(f) else '?'} budget {b} lv {f.levels_completed}")
        if f.levels_completed > lv0:
            print(f"[R27] *** LEVEL UP at step {step} via {tag}{xy} ***"); break
    print(f"[R27] final: lv {f.levels_completed} state {f.state} budget {cen(np.asarray(f.frame[-1])).get(0,0)}")

if "R28" in PHASES:
    def cen(G):
        c, n = np.unique(np.asarray(G), return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    def cores_of(f):
        G = np.asarray(f.frame[-1])
        return [(int(x), int(y)) for y, x in np.argwhere(G == 6)]
    def entX(f, body):
        G = np.asarray(f.frame[-1])
        for cx, cy in cores_of(f):
            n = sum(1 for dx in (-1,0,1) for dy in (-1,0,1)
                    if 0<=cx+dx<64 and 0<=cy+dy<64 and G[cy+dy][cx+dx]==body)
            if n >= 4: return (cx, cy)
        return None

    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    for step in range(58):
        G = np.asarray(f.frame[-1])
        p14, p15 = entX(f, 14), entX(f, 15)
        if p14 is None or p15 is None:
            print(f"[R28] step {step}: core config changed p14={p14} p15={p15} lv={f.levels_completed} st={f.state}")
            G2 = np.asarray(f.frame[-1])
            print(f"[R28] sixes now: {[(int(x),int(y)) for y,x in np.argwhere(G2==6)]} census {cen(G2)}")
            break
        d0 = max(abs(p14[0]-p15[0]), abs(p14[1]-p15[1]))
        ones = [(int(x), int(y)) for y, x in np.argwhere(G == 1)]
        tens = [(int(x), int(y)) for y, x in np.argwhere(G == 10)]
        # 10s near the p14->p15 segment
        def seg_d(p):
            t = np.clip(((p[0]-p14[0])*(p15[0]-p14[0]) + (p[1]-p14[1])*(p15[1]-p14[1])) /
                        max(1, (p15[0]-p14[0])**2 + (p15[1]-p14[1])**2), 0, 1)
            return abs(p[0]-(p14[0]+t*(p15[0]-p14[0]))) + abs(p[1]-(p14[1]+t*(p15[1]-p14[1])))
        wall = sorted((p for p in tens if seg_d(p) < 4),
                      key=lambda p: max(abs(p[0]-p14[0]), abs(p[1]-p14[1])))[:4]
        cands = [("core15", p15), ("core14", p14)] + [("wall10", w) for w in wall]
        for c in sorted(ones, key=lambda p: max(abs(p[0]-p15[0]), abs(p[1]-p15[1])))[:2]:
            cands.append(("crumb15", c))
        for c in sorted(ones, key=lambda p: max(abs(p[0]-p14[0]), abs(p[1]-p14[1])))[:2]:
            cands.append(("crumb14", c))
        best = None
        for tag, (x, y) in cands:
            e2 = copy.deepcopy(e)
            a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
            f2 = e2.step(a, data={"x": x, "y": y})
            if "GAME_OVER" in str(f2.state):
                continue
            if f2.levels_completed > lv0:
                best = (10**6, tag, (x, y), e2, f2); break
            q14, q15 = entX(f2, 14), entX(f2, 15)
            if q14 is None or q15 is None:
                score = 10**5
            else:
                d1 = max(abs(q14[0]-q15[0]), abs(q14[1]-q15[1]))
                G2 = np.asarray(f2.frame[-1])
                ones2 = sum(1 for yy, xx in np.argwhere(G2 == 1) if seg_d((int(xx), int(yy))) < 4)
                ones0 = sum(1 for p in ones if seg_d(p) < 4)
                score = (d0 - d1) * 1000 + (ones2 - ones0) * 10 + cen(G2).get(0, 0)
            if best is None or score > best[0]:
                best = (score, tag, (x, y), e2, f2)
        if best is None:
            print(f"[R28] step {step}: all lethal at d={d0}"); break
        score, tag, xy, e, f = best
        b = cen(np.asarray(f.frame[-1])).get(0, 0)
        if step % 3 == 0 or score >= 10**5:
            print(f"[R28] step {step}: {tag}{xy} d={d0} budget={b} lv={f.levels_completed}")
        if f.levels_completed > lv0:
            print(f"[R28] *** LEVEL UP at step {step} via {tag}{xy} ***"); break
    print(f"[R28] final: lv {f.levels_completed} state {f.state} budget {cen(np.asarray(f.frame[-1])).get(0,0)}")

if "R29" in PHASES:
    import collections
    G0 = np.asarray(BASE_FR.frame[-1])
    def diffcells(Ga, Gb):
        Ga, Gb = np.asarray(Ga), np.asarray(Gb)
        out = collections.defaultdict(list)
        for y, x in np.argwhere(Ga != Gb):
            out[(int(Ga[y][x]), int(Gb[y][x]))].append((int(x), int(y)))
        return dict(out)
    # locate stations: cells of colour 14/15 NOT adjacent to a 6-core blob (isolated cores in 3-rings)
    stations = []
    for c in (14, 15):
        for y, x in np.argwhere(G0 == c):
            x, y = int(x), int(y)
            n3 = sum(1 for dx in (-2,-1,0,1,2) for dy in (-2,-1,0,1,2)
                     if 0<=x+dx<64 and 0<=y+dy<64 and G0[y+dy][x+dx]==3)
            if n3 >= 8:
                stations.append((c, x, y))
    print(f"[R29] stations (core colour, x, y): {stations}")
    for c, x, y in stations:
        e = copy.deepcopy(BASE_ENV)
        a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
        f = e.step(a, data={"x": x, "y": y})
        d = diffcells(G0, f.frame[-1])
        keys = {k: len(v) for k, v in d.items()}
        print(f"[R29] click station core {c}@({x},{y}): lv {f.levels_completed} st {str(f.state).split('.')[-1]} diff {keys}")
    # also click one ring-3 of the nearest station
    if stations:
        c, x, y = min(stations, key=lambda s: max(abs(s[1]-27), abs(s[2]-15)))
        e = copy.deepcopy(BASE_ENV)
        a = GameAction.from_id(6); a.set_data({"x": x-1, "y": y-1})
        f = e.step(a, data={"x": x-1, "y": y-1})
        d = diffcells(G0, f.frame[-1])
        print(f"[R29] click ring3 of station @({x-1},{y-1}): diff {{k: len(v) for k,v in d.items()}}".replace("{k:","")[:0] or
              f"[R29] click ring3 @({x-1},{y-1}): diff { {k: len(v) for k, v in d.items()} }")

if "R30" in PHASES:
    import collections
    def diffcells(Ga, Gb):
        Ga, Gb = np.asarray(Ga), np.asarray(Gb)
        out = collections.defaultdict(list)
        for y, x in np.argwhere(Ga != Gb):
            out[(int(Ga[y][x]), int(Gb[y][x]))].append((int(x), int(y)))
        return dict(out)
    sym = {0:'#',1:'o',2:'A',3:'3',5:'.',6:'@',10:'t',14:'E',15:'F'}
    def show(f, x0, x1, y0, y1, tag):
        G = np.asarray(f.frame[-1])
        print(f"[R30] {tag}:")
        for y in range(y0, y1):
            print("[R30] " + "".join(sym.get(int(G[y][x]), '?') for x in range(x0, x1)))
    e = copy.deepcopy(BASE_ENV)
    a = GameAction.from_id(6); a.set_data({"x": 44, "y": 37})
    f = e.step(a, data={"x": 44, "y": 37})
    show(f, 24, 56, 14, 44, "after core15 click (route laid, head jumped)")
    S_ENV, S_FR = e, f
    G1 = np.asarray(f.frame[-1])
    probes = []
    # head pos
    cores = [(int(x), int(y)) for y, x in np.argwhere(G1 == 6)]
    print(f"[R30] cores {cores}")
    head = min(cores, key=lambda p: max(abs(p[0]-35), abs(p[1]-20)))
    ones = sorted(((int(x), int(y)) for y, x in np.argwhere(G1 == 1)),
                  key=lambda p: max(abs(p[0]-44), abs(p[1]-37)))
    probes = [("core15 again", (44, 37)), ("head", head),
              ("crumb nearest 15", ones[0]), ("crumb mid-route", ones[len(ones)//2])]
    for tag, (x, y) in probes:
        e2 = copy.deepcopy(S_ENV)
        a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
        f2 = e2.step(a, data={"x": x, "y": y})
        d = diffcells(G1, f2.frame[-1])
        print(f"[R30] probe {tag} ({x},{y}) cellcolour={int(G1[y][x])}: " +
              "; ".join(f"{k}:{len(v)}" for k, v in sorted(d.items())))
        q = [(int(xx), int(yy)) for yy, xx in np.argwhere(np.asarray(f2.frame[-1]) == 6)]
        print(f"[R30]   cores -> {q} lv {f2.levels_completed}")

RING12 = [(-2,0),(-1,-1),(-1,0),(-1,1),(0,-2),(0,-1),(0,1),(0,2),(1,-1),(1,0),(1,1),(2,0)]

def r31_cursor(G):
    """find diamond-ring-of-0 cursor center(s)"""
    G = np.asarray(G)
    out = []
    for y in range(2, 62):
        for x in range(2, 62):
            if all(G[y+dy][x+dx] == 0 for dx, dy in RING12) and G[y][x] != 0:
                out.append((x, y))
    return out

def r31_snap(f):
    G = np.asarray(f.frame[-1])
    sixes = [(int(x), int(y)) for y, x in np.argwhere(G == 6)]
    def nbcount(c, col):
        return sum(1 for dx in (-2,-1,0,1,2) for dy in (-2,-1,0,1,2)
                   if 0 <= c[0]+dx < 64 and 0 <= c[1]+dy < 64 and G[c[1]+dy][c[0]+dx] == col)
    head14 = max(sixes, key=lambda c: nbcount(c, 14) - nbcount(c, 15), default=None)
    head15 = max(sixes, key=lambda c: nbcount(c, 15) - nbcount(c, 14), default=None)
    cur = r31_cursor(G)
    zeros = {(int(x), int(y)) for y, x in np.argwhere(G == 0)}
    ringcells = set()
    for c in cur:
        ringcells |= {(c[0]+dx, c[1]+dy) for dx, dy in RING12}
    fuel = zeros - ringcells - {(0, 0)}
    return {"G": G, "head14": head14, "head15": head15, "cursor": cur,
            "fuel": len(fuel), "fuelcells": fuel,
            "trail": {(int(x), int(y)) for y, x in np.argwhere(G == 1)},
            "body14": int((G == 14).sum()), "body15": int((G == 15).sum()),
            "n3": int((G == 3).sum()), "n10": int((G == 10).sum()),
            "lv": f.levels_completed, "st": str(f.state).split('.')[-1]}

def r31_report(tag, s0, s1, click=None):
    tr_add = sorted(s1["trail"] - s0["trail"]); tr_rem = sorted(s0["trail"] - s1["trail"])
    print(f"[R31] {tag}: click={click}"
          f" | head14 {s0['head14']}->{s1['head14']}"
          f" | cursor {s0['cursor']}->{s1['cursor']}"
          f" | fuel {s0['fuel']}->{s1['fuel']} (d{s1['fuel']-s0['fuel']})"
          f" | body14 {s0['body14']}->{s1['body14']} | n10 d{s1['n10']-s0['n10']}"
          f" | n3 d{s1['n3']-s0['n3']} | 15head {s0['head15']}->{s1['head15']}"
          f" | lv {s1['lv']} {s1['st']}")
    if tr_add or tr_rem:
        print(f"[R31]    trail +{tr_add[:12]}{'...' if len(tr_add)>12 else ''}"
              f" -{tr_rem[:12]}{'...' if len(tr_rem)>12 else ''}")

if "R31" in PHASES:
    S0 = r31_snap(BASE_FR)
    G0 = S0["G"]
    sym = {0:'#',1:'o',2:'A',3:'3',5:'.',6:'@',10:'t',14:'E',15:'F'}
    print("[R31] FULL BOARD:")
    for y in range(64):
        print("[R31] " + "".join(sym.get(int(G0[y][x]), '?') for x in range(64)))
    print(f"[R31] BASE snap: head14={S0['head14']} head15={S0['head15']} cursor={S0['cursor']} "
          f"fuel={S0['fuel']} body14={S0['body14']} body15={S0['body15']}")
    print(f"[R31] fuel cells sample: {sorted(S0['fuelcells'])[:20]}")

    def probe(tag, aid, xy=None):
        e = copy.deepcopy(BASE_ENV)
        a = GameAction.from_id(aid)
        if xy is not None:
            a.set_data({"x": xy[0], "y": xy[1]})
            f = e.step(a, data={"x": xy[0], "y": xy[1]})
        else:
            f = e.step(a)
        r31_report(tag, S0, r31_snap(f),
                   f"{xy} colour={int(G0[xy[1]][xy[0]])}" if xy else None)
        return e, f

    probe("A  r-arm near (30,15)", 6, (30,15))
    probe("A  r-arm mid (33,16)", 6, (33,16))
    probe("A  r-arm far (36,16)", 6, (36,16))
    probe("B  l-arm near (24,15)", 6, (24,15))
    probe("B  l-arm tip (17,16)", 6, (17,16))
    probe("B  upper near (29,13)", 6, (29,13))
    probe("B  upper mid (31,12)", 6, (31,12))
    probe("B  far SE trail (40,35)", 6, (40,35))
    probe("C  background (8,52)", 6, (8,52))
    probe("C  background (52,8)", 6, (52,8))
    probe("D  move key 1", 1)
    probe("D  move key 3", 3)
    probe("D  interact 5", 5)
    probe("E  station core (23,21)", 6, (23,21))
    probe("E  station core (39,16)", 6, (39,16))
    probe("F  15-core (44,37)", 6, (44,37))
    probe("G  14-core (27,15)", 6, (27,15))

if "R32" in PHASES:
    S0 = r31_snap(BASE_FR)
    def catdiff(Ga, Gb):
        Ga, Gb = np.asarray(Ga), np.asarray(Gb)
        cats = {"fuel(x=0)": [], "hud(y>=48)": [], "main": []}
        for y, x in np.argwhere(Ga != Gb):
            x, y = int(x), int(y)
            k = "fuel(x=0)" if x == 0 else ("hud(y>=48)" if y >= 48 else "main")
            cats[k].append(((x, y), int(Ga[y][x]), int(Gb[y][x])))
        return cats
    def stepc(e, f, x, y):
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        return e.step(a, data={"x": int(x), "y": int(y)})

    # PREDICTION 1: click (34,16) on right ray, dist 7 -> head advances along ray, fuel>=+4
    e = copy.deepcopy(BASE_ENV)
    f = stepc(e, BASE_FR, 34, 16)
    s1 = r31_snap(f)
    cd = catdiff(S0["G"], s1["G"])
    print(f"[R32] P1 click(34,16): head {S0['head14']}->{s1['head14']} fuel d{s1['fuel']-S0['fuel']} "
          f"| fuelcells {cd['fuel(x=0)']} | hud {cd['hud(y>=48)']}")

    # PREDICTION 2 (sequential): click (33,16) then (36,16) -> continues along ray?
    e = copy.deepcopy(BASE_ENV)
    f = stepc(e, BASE_FR, 33, 16); sA = r31_snap(f)
    f = stepc(e, f, 36, 16); sB = r31_snap(f)
    print(f"[R32] P2 seq (33,16)->(36,16): head {S0['head14']}->{sA['head14']}->{sB['head14']} "
          f"fuel {S0['fuel']}->{sA['fuel']}->{sB['fuel']}")

    # PREDICTION 3 (repeat identical): click (36,16) twice
    e = copy.deepcopy(BASE_ENV)
    f = stepc(e, BASE_FR, 36, 16); sA = r31_snap(f)
    f = stepc(e, f, 36, 16); sB = r31_snap(f)
    print(f"[R32] P3 repeat (36,16)x2: head {S0['head14']}->{sA['head14']}->{sB['head14']} "
          f"fuel {S0['fuel']}->{sA['fuel']}->{sB['fuel']}")

    # PREDICTION 4: after one move, click a NEWLY REDRAWN ray cell -> works again
    e = copy.deepcopy(BASE_ENV)
    f = stepc(e, BASE_FR, 33, 16); sA = r31_snap(f)
    newray = sorted(sA["trail"] - S0["trail"])
    tgt = newray[-1] if newray else None
    f = stepc(e, f, *tgt); sB = r31_snap(f)
    print(f"[R32] P4 move then click new ray cell {tgt}: head {sA['head14']}->{sB['head14']} "
          f"fuel {sA['fuel']}->{sB['fuel']}")

    # PREDICTION 5: stall reproduction + station-select rescue
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    for i in range(4):
        h = r31_snap(f)["head14"]
        f = stepc(e, f, *h)
    sS = r31_snap(f)
    print(f"[R32] P5 4x core-click: head {sS['head14']} fuel {sS['fuel']} (stall state)")
    for tag, xy in [("station(23,21)", (23,21)), ("station(39,16)", (39,16)), ("15core", (44,37))]:
        e2 = copy.deepcopy(e)
        f2 = stepc(e2, f, *xy); s2 = r31_snap(f2)
        print(f"[R32] P5 stall + click {tag}: head {sS['head14']}->{s2['head14']} fuel d{s2['fuel']-sS['fuel']} "
              f"cursor {s2['cursor']} n10 d{s2['n10']-sS['n10']}")
    # P6: from stall, click a remaining ray cell (any current 1)
    rays = sorted(sS["trail"])
    e2 = copy.deepcopy(e)
    for tgt in (rays[:3] + rays[-3:]):
        e3 = copy.deepcopy(e)
        f3 = stepc(e3, f, *tgt); s3 = r31_snap(f3)
        moved = s3["head14"] != sS["head14"]
        print(f"[R32] P6 stall + ray {tgt}: {'MOVED to ' + str(s3['head14']) if moved else 'no move'} fuel d{s3['fuel']-sS['fuel']}")

if "R33" in PHASES:
    def stepc(e, f, x, y):
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        return e.step(a, data={"x": int(x), "y": int(y)})
    def headof(G):
        G = np.asarray(G)
        sixes = [(int(x), int(y)) for y, x in np.argwhere(G == 6)]
        def n14(c):
            return sum(1 for dx in (-2,-1,0,1,2) for dy in (-2,-1,0,1,2)
                       if 0<=c[0]+dx<64 and 0<=c[1]+dy<64 and G[c[1]+dy][c[0]+dx]==14)
        def n15(c):
            return sum(1 for dx in (-2,-1,0,1,2) for dy in (-2,-1,0,1,2)
                       if 0<=c[0]+dx<64 and 0<=c[1]+dy<64 and G[c[1]+dy][c[0]+dx]==15)
        return max(sixes, key=lambda c: n14(c)-n15(c), default=None)
    print(f"[R33] BASE len(frame) = {len(BASE_FR.frame)}")
    for tag, xy in [("(36,16) r-ray", (36,16)), ("(24,15) l-ray", (24,15)),
                    ("15core (44,37)", (44,37)), ("bg NE (52,8)", (52,8))]:
        e = copy.deepcopy(BASE_ENV)
        f = stepc(e, BASE_FR, *xy)
        heads = [headof(G) for G in f.frame]
        fuels = [int((np.asarray(G)[:,0] == 0).sum()) for G in f.frame]
        ones  = [int((np.asarray(G) == 1).sum()) for G in f.frame]
        print(f"[R33] click {tag}: {len(f.frame)} frames")
        print(f"[R33]   heads: {heads}")
        print(f"[R33]   fuel col x=0: {fuels}")
        print(f"[R33]   ones: {ones}")

if "R34" in PHASES:
    sym = {0:'#',1:'o',2:'A',3:'3',5:'.',6:'@',10:'t',14:'E',15:'F'}
    def show2(Ga, Gb, x0, x1, y0, y1, tag):
        Ga, Gb = np.asarray(Ga), np.asarray(Gb)
        print(f"[R34] {tag}  (left=before right=after)")
        for y in range(y0, y1):
            l = "".join(sym.get(int(Ga[y][x]), '?') for x in range(x0, x1))
            r = "".join(sym.get(int(Gb[y][x]), '?') for x in range(x0, x1))
            print(f"[R34] {l}   {r}")
    def stepc(e, f, x, y):
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        return e.step(a, data={"x": int(x), "y": int(y)})
    G0 = np.asarray(BASE_FR.frame[-1])

    e = copy.deepcopy(BASE_ENV); f = stepc(e, BASE_FR, 36, 16)
    show2(G0, f.frame[-1], 12, 46, 6, 24, "click (36,16)")
    e = copy.deepcopy(BASE_ENV); f = stepc(e, BASE_FR, 24, 15)
    show2(G0, f.frame[-1], 12, 46, 6, 24, "click (24,15)")
    e = copy.deepcopy(BASE_ENV); f = stepc(e, BASE_FR, 44, 37)
    show2(G0, f.frame[-1], 20, 56, 8, 44, "click 15core (44,37)")

if "R35" in PHASES:
    def stepc(e, f, x, y):
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        return e.step(a, data={"x": int(x), "y": int(y)})
    def headof(G):
        G = np.asarray(G)
        sixes = [(int(x), int(y)) for y, x in np.argwhere(G == 6)]
        def sc(c):
            return sum(1 for dx in (-2,-1,0,1,2) for dy in (-2,-1,0,1,2)
                       if 0<=c[0]+dx<64 and 0<=c[1]+dy<64 and G[c[1]+dy][c[0]+dx]==14) \
                 - sum(1 for dx in (-2,-1,0,1,2) for dy in (-2,-1,0,1,2)
                       if 0<=c[0]+dx<64 and 0<=c[1]+dy<64 and G[c[1]+dy][c[0]+dx]==15)
        return max(sixes, key=sc, default=None)
    H = (27, 15)
    for dist in (3, 7):
        for name, (dx, dy) in [("E",(1,0)),("W",(-1,0)),("S",(0,1)),("N",(0,-1)),
                                ("SE",(1,1)),("SW",(-1,1)),("NE",(1,-1)),("NW",(-1,-1))]:
            x, y = H[0]+dx*dist, H[1]+dy*dist
            if not (0<=x<64 and 0<=y<64):
                continue
            G0 = np.asarray(BASE_FR.frame[-1])
            col = int(G0[y][x])
            e = copy.deepcopy(BASE_ENV)
            f = stepc(e, BASE_FR, x, y)
            h1 = headof(f.frame[-1])
            mv = (h1[0]-H[0], h1[1]-H[1])
            print(f"[R35] order {name} d{dist} at ({x},{y}) col={col}: head {H}->{h1} move={mv}")

if "R36" in PHASES:
    sym = {0:'#',1:'o',2:'A',3:'3',5:'.',6:'@',10:'t',14:'E',15:'F'}
    def stepc(e, f, x, y):
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        return e.step(a, data={"x": int(x), "y": int(y)})
    def show2(Ga, Gb, x0, x1, y0, y1, tag):
        Ga, Gb = np.asarray(Ga), np.asarray(Gb)
        print(f"[R36] {tag} (before | after)")
        for y in range(y0, y1):
            l = "".join(sym.get(int(Ga[y][x]), '?') for x in range(x0, x1))
            r = "".join(sym.get(int(Gb[y][x]), '?') for x in range(x0, x1))
            print(f"[R36] {l} | {r}")
    G0 = np.asarray(BASE_FR.frame[-1])
    for tag, xy in [("W d7 (20,15)", (20,15)), ("S d7 (27,22)", (27,22)),
                    ("W two clicks (20,15)x2", None)]:
        e = copy.deepcopy(BASE_ENV)
        if xy:
            f = stepc(e, BASE_FR, *xy)
        else:
            f = stepc(e, BASE_FR, 20, 15); f = stepc(e, f, 20, 15)
        show2(G0, f.frame[-1], 13, 43, 8, 26, tag)

if "R37" in PHASES:
    def stepc(e, f, x, y):
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        return e.step(a, data={"x": int(x), "y": int(y)})
    def headof(G):
        G = np.asarray(G)
        sixes = [(int(x), int(y)) for y, x in np.argwhere(G == 6)]
        def sc(c):
            t = 0
            for dx in (-2,-1,0,1,2):
                for dy in (-2,-1,0,1,2):
                    if 0<=c[0]+dx<64 and 0<=c[1]+dy<64:
                        v = int(G[c[1]+dy][c[0]+dx])
                        t += (1 if v == 14 else 0) - (1 if v == 15 else 0)
            return t
        return max(sixes, key=sc, default=None)
    # park marker at station S, then issue the SAME order click; compare movement
    for park_tag, park in [("none (base marker (14,16))", None),
                           ("station NE (34,9)", (34,9)),
                           ("station SW (23,21)", (23,21)),
                           ("station E (39,16)", (39,16))]:
        e = copy.deepcopy(BASE_ENV); f = BASE_FR
        if park:
            f = stepc(e, f, *park)
        h0 = headof(f.frame[-1])
        # neutral-ish order: click own head (relocates marker onto head? measure drift alone)
        # instead: order at head+(0,-3) (N d3), fixed relative order across arms
        e2 = copy.deepcopy(e); f2 = stepc(e2, f, h0[0], h0[1]-3)
        h1 = headof(f2.frame[-1])
        print(f"[R37] park {park_tag}: head {h0}, after N-d3 order -> {h1} mv={(h1[0]-h0[0], h1[1]-h0[1])}")
        # and pure drift probe: click own head
        e3 = copy.deepcopy(e); f3 = stepc(e3, f, h0[0], h0[1])
        h2 = headof(f3.frame[-1])
        print(f"[R37]   self-click drift: -> {h2} mv={(h2[0]-h0[0], h2[1]-h0[1])}")

def r38_head(G):
    G = np.asarray(G)
    sixes = [(int(x), int(y)) for y, x in np.argwhere(G == 6)]
    def sc(c):
        t = 0
        for dx in (-2,-1,0,1,2):
            for dy in (-2,-1,0,1,2):
                if 0 <= c[0]+dx < 64 and 0 <= c[1]+dy < 64:
                    v = int(G[c[1]+dy][c[0]+dx])
                    t += (1 if v == 14 else 0) - (1 if v == 15 else 0)
        return t
    return max(sixes, key=sc, default=None)

def r38_drive(env, fr, target, cap, label, stop_at=1):
    """1-step clone-lookahead driver toward target; returns (env, fr, reached)"""
    lv0 = fr.levels_completed
    for step in range(cap):
        G = np.asarray(fr.frame[-1])
        h = r38_head(G)
        if h is None:
            print(f"[{label}] step {step}: head lost; lv {fr.levels_completed} st {fr.state}")
            return env, fr, False
        d0 = max(abs(h[0]-target[0]), abs(h[1]-target[1]))
        if d0 <= stop_at:
            print(f"[{label}] step {step}: ARRIVED head {h} d={d0}")
            return env, fr, True
        cands = [target, h]
        for dd in (3, 5, 7, 9):
            vx = target[0]-h[0]; vy = target[1]-h[1]
            n = max(abs(vx), abs(vy), 1)
            cands.append((h[0]+vx*dd//n, h[1]+vy*dd//n))
        cands += [(h[0]+dx, h[1]+dy) for dx, dy in ((2,2),(-2,-2),(2,-2),(-2,2),(0,3),(3,0),(0,-3),(-3,0))]
        cands += [(34,9), (23,21), (39,16), (14,16)]
        best = None
        for (x, y) in cands:
            if not (0 <= x < 64 and 0 <= y < 64):
                continue
            e2 = copy.deepcopy(env)
            a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
            f2 = e2.step(a, data={"x": int(x), "y": int(y)})
            if "GAME_OVER" in str(f2.state):
                continue
            if f2.levels_completed > lv0:
                best = (10**6, (x, y), e2, f2); break
            h2 = r38_head(np.asarray(f2.frame[-1]))
            if h2 is None:
                sc = 10**5
            else:
                sc = -max(abs(h2[0]-target[0]), abs(h2[1]-target[1]))
            if best is None or sc > best[0]:
                best = (sc, (x, y), e2, f2)
        if best is None:
            print(f"[{label}] step {step}: all lethal"); return env, fr, False
        sc, xy, env, fr = best
        h2 = r38_head(np.asarray(fr.frame[-1]))
        if fr.levels_completed > lv0:
            print(f"[{label}] *** LEVEL UP at step {step} via {xy} ***")
            return env, fr, True
        if step % 4 == 0:
            print(f"[{label}] step {step}: click{xy} head->{h2} d={max(abs(h2[0]-target[0]),abs(h2[1]-target[1])) if h2 else '?'}")
    print(f"[{label}] cap reached; head {r38_head(np.asarray(fr.frame[-1]))}")
    return env, fr, False

if "R38" in PHASES:
    def census(G):
        c, n = np.unique(np.asarray(G), return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    # G2: drive onto nearest 14-station (23,21)
    e = copy.deepcopy(BASE_ENV)
    c0 = census(BASE_FR.frame[-1])
    e, f, ok = r38_drive(e, BASE_FR, (23, 21), 30, "R38-G2")
    c1 = census(f.frame[-1])
    print(f"[R38-G2] reached={ok} lv={f.levels_completed} st={str(f.state).split('.')[-1]} "
          f"censdelta={ {k: c1.get(k,0)-c0.get(k,0) for k in set(c0)|set(c1) if c1.get(k,0)!=c0.get(k,0)} }")
    if ok and f.levels_completed == BASE_FR.levels_completed:
        # sit on it: click own head a few times to settle/observe
        for i in range(3):
            h = r38_head(np.asarray(f.frame[-1]))
            a = GameAction.from_id(6); a.set_data({"x": h[0], "y": h[1]})
            f = e.step(a, data={"x": h[0], "y": h[1]})
        c2 = census(f.frame[-1])
        print(f"[R38-G2] after settle: lv={f.levels_completed} "
              f"delta={ {k: c2.get(k,0)-c1.get(k,0) for k in set(c1)|set(c2) if c2.get(k,0)!=c1.get(k,0)} }")
    # G1: fresh run, drive to 15-entity
    e = copy.deepcopy(BASE_ENV)
    e, f, ok = r38_drive(e, BASE_FR, (44, 37), 45, "R38-G1", stop_at=3)
    c1 = census(f.frame[-1])
    print(f"[R38-G1] reached={ok} lv={f.levels_completed} st={str(f.state).split('.')[-1]} "
          f"censdelta={ {k: c1.get(k,0)-c0.get(k,0) for k in set(c0)|set(c1) if c1.get(k,0)!=c0.get(k,0)} }")

def r39_cands(h, target):
    vx, vy = target[0]-h[0], target[1]-h[1]
    n = max(abs(vx), abs(vy), 1)
    out = [target, h]
    for dd in (3, 6, 9, 14):
        out.append((h[0]+vx*dd//n, h[1]+vy*dd//n))       # toward goal
        out.append((h[0]-vx*dd//n, h[1]-vy*dd//n))       # opposite (park behind)
    out.append((min(63,max(0,target[0]+vx*8//n)), min(63,max(0,target[1]+vy*8//n))))  # beyond goal
    return [(int(min(63,max(0,x))), int(min(63,max(0,y)))) for x, y in out]

def r39_drive(env, fr, target, cap, label, stop_at=1):
    lv0 = fr.levels_completed
    for step in range(cap):
        G = np.asarray(fr.frame[-1]); h = r38_head(G)
        if h is None:
            print(f"[{label}] step {step}: head lost lv={fr.levels_completed} st={fr.state}")
            return env, fr, False
        d0 = max(abs(h[0]-target[0]), abs(h[1]-target[1]))
        if d0 <= stop_at:
            print(f"[{label}] ARRIVED step {step} head {h}")
            return env, fr, True
        best = None
        for xy1 in r39_cands(h, target):
            e1 = copy.deepcopy(env)
            a = GameAction.from_id(6); a.set_data({"x": xy1[0], "y": xy1[1]})
            f1 = e1.step(a, data={"x": xy1[0], "y": xy1[1]})
            if "GAME_OVER" in str(f1.state):
                continue
            if f1.levels_completed > lv0:
                best = (10**6, xy1, e1, f1); break
            h1 = r38_head(np.asarray(f1.frame[-1]))
            if h1 is None:
                continue
            d1 = max(abs(h1[0]-target[0]), abs(h1[1]-target[1]))
            if d1 <= stop_at:
                best = (10**5, xy1, e1, f1); break
            for xy2 in r39_cands(h1, target):
                e2 = copy.deepcopy(e1)
                a = GameAction.from_id(6); a.set_data({"x": xy2[0], "y": xy2[1]})
                f2 = e2.step(a, data={"x": xy2[0], "y": xy2[1]})
                if "GAME_OVER" in str(f2.state):
                    continue
                if f2.levels_completed > lv0:
                    sc = 10**6
                else:
                    h2 = r38_head(np.asarray(f2.frame[-1]))
                    sc = 500 if h2 is None else -2*max(abs(h2[0]-target[0]), abs(h2[1]-target[1])) - d1 * 0.5
                if best is None or sc > best[0]:
                    best = (sc, xy1, e1, f1)
        if best is None:
            print(f"[{label}] step {step}: no viable pair"); return env, fr, False
        sc, xy1, env, fr = best
        if fr.levels_completed > lv0:
            print(f"[{label}] *** LEVEL UP step {step} via {xy1} ***"); return env, fr, True
        h1 = r38_head(np.asarray(fr.frame[-1]))
        print(f"[{label}] step {step}: click{xy1} head->{h1} "
              f"d={max(abs(h1[0]-target[0]),abs(h1[1]-target[1])) if h1 else '?'}")
    return env, fr, False

if "R39" in PHASES:
    def census(G):
        c, n = np.unique(np.asarray(G), return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    c0 = census(BASE_FR.frame[-1])
    e = copy.deepcopy(BASE_ENV)
    e, f, ok = r39_drive(e, BASE_FR, (23, 21), 22, "R39-G2")
    c1 = census(f.frame[-1])
    print(f"[R39-G2] reached={ok} lv={f.levels_completed} st={str(f.state).split('.')[-1]} "
          f"delta={ {k: c1.get(k,0)-c0.get(k,0) for k in set(c0)|set(c1) if c1.get(k,0)!=c0.get(k,0)} }")

if "R40" in PHASES:
    print(f"[R40] FrameData attrs: {[a for a in dir(BASE_FR) if not a.startswith('_')]}")
    print(f"[R40] score={getattr(BASE_FR, 'score', 'N/A')} levels={BASE_FR.levels_completed}")
    # rebuild the d=2 contact state
    e = copy.deepcopy(BASE_ENV)
    e, f, ok = r39_drive(e, BASE_FR, (23, 21), 5, "R40-drive")
    sym = {0:'#',1:'o',2:'A',3:'3',5:'.',6:'@',10:'t',14:'E',15:'F'}
    G = np.asarray(f.frame[-1])
    print("[R40] contact state around station (23,21):")
    for y in range(14, 28):
        print("[R40] " + "".join(sym.get(int(G[y][x]), '?') for x in range(12, 36)))
    def census(Gr):
        c, n = np.unique(np.asarray(Gr), return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    c1 = census(G)
    probes = [("station core", 6, (23,21)), ("ring N", 6, (23,19)), ("ring E", 6, (25,21)),
              ("interact", 5, None), ("key1", 1, None),
              ("far settle then core", None, None)]
    for tag, aid, xy in probes:
        e2 = copy.deepcopy(e); f2 = f
        if tag.startswith("far settle"):
            for pxy in [(30,14), (23,21)]:
                a = GameAction.from_id(6); a.set_data({"x": pxy[0], "y": pxy[1]})
                f2 = e2.step(a, data={"x": pxy[0], "y": pxy[1]})
        else:
            a = GameAction.from_id(aid)
            if xy:
                a.set_data({"x": xy[0], "y": xy[1]})
                f2 = e2.step(a, data={"x": xy[0], "y": xy[1]})
            else:
                f2 = e2.step(a)
        c2 = census(f2.frame[-1])
        h2 = r38_head(np.asarray(f2.frame[-1]))
        print(f"[R40] {tag}: head->{h2} lv={f2.levels_completed} score={getattr(f2,'score','?')} "
              f"st={str(f2.state).split('.')[-1]} delta={ {k: c2.get(k,0)-c1.get(k,0) for k in set(c1)|set(c2) if c2.get(k,0)!=c1.get(k,0)} }")

RINGOFF = [(-2,0),(-1,-1),(-1,0),(-1,1),(0,-2),(0,-1),(0,1),(0,2),(1,-1),(1,0),(1,1),(2,0)]

def r41_sheep(G):
    """cores (colour 14/15) with >=6 surrounding ring cells of colour 3 or 0"""
    G = np.asarray(G)
    out = []
    for col in (14, 15):
        for y, x in np.argwhere(G == col):
            x, y = int(x), int(y)
            ring = [int(G[y+dy][x+dx]) for dx, dy in RINGOFF
                    if 0 <= x+dx < 64 and 0 <= y+dy < 64]
            n30 = sum(1 for v in ring if v in (3, 0))
            if n30 >= 6:
                out.append((col, x, y, "0ring" if ring.count(0) > ring.count(3) else "3ring"))
    return out

if "R41" in PHASES:
    def census(Gr):
        c, n = np.unique(np.asarray(Gr), return_counts=True)
        return {int(a): int(b) for a, b in zip(c, n)}
    PEN14 = (55, 53)
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    sheep_prev = (39, 16)
    stallfuel = census(BASE_FR.frame[-1]).get(0, 0)
    for step in range(60):
        G = np.asarray(f.frame[-1])
        dog = r38_head(G)
        flock = r41_sheep(G)
        mine = [s for s in flock if s[0] == 14]
        if not mine or dog is None:
            print(f"[R41] step {step}: dog={dog} flock={flock} lv={f.levels_completed} st={f.state}")
            break
        sx, sy = min(((s[1], s[2]) for s in mine),
                     key=lambda p: max(abs(p[0]-sheep_prev[0]), abs(p[1]-sheep_prev[1])))
        sheep_prev = (sx, sy)
        dpen = max(abs(sx-PEN14[0]), abs(sy-PEN14[1]))
        if dpen <= 1:
            print(f"[R41] SHEEP AT PEN step {step}: sheep ({sx},{sy}) lv={f.levels_completed}")
        # ideal dog spot: opposite side of sheep from pen, 4 out
        vx, vy = PEN14[0]-sx, PEN14[1]-sy
        n = max(abs(vx), abs(vy), 1)
        ideal = (sx - 4*vx//n, sy - 4*vy//n)
        def sc_state(fr2):
            G2 = np.asarray(fr2.frame[-1])
            d2 = r38_head(G2)
            fl2 = [s for s in r41_sheep(G2) if s[0] == 14]
            if not fl2 or d2 is None:
                return None
            s2 = min(((s[1], s[2]) for s in fl2),
                     key=lambda p: max(abs(p[0]-sx), abs(p[1]-sy)))
            dp = max(abs(s2[0]-PEN14[0]), abs(s2[1]-PEN14[1]))
            dd = max(abs(d2[0]-ideal[0]), abs(d2[1]-ideal[1]))
            return -100*dp - dd
        cands = [ideal, dog, (sx, sy)]
        for dd_ in (4, 8):
            cands.append((dog[0]+(ideal[0]-dog[0])*dd_//max(abs(ideal[0]-dog[0]),abs(ideal[1]-dog[1]),1),
                          dog[1]+(ideal[1]-dog[1])*dd_//max(abs(ideal[0]-dog[0]),abs(ideal[1]-dog[1]),1)))
            cands.append((dog[0]-(ideal[0]-dog[0])*dd_//max(abs(ideal[0]-dog[0]),abs(ideal[1]-dog[1]),1),
                          dog[1]-(ideal[1]-dog[1])*dd_//max(abs(ideal[0]-dog[0]),abs(ideal[1]-dog[1]),1)))
        cands = [(int(min(63,max(0,x))), int(min(63,max(0,y)))) for x, y in cands]
        best = None
        for xy1 in cands:
            e1 = copy.deepcopy(e)
            a = GameAction.from_id(6); a.set_data({"x": xy1[0], "y": xy1[1]})
            f1 = e1.step(a, data={"x": xy1[0], "y": xy1[1]})
            st1 = str(f1.state)
            if "GAME_OVER" in st1:
                continue
            if f1.levels_completed > lv0:
                best = (10**6, xy1, e1, f1); break
            s1v = sc_state(f1)
            for xy2 in cands:
                e2 = copy.deepcopy(e1)
                a = GameAction.from_id(6); a.set_data({"x": xy2[0], "y": xy2[1]})
                f2 = e2.step(a, data={"x": xy2[0], "y": xy2[1]})
                if "GAME_OVER" in str(f2.state):
                    continue
                if f2.levels_completed > lv0:
                    sc = 10**6
                else:
                    v = sc_state(f2)
                    sc = v if v is not None else 10**4
                if best is None or sc > best[0]:
                    best = (sc, xy1, e1, f1)
        if best is None:
            print(f"[R41] step {step}: no viable click"); break
        sc, xy1, e, f = best
        if f.levels_completed > lv0:
            print(f"[R41] *** LEVEL UP step {step} via {xy1} ***"); break
        if step % 3 == 0:
            G2 = np.asarray(f.frame[-1])
            fl = r41_sheep(G2)
            print(f"[R41] step {step}: click{xy1} dog={r38_head(G2)} sheep14={[(s[1],s[2],s[3]) for s in fl if s[0]==14]} "
                  f"dpen={dpen} fuel={int((G2[:,0]==0).sum())}")
    G2 = np.asarray(f.frame[-1])
    print(f"[R41] final lv={f.levels_completed} st={str(f.state).split('.')[-1]} flock={r41_sheep(G2)} "
          f"fuel={int((G2[:,0]==0).sum())}")

def r42_sheep(G):
    """true sheep only: cores with a 3-coloured ring (the tag has a 0-ring)"""
    return [(c, x, y) for c, x, y, kind in r41_sheep(G) if kind == "3ring"]

def r42_fuel(G):
    return int((np.asarray(G)[:, 0] == 0).sum())

if "R42" in PHASES:
    PEN14 = (55, 53)
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    target_prev = None
    for step in range(70):
        G = np.asarray(f.frame[-1])
        dog = r38_head(G)
        sheep = [s for s in r42_sheep(G) if s[0] == 14]
        if dog is None or not sheep:
            print(f"[R42] step {step}: dog={dog} sheep={sheep} lv={f.levels_completed} st={f.state}")
            break
        if target_prev is None:
            sx, sy = min(((x, y) for _, x, y in sheep),
                         key=lambda p: max(abs(p[0]-PEN14[0]), abs(p[1]-PEN14[1])))
        else:
            sx, sy = min(((x, y) for _, x, y in sheep),
                         key=lambda p: max(abs(p[0]-target_prev[0]), abs(p[1]-target_prev[1])))
        target_prev = (sx, sy)
        dpen = max(abs(sx-PEN14[0]), abs(sy-PEN14[1]))
        fuel0 = r42_fuel(G)
        vx, vy = PEN14[0]-sx, PEN14[1]-sy
        n = max(abs(vx), abs(vy), 1)
        ideal = (sx - 4*vx//n, sy - 4*vy//n)
        def sc_state(fr2):
            G2 = np.asarray(fr2.frame[-1])
            d2 = r38_head(G2)
            sh2 = [(x, y) for c, x, y in r42_sheep(G2) if c == 14]
            if d2 is None or not sh2:
                return None
            s2 = min(sh2, key=lambda p: max(abs(p[0]-sx), abs(p[1]-sy)))
            dp = max(abs(s2[0]-PEN14[0]), abs(s2[1]-PEN14[1]))
            dd = max(abs(d2[0]-ideal[0]), abs(d2[1]-ideal[1]))
            return -1000*dp - 10*dd - 3*(fuel0 - r42_fuel(G2))
        cur = sc_state(f)
        cands = {ideal, (dog[0], dog[1]), (sx, sy)}
        for r in (4, 8):
            for ddx, ddy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)):
                cands.add((dog[0]+ddx*r, dog[1]+ddy*r))
        vix, viy = ideal[0]-dog[0], ideal[1]-dog[1]
        nn = max(abs(vix), abs(viy), 1)
        cands.add((dog[0]+vix*14//nn, dog[1]+viy*14//nn))
        cands.add((dog[0]-vix*10//nn, dog[1]-viy*10//nn))
        cands = [(int(min(63,max(0,x))), int(min(63,max(0,y)))) for x, y in cands]
        def try1(env0, fr0, xy):
            e1 = copy.deepcopy(env0)
            a = GameAction.from_id(6); a.set_data({"x": xy[0], "y": xy[1]})
            f1 = e1.step(a, data={"x": xy[0], "y": xy[1]})
            return e1, f1
        best = None
        for xy1 in cands:
            e1, f1 = try1(e, f, xy1)
            if "GAME_OVER" in str(f1.state):
                continue
            if f1.levels_completed > lv0:
                best = (10**6, xy1, e1, f1); break
            v = sc_state(f1)
            sc = v if v is not None else 10**4
            if best is None or sc > best[0]:
                best = (sc, xy1, e1, f1)
        if best is not None and cur is not None and best[0] <= cur and best[0] < 10**4:
            # depth-1 makes no progress: depth-2 over promising firsts
            firsts = sorted(cands, key=lambda xy: -(sc_state(try1(e, f, xy)[1]) or -10**9))[:6]
            best2 = None
            for xy1 in firsts:
                e1, f1 = try1(e, f, xy1)
                if "GAME_OVER" in str(f1.state):
                    continue
                for xy2 in cands:
                    e2, f2 = try1(e1, f1, xy2)
                    if "GAME_OVER" in str(f2.state):
                        continue
                    if f2.levels_completed > lv0:
                        best2 = (10**6, xy1, e1, f1); break
                    v = sc_state(f2)
                    if v is not None and (best2 is None or v > best2[0]):
                        best2 = (v, xy1, e1, f1)
                if best2 and best2[0] >= 10**6:
                    break
            if best2 is not None and best2[0] > best[0]:
                best = best2
        if best is None:
            print(f"[R42] step {step}: no viable click (fuel {fuel0})"); break
        sc, xy1, e, f = best
        if f.levels_completed > lv0:
            print(f"[R42] *** LEVEL UP step {step} via {xy1} ***"); break
        G2 = np.asarray(f.frame[-1])
        if step % 2 == 0:
            print(f"[R42] step {step}: click{xy1} dog={r38_head(G2)} sheep={[(x,y) for c,x,y in r42_sheep(G2) if c==14]} "
                  f"dpen={dpen} fuel={r42_fuel(G2)}")
        if r42_fuel(G2) < 6:
            print(f"[R42] fuel critical, stopping"); break
    G2 = np.asarray(f.frame[-1])
    print(f"[R42] final lv={f.levels_completed} st={str(f.state).split('.')[-1]} "
          f"sheep={r42_sheep(G2)} fuel={r42_fuel(G2)}")

if "R43" in PHASES:
    # calibrate sheep flee: drive dog stepwise toward sheep (39,16) from W, log sheep each step
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    def click(x, y):
        global e, f
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        f = e.step(a, data={"x": int(x), "y": int(y)})
    sheep0 = (39, 16)
    for step in range(14):
        G = np.asarray(f.frame[-1])
        dog = r38_head(G)
        sh = [(x, y) for c, x, y in r42_sheep(G) if c == 14]
        s = min(sh, key=lambda p: max(abs(p[0]-sheep0[0]), abs(p[1]-sheep0[1]))) if sh else None
        if s: sheep0 = s
        d = max(abs(dog[0]-s[0]), abs(dog[1]-s[1])) if s else None
        print(f"[R43] step {step}: dog={dog} sheep={s} d={d} allsheep={sh}")
        if s is None:
            break
        # click one step toward sheep, close range (consume tag as we go)
        vx, vy = s[0]-dog[0], s[1]-dog[1]
        n = max(abs(vx), abs(vy), 1)
        click(dog[0] + 3*vx//n, dog[1] + 3*vy//n)

if "R44" in PHASES:
    H = (27, 15)
    def mv_of(dxy):
        e = copy.deepcopy(BASE_ENV)
        x, y = H[0]+dxy[0], H[1]+dxy[1]
        if not (0 <= x < 64 and 0 <= y < 64):
            return None
        a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
        f = e.step(a, data={"x": x, "y": y})
        h1 = r38_head(np.asarray(f.frame[-1]))
        return (h1[0]-H[0], h1[1]-H[1]) if h1 else None
    FLEE0 = (3, 0)   # -pull(tag(14,16)-head) at BASE, established
    xs = [-14,-10,-7,-5,-3,-2,-1,0,1,2,3,5,7,10,14]
    print("[R44] pull_x table (dy=0):")
    px = {}
    for dx in xs:
        mv = mv_of((dx, 0))
        if mv:
            px[dx] = (mv[0]-FLEE0[0], mv[1]-FLEE0[1])
    print(f"[R44] {px}")
    print("[R44] pull_y table (dx=0):")
    py = {}
    for dy in xs:
        mv = mv_of((0, dy))
        if mv:
            py[dy] = (mv[0]-FLEE0[0], mv[1]-FLEE0[1])
    print(f"[R44] {py}")
    for d in [(-7,-7), (7,7), (-7,7), (10,-5)]:
        mv = mv_of(d)
        if mv:
            p = (mv[0]-FLEE0[0], mv[1]-FLEE0[1])
            sep = (px.get(d[0], ('?',))[0], py.get(d[1], (0,'?'))[1])
            print(f"[R44] separability {d}: measured {p} vs separable {sep}")

def r45_px(d):
    if d <= -12: return -3
    if d <= -8: return -2
    if d <= -4: return -1
    if d <= 0: return 0
    if d <= 3: return 1
    if d <= 8: return 2
    return 3

def r45_py(d):
    if d <= -9: return -3
    if d <= -6: return -2
    if d <= -2: return -1
    if d <= 2: return 0
    if d <= 6: return 1
    if d <= 11: return 2
    return 3

if "R45" in PHASES:
    PEN14 = (55, 53)
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    tag = (14, 16)
    sheep_prev = (23, 21)
    push_rot = 0
    import math
    stuck = 0
    for step in range(120):
        G = np.asarray(f.frame[-1])
        dog = r38_head(G)
        allsheep = r42_sheep(G)
        sh14 = [(x, y) for c, x, y in allsheep if c == 14]
        if dog is None or not sh14:
            print(f"[R45] step {step}: dog={dog} sheep={allsheep} lv={f.levels_completed} st={f.state}")
            break
        s = min(sh14, key=lambda p: max(abs(p[0]-sheep_prev[0]), abs(p[1]-sheep_prev[1])))
        smoved = s != sheep_prev
        sheep_prev = s
        dpen = max(abs(s[0]-PEN14[0]), abs(s[1]-PEN14[1]))
        if dpen <= 2:
            print(f"[R45] SHEEP AT PEN step {step} lv={f.levels_completed}")
        # push direction with rotation offset when stuck
        ang = math.atan2(PEN14[1]-s[1], PEN14[0]-s[0]) + push_rot
        ux, uy = math.cos(ang), math.sin(ang)
        goal_dog = (int(round(s[0] - 3*ux)), int(round(s[1] - 3*uy)))
        # predictive click choice: maximize movement toward goal_dog, avoiding sheep-ring cells
        vx, vy = goal_dog[0]-dog[0], goal_dog[1]-dog[1]
        best = None
        for ox in (-14,-10,-7,-5,-3,-1,0,1,3,5,7,10,14):
            for oy in (-14,-10,-7,-5,-3,-1,0,1,3,5,7,10,14):
                cx, cy = dog[0]+ox, dog[1]+oy
                if not (1 <= cx < 63 and 1 <= cy < 63):
                    continue
                if any(max(abs(cx-px_), abs(cy-py_)) <= 3 for _, px_, py_ in allsheep):
                    continue
                mvp = (r45_px(ox) - r45_px(tag[0]-dog[0]), r45_py(oy) - r45_py(tag[1]-dog[1]))
                nd = max(abs(vx-mvp[0]), abs(vy-mvp[1]))
                if best is None or nd < best[0]:
                    best = (nd, (cx, cy), mvp)
        nd, click, mvp = best
        a = GameAction.from_id(6); a.set_data({"x": click[0], "y": click[1]})
        f = e.step(a, data={"x": click[0], "y": click[1]})
        st = str(f.state)
        if "GAME_OVER" in st:
            print(f"[R45] DEAD step {step}"); break
        if f.levels_completed > lv0:
            print(f"[R45] *** LEVEL UP step {step} ***"); break
        tag = click
        G2 = np.asarray(f.frame[-1])
        dog2 = r38_head(G2)
        actual = (dog2[0]-dog[0], dog2[1]-dog[1]) if dog2 else None
        if actual == (0, 0) and not smoved:
            stuck += 1
        else:
            stuck = 0
        if stuck >= 4:
            push_rot = 0.6 if push_rot == 0 else (-0.6 if push_rot > 0 else 0.0)
            stuck = 0
        if step % 5 == 0:
            print(f"[R45] step {step}: dog={dog2} sheep={s} dpen={dpen} pred={mvp} act={actual} "
                  f"fuel={r42_fuel(G2)} rot={push_rot:.1f}")
    G2 = np.asarray(f.frame[-1])
    print(f"[R45] final lv={f.levels_completed} st={str(f.state).split('.')[-1]} sheep={r42_sheep(G2)} fuel={r42_fuel(G2)}")

R46_OFF = (-14,-10,-7,-5,-3,-1,0,1,3,5,7,10,14)

def r46_axis_plan(pfun, tagd, want):
    """depth-2: best offset o1 maximizing mv1 + best mv2, weighted by want sign"""
    best = (None, -99)
    for o1 in R46_OFF:
        mv1 = pfun(o1) - pfun(tagd)
        t2 = o1 - mv1
        mv2 = max((pfun(o2) - pfun(t2)) * want for o2 in R46_OFF)
        v = (mv1 * want) * 1.2 + mv2
        if v > best[1]:
            best = (o1, v)
    return best[0]

if "R46" in PHASES:
    PEN14 = (55, 53)
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    tag = (14, 16)
    sheep_prev = (23, 21)
    for step in range(150):
        G = np.asarray(f.frame[-1])
        dog = r38_head(G)
        allsheep = r42_sheep(G)
        sh14 = [(x, y) for c, x, y in allsheep if c == 14]
        if dog is None or not sh14:
            print(f"[R46] step {step}: dog={dog} sheep={allsheep} lv={f.levels_completed} st={f.state}")
            break
        s = min(sh14, key=lambda p: max(abs(p[0]-sheep_prev[0]), abs(p[1]-sheep_prev[1])))
        sheep_prev = s
        dpen = max(abs(s[0]-PEN14[0]), abs(s[1]-PEN14[1]))
        vx, vy = PEN14[0]-s[0], PEN14[1]-s[1]
        n = (vx*vx+vy*vy) ** 0.5 or 1
        ux, uy = vx/n, vy/n
        A = (s[0] - 3*ux, s[1] - 3*uy)           # anti-pen anchor
        dA = max(abs(dog[0]-A[0]), abs(dog[1]-A[1]))
        if dA > 2.5:
            target = A                            # get behind the sheep
        else:
            target = (s[0] + 1*ux, s[1] + 1*uy)   # lunge through toward pen side
        wx = 0 if abs(target[0]-dog[0]) < 1 else (1 if target[0] > dog[0] else -1)
        wy = 0 if abs(target[1]-dog[1]) < 1 else (1 if target[1] > dog[1] else -1)
        ox = r46_axis_plan(r45_px, tag[0]-dog[0], wx) if wx else 0
        oy = r46_axis_plan(r45_py, tag[1]-dog[1], wy) if wy else 0
        cx, cy = dog[0]+ox, dog[1]+oy
        # avoid selection clicks on any sheep ring
        if any(max(abs(cx-px_), abs(cy-py_)) <= 3 for _, px_, py_ in allsheep):
            cx += 4 if cx <= dog[0] else -4
        cx = int(min(62, max(1, cx))); cy = int(min(62, max(1, cy)))
        a = GameAction.from_id(6); a.set_data({"x": cx, "y": cy})
        f = e.step(a, data={"x": cx, "y": cy})
        if "GAME_OVER" in str(f.state):
            print(f"[R46] DEAD step {step} fuel was {r42_fuel(G)}"); break
        if f.levels_completed > lv0:
            print(f"[R46] *** LEVEL UP step {step} ***"); break
        tag = (cx, cy)
        if step % 6 == 0:
            G2 = np.asarray(f.frame[-1])
            print(f"[R46] step {step}: dog={r38_head(G2)} sheep={s} dpen={dpen} "
                  f"tgt={'A' if target==A else 'lunge'} fuel={r42_fuel(G2)}")
    G2 = np.asarray(f.frame[-1])
    print(f"[R46] final lv={f.levels_completed} st={str(f.state).split('.')[-1]} sheep={r42_sheep(G2)} fuel={r42_fuel(G2)}")

def r47_goto(e, f, dst, tag, maxclicks, avoid_sheep_sel=None, log=None):
    """drive dog to within 1 of dst using tag-reset cycles; returns e,f,tag,clicks"""
    clicks = 0
    lastpos = None; stalls = 0
    while clicks < maxclicks:
        G = np.asarray(f.frame[-1])
        dog = r38_head(G)
        if dog is None:
            return e, f, tag, clicks, False
        if max(abs(dog[0]-dst[0]), abs(dog[1]-dst[1])) <= 1:
            return e, f, tag, clicks, True
        allsheep = r42_sheep(G)
        # candidate 1: far click toward dst; candidate 2: tag-reset on a selectable then far click
        tagd = (tag[0]-dog[0], tag[1]-dog[1])
        want = (dst[0]-dog[0], dst[1]-dog[1])
        wx = 0 if want[0] == 0 else (1 if want[0] > 0 else -1)
        wy = 0 if want[1] == 0 else (1 if want[1] > 0 else -1)
        pred = (r45_px(14*wx) - r45_px(tagd[0]), r45_py(14*wy) - r45_py(tagd[1]))
        gain = pred[0]*wx + pred[1]*wy
        if gain < 2:
            # tag reset: select nearest sheep/station core (no movement)
            sel = None
            for c, sx_, sy_ in allsheep:
                if avoid_sheep_sel and (sx_, sy_) == avoid_sheep_sel:
                    continue
                d_ = max(abs(sx_-dog[0]), abs(sy_-dog[1]))
                if sel is None or d_ < sel[0]:
                    sel = (d_, (sx_, sy_))
            if sel is not None and max(abs(tag[0]-dog[0]), abs(tag[1]-dog[1])) > 4:
                x, y = sel[1]
                a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
                f = e.step(a, data={"x": x, "y": y}); clicks += 1
                if "GAME_OVER" in str(f.state):
                    return e, f, tag, clicks, False
                tag = (x, y)
                continue
        cx = dog[0] + (14*wx if wx else 0)
        cy = dog[1] + (14*wy if wy else 0)
        cx = int(min(62, max(1, cx))); cy = int(min(62, max(1, cy)))
        if any(max(abs(cx-px_), abs(cy-py_)) <= 3 for _, px_, py_ in allsheep):
            cy += 4 if cy <= dog[1] else -4
            cy = int(min(62, max(1, cy)))
        a = GameAction.from_id(6); a.set_data({"x": cx, "y": cy})
        f = e.step(a, data={"x": cx, "y": cy}); clicks += 1
        if "GAME_OVER" in str(f.state):
            return e, f, tag, clicks, False
        tag = (cx, cy)
        dog2 = r38_head(np.asarray(f.frame[-1]))
        if log:
            log(f"goto: dog {dog}->{dog2} click ({cx},{cy})")
        if dog2 == lastpos:
            stalls += 1
            if stalls > 6:
                return e, f, tag, clicks, False
        else:
            stalls = 0
        lastpos = dog2
    return e, f, tag, clicks, False

if "R47" in PHASES:
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    tag = (14, 16)
    e, f, tag, used, ok = r47_goto(e, f, (19, 20), tag, 30,
                                    log=lambda m: print(f"[R47] {m}"))
    G = np.asarray(f.frame[-1])
    print(f"[R47] goto A: ok={ok} clicks={used} dog={r38_head(G)} fuel={r42_fuel(G)} "
          f"sheep={[(x,y) for c,x,y in r42_sheep(G) if c==14]}")
    # lunges: charge the sheep from W, log its hops
    for lunge in range(6):
        G = np.asarray(f.frame[-1])
        dog = r38_head(G)
        sh = [(x, y) for c, x, y in r42_sheep(G) if c == 14]
        s = min(sh, key=lambda p: max(abs(p[0]-dog[0]), abs(p[1]-dog[1]))) if sh else None
        if s is None:
            break
        e, f, tag, used2, ok2 = r47_goto(e, f, s, tag, 8, avoid_sheep_sel=s)
        G2 = np.asarray(f.frame[-1])
        sh2 = [(x, y) for c, x, y in r42_sheep(G2) if c == 14]
        s2 = min(sh2, key=lambda p: max(abs(p[0]-s[0]), abs(p[1]-s[1]))) if sh2 else None
        print(f"[R47] lunge {lunge}: dog {dog}->{r38_head(G2)} sheep {s}->{s2} "
              f"clicks={used2} fuel={r42_fuel(G2)} lv={f.levels_completed}")

def r48_cands(G, h, target):
    vx, vy = target[0]-h[0], target[1]-h[1]
    n = max(abs(vx), abs(vy), 1)
    out = [target, h]
    for dd in (3, 6, 9, 14):
        out.append((h[0]+vx*dd//n, h[1]+vy*dd//n))
        out.append((h[0]-vx*dd//n, h[1]-vy*dd//n))
    out.append((target[0]+vx*8//n, target[1]+vy*8//n))
    for c, sx, sy in r42_sheep(G):
        out.append((sx, sy))                      # selection / tag reset
    for kind, x, y, k2 in r41_sheep(G):
        if k2 == "0ring":
            out.append((x, y))
    return [(int(min(62,max(1,x))), int(min(62,max(1,y)))) for x, y in out]

def r48_drive(env, fr, target, cap, label, stop_at=1, quiet=True):
    lv0 = fr.levels_completed
    for step in range(cap):
        G = np.asarray(fr.frame[-1]); h = r38_head(G)
        if h is None:
            return env, fr, False
        d0 = max(abs(h[0]-target[0]), abs(h[1]-target[1]))
        if d0 <= stop_at:
            return env, fr, True
        best = None
        for xy1 in r48_cands(G, h, target):
            e1 = copy.deepcopy(env)
            a = GameAction.from_id(6); a.set_data({"x": xy1[0], "y": xy1[1]})
            f1 = e1.step(a, data={"x": xy1[0], "y": xy1[1]})
            if "GAME_OVER" in str(f1.state):
                continue
            if f1.levels_completed > lv0:
                print(f"[{label}] *** LEVEL UP via {xy1} ***")
                return e1, f1, True
            G1 = np.asarray(f1.frame[-1]); h1 = r38_head(G1)
            if h1 is None:
                continue
            d1 = max(abs(h1[0]-target[0]), abs(h1[1]-target[1]))
            if d1 <= stop_at:
                best = (10**5, xy1, e1, f1); break
            for xy2 in r48_cands(G1, h1, target):
                e2 = copy.deepcopy(e1)
                a = GameAction.from_id(6); a.set_data({"x": xy2[0], "y": xy2[1]})
                f2 = e2.step(a, data={"x": xy2[0], "y": xy2[1]})
                if "GAME_OVER" in str(f2.state):
                    continue
                if f2.levels_completed > lv0:
                    sc = 10**6
                else:
                    h2 = r38_head(np.asarray(f2.frame[-1]))
                    if h2 is None:
                        continue
                    sc = -2*max(abs(h2[0]-target[0]), abs(h2[1]-target[1])) - 0.5*d1
                if best is None or sc > best[0]:
                    best = (sc, xy1, e1, f1)
        if best is None:
            return env, fr, False
        sc, xy1, env, fr = best
        if not quiet:
            h1 = r38_head(np.asarray(fr.frame[-1]))
            print(f"[{label}] step {step}: click{xy1} dog->{h1}")
        if sc >= 10**5:
            return env, fr, True
    return env, fr, False

if "R48" in PHASES:
    PEN14 = (55, 53)
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    sheep_prev = (23, 21)
    for cycle in range(18):
        G = np.asarray(f.frame[-1])
        sh = [(x, y) for c, x, y in r42_sheep(G) if c == 14]
        allrings = r41_sheep(G)
        s = min(sh, key=lambda p: max(abs(p[0]-sheep_prev[0]), abs(p[1]-sheep_prev[1]))) if sh else None
        if s is None:
            sel = [(x, y) for c, x, y, k in allrings if c == 14 and k == "0ring"]
            s = sel[0] if sel else None
        if s is None:
            print(f"[R48] cycle {cycle}: sheep lost; rings={allrings}"); break
        sheep_prev = s
        dpen = max(abs(s[0]-PEN14[0]), abs(s[1]-PEN14[1]))
        vx, vy = PEN14[0]-s[0], PEN14[1]-s[1]
        n = (vx*vx+vy*vy) ** 0.5 or 1
        A = (int(round(s[0] - 4*vx/n)), int(round(s[1] - 4*vy/n)))
        e, f, ok1 = r48_drive(e, f, A, 10, "R48")
        if f.levels_completed > lv0:
            print(f"[R48] *** LEVEL UP in goto ***"); break
        e, f, ok2 = r48_drive(e, f, s, 6, "R48", stop_at=3)
        if f.levels_completed > lv0:
            print(f"[R48] *** LEVEL UP in lunge ***"); break
        G2 = np.asarray(f.frame[-1])
        sh2 = r42_sheep(G2)
        print(f"[R48] cycle {cycle}: sheep {s} dpen={dpen} gotoA={ok1} lunge={ok2} "
              f"dog={r38_head(G2)} fuel={r42_fuel(G2)} sheep14={[(x,y) for c,x,y in sh2 if c==14]}")
        if r42_fuel(G2) < 8:
            print("[R48] fuel low, stop"); break
    print(f"[R48] final lv={f.levels_completed} st={str(f.state).split('.')[-1]}")

if "R50" in PHASES:
    PEN14 = (55, 53)
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    def click(x, y):
        global e, f
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        f = e.step(a, data={"x": int(x), "y": int(y)})
        return f
    # select sheep (23,21)
    click(23, 21)
    G = np.asarray(f.frame[-1])
    print(f"[R50] after select: rings={r41_sheep(G)} dog={r38_head(G)}")
    s = (23, 21)
    for step in range(60):
        G = np.asarray(f.frame[-1])
        rings = r41_sheep(G)
        sel = [(x, y) for c, x, y, k in rings if k == "0ring"]
        cur = min(sel, key=lambda p: max(abs(p[0]-s[0]), abs(p[1]-s[1]))) if sel else None
        if cur is None:
            print(f"[R50] step {step}: selection lost; rings={rings}"); break
        s = cur
        dpen = max(abs(s[0]-PEN14[0]), abs(s[1]-PEN14[1]))
        if dpen <= 1:
            print(f"[R50] SHEEP AT PEN step {step}: {s} lv={f.levels_completed}")
        # order toward pen: click ~10 ahead of the sheep in pen direction
        vx, vy = PEN14[0]-s[0], PEN14[1]-s[1]
        n = max(abs(vx), abs(vy), 1)
        ox, oy = s[0] + vx*10//n, s[1] + vy*10//n
        ox = int(min(62, max(1, ox))); oy = int(min(62, max(1, oy)))
        click(ox, oy)
        st = str(f.state)
        if "GAME_OVER" in st:
            print(f"[R50] DEAD step {step}"); break
        if f.levels_completed > lv0:
            print(f"[R50] *** LEVEL UP step {step} ***"); break
        if step % 3 == 0:
            G2 = np.asarray(f.frame[-1])
            print(f"[R50] step {step}: order({ox},{oy}) sheep={s} dpen={dpen} dog={r38_head(G2)} "
                  f"fuel={r42_fuel(G2)} rings={[(c,x,y,k) for c,x,y,k in r41_sheep(G2) if k=='0ring']}")
    G2 = np.asarray(f.frame[-1])
    print(f"[R50] final lv={f.levels_completed} st={str(f.state).split('.')[-1]} rings={r41_sheep(G2)} fuel={r42_fuel(G2)}")

if "R51" in PHASES:
    PEN14 = (55, 53); PEN15 = (34, 57)
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    zone_clicks = 0
    def click(x, y, tag=""):
        global e, f, zone_clicks
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        f = e.step(a, data={"x": int(x), "y": int(y)})
        if y >= 50:
            zone_clicks += 1
        G2 = np.asarray(f.frame[-1])
        print(f"[R51] click({x},{y}) {tag}: st={str(f.state).split('.')[-1]} lv={f.levels_completed} "
              f"fuel={r42_fuel(G2)} zoneclicks={zone_clicks} "
              f"rings={[(c,xx,yy,k) for c,xx,yy,k in r41_sheep(G2)]}")
        return "GAME_OVER" in str(f.state) or f.levels_completed > lv0
    plan = [((23, 21), PEN14), ((39, 16), PEN14), ((34, 9), PEN14), ((14, 16), PEN14),
            ((37, 34), PEN15), ((52, 40), PEN15)]
    done = False
    for (sx, sy), pen in plan:
        if done:
            break
        G = np.asarray(f.frame[-1])
        cores = {(x, y) for c, x, y, k in r41_sheep(G)}
        if (sx, sy) not in cores:
            print(f"[R51] sheep ({sx},{sy}) not found; rings={r41_sheep(G)}")
            continue
        if click(sx, sy, "select"):
            done = True; break
        if click(pen[0], pen[1], f"order->pen{pen}"):
            done = True; break
    G2 = np.asarray(f.frame[-1])
    print(f"[R51] FINAL lv={f.levels_completed} st={f.state} fuel={r42_fuel(G2)}")

if "R52" in PHASES:
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    def click(x, y, tag=""):
        global e, f
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        f = e.step(a, data={"x": int(x), "y": int(y)})
        G2 = np.asarray(f.frame[-1])
        print(f"[R52] click({x},{y}) {tag}: st={str(f.state).split('.')[-1]} lv={f.levels_completed} "
              f"fuel={r42_fuel(G2)} rings={[(c,xx,yy,k) for c,xx,yy,k in r41_sheep(G2) if c==14]}")
        return "GAME_OVER" in str(f.state) or f.levels_completed > lv0
    plan = [((23, 21), (54, 52)), ((39, 16), (56, 54)), ((34, 9), (54, 54)), ((14, 16), (56, 52))]
    for (sx, sy), dst in plan:
        if click(sx, sy, "select"):
            break
        if click(dst[0], dst[1], f"order->{dst}"):
            break
    G2 = np.asarray(f.frame[-1])
    print(f"[R52] FINAL lv={f.levels_completed} st={f.state} fuel={r42_fuel(G2)}")
    sym = {0:'#',1:'o',2:'A',3:'3',5:'.',6:'@',10:'t',14:'E',15:'F'}
    print("[R52] pen region:")
    for y in range(48, 60):
        print("[R52] " + "".join(sym.get(int(G2[y][x]), '?') for x in range(46, 64)))

if "R53" in PHASES:
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    def click(x, y, tag=""):
        global e, f
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        f = e.step(a, data={"x": int(x), "y": int(y)})
        G2 = np.asarray(f.frame[-1])
        print(f"[R53] click({x},{y}) {tag}: st={str(f.state).split('.')[-1]} lv={f.levels_completed} "
              f"fuel={r42_fuel(G2)} rings14={[(xx,yy,k) for c,xx,yy,k in r41_sheep(G2) if c==14]}")
        return "GAME_OVER" in str(f.state) or f.levels_completed > lv0
    plan = [((23, 21), (56, 55)), ((39, 16), (53, 51)), ((34, 9), (56, 52)), ((14, 16), (53, 54))]
    halted = False
    for (sx, sy), dst in plan:
        if click(sx, sy, "select"):
            halted = True; break
        if click(dst[0], dst[1], f"order->{dst}"):
            halted = True; break
    if not halted:
        print("[R53] all four ordered; probing endgame...")
        # settle actions to let any completion trigger
        for aid in (5, 1):
            e2 = copy.deepcopy(e)
            a = GameAction.from_id(aid)
            f2 = e2.step(a)
            print(f"[R53] settle action {aid}: lv={f2.levels_completed} st={str(f2.state).split('.')[-1]}")
    G2 = np.asarray(f.frame[-1])
    print(f"[R53] FINAL lv={f.levels_completed} st={f.state} fuel={r42_fuel(G2)}")
    sym = {0:'#',1:'o',2:'A',3:'3',5:'.',6:'@',10:'t',14:'E',15:'F'}
    print("[R53] pen region:")
    for y in range(47, 60):
        print("[R53] " + "".join(sym.get(int(G2[y][x]), '?') for x in range(46, 64)))

if "R54" in PHASES:
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    def click(x, y, tag=""):
        global e, f
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        f = e.step(a, data={"x": int(x), "y": int(y)})
        G2 = np.asarray(f.frame[-1])
        print(f"[R54] click({x},{y}) {tag}: st={str(f.state).split('.')[-1]} lv={f.levels_completed} "
              f"rings14={[(xx,yy,k) for c,xx,yy,k in r41_sheep(G2) if c==14]}")
        return "GAME_OVER" in str(f.state) or f.levels_completed > lv0
    plan = [((23, 21), [(33, 31), (50, 46), (58, 53)]),
            ((39, 16), [(35, 30), (50, 46), (52, 53)]),
            ((34, 9),  [(35, 30), (50, 46), (55, 51)]),
            ((14, 16), [(22, 28), (40, 40), (50, 46), (55, 55)])]
    halted = False
    for (sx, sy), hops in plan:
        if halted: break
        if click(sx, sy, "select"):
            halted = True; break
        for hx, hy in hops:
            if click(hx, hy, f"hop"):
                halted = True; break
    G2 = np.asarray(f.frame[-1])
    print(f"[R54] FINAL lv={f.levels_completed} st={f.state} fuel={r42_fuel(G2)}")
    sym = {0:'#',1:'o',2:'A',3:'3',5:'.',6:'@',10:'t',14:'E',15:'F'}
    for y in range(47, 60):
        print("[R54] " + "".join(sym.get(int(G2[y][x]), '?') for x in range(44, 64)))

if "R55" in PHASES:
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    def click(x, y, tag=""):
        global e, f
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        f = e.step(a, data={"x": int(x), "y": int(y)})
        G2 = np.asarray(f.frame[-1])
        print(f"[R55] click({x},{y}) {tag}: st={str(f.state).split('.')[-1]} lv={f.levels_completed} "
              f"rings14={[(xx,yy,k) for c,xx,yy,k in r41_sheep(G2) if c==14]}")
        return "GAME_OVER" in str(f.state) or f.levels_completed > lv0
    plan = [((23, 21), [(33, 31), (50, 46), (58, 53)]),
            ((39, 16), [(50, 46), (52, 53)]),
            ((14, 16), [(22, 28), (40, 40), (50, 46), (55, 55)]),
            ((34, 9),  [(33, 31), (50, 46), (55, 51)])]
    for (sx, sy), hops in plan:
        if click(sx, sy, "select"):
            break
        stop = False
        for hx, hy in hops:
            if click(hx, hy, "hop"):
                stop = True; break
        if stop:
            break
    print(f"[R55] FINAL lv={f.levels_completed} st={f.state}")

if "R57" in PHASES:
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    import random as _r
    rng = _r.Random(7)
    def stepc(env0, fr0, x, y):
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        return env0.step(a, data={"x": int(x), "y": int(y)})
    def sheep14(fr0):
        return [(x, y) for c, x, y, k in r41_sheep(np.asarray(fr0.frame[-1])) if c == 14]
    def sel14(fr0):
        return [(x, y) for c, x, y, k in r41_sheep(np.asarray(fr0.frame[-1]))
                if c == 14 and k == "0ring"]
    slots = [(52, 53), (58, 53), (55, 50), (55, 54)]
    order = [(23, 21), (39, 16), (14, 16), (34, 9)]
    nact = 0
    done = False
    for si, start in enumerate(order):
        if done: break
        slot = slots[si]
        # select
        cur = min(sheep14(f), key=lambda p: max(abs(p[0]-start[0]), abs(p[1]-start[1])))
        f = stepc(e, f, *cur); nact += 1
        if "GAME_OVER" in str(f.state):
            print(f"[R57]死 selecting {cur}"); break
        pos = cur
        for hop in range(12):
            if max(abs(pos[0]-slot[0]), abs(pos[1]-slot[1])) <= 1:
                break
            vx, vy = slot[0]-pos[0], slot[1]-pos[1]
            n = max(abs(vx), abs(vy), 1)
            cands = [slot] if n <= 25 else []
            for dd in (24, 18, 12, 8):
                cands.append((pos[0]+vx*dd//n, pos[1]+vy*dd//n))
            extra = []
            for cx, cy in cands:
                for jx, jy in ((0,0),(2,0),(-2,0),(0,2),(0,-2),(3,3),(-3,-3),(3,-3),(-3,3)):
                    extra.append((cx+jx, cy+jy))
            moved = False
            for cx, cy in extra:
                cx = int(min(62, max(1, cx))); cy = int(min(62, max(1, cy)))
                if any(max(abs(cx-ox), abs(cy-oy)) <= 2 for ox, oy in sheep14(f)):
                    continue
                e2 = copy.deepcopy(e)
                f2 = stepc(e2, f, cx, cy)
                if "GAME_OVER" in str(f2.state):
                    continue
                s2 = sel14(f2)
                if f2.levels_completed > lv0:
                    e, f = e2, f2; nact += 1
                    print(f"[R57] *** LEVEL UP on order ({cx},{cy}) ***")
                    done = True; moved = True; break
                if s2 and s2[0] != pos:
                    e, f = e2, f2; nact += 1
                    pos = s2[0]; moved = True
                    break
            if done or not moved:
                if not moved:
                    print(f"[R57] sheep {si} STUCK at {pos} -> slot {slot}")
                break
        print(f"[R57] sheep {si} ({start}) -> {pos} (slot {slot}) acts={nact} "
              f"all={sheep14(f)} lv={f.levels_completed}")
    G2 = np.asarray(f.frame[-1])
    print(f"[R57] FINAL lv={f.levels_completed} st={str(f.state).split('.')[-1]} fuel={r42_fuel(G2)} "
          f"sheep={r41_sheep(G2)}")
    if f.levels_completed == lv0 and "GAME_OVER" not in str(f.state):
        for aid in (5, 1, 2):
            e2 = copy.deepcopy(e)
            f2 = e2.step(GameAction.from_id(aid))
            print(f"[R57] probe action {aid}: lv={f2.levels_completed} st={str(f2.state).split('.')[-1]}")

if "R58" in PHASES:
    e = copy.deepcopy(BASE_ENV); f = BASE_FR
    lv0 = f.levels_completed
    def stepc(env0, fr0, x, y):
        a = GameAction.from_id(6); a.set_data({"x": int(x), "y": int(y)})
        return env0.step(a, data={"x": int(x), "y": int(y)})
    def units(fr0, col):
        return [(x, y) for c, x, y, k in r41_sheep(np.asarray(fr0.frame[-1])) if c == col]
    def selected(fr0, col):
        return [(x, y) for c, x, y, k in r41_sheep(np.asarray(fr0.frame[-1]))
                if c == col and k == "0ring"]
    def drive_unit(col, start, slot, maxhops=12):
        global e, f
        cur = min(units(f, col), key=lambda p: max(abs(p[0]-start[0]), abs(p[1]-start[1])))
        f = stepc(e, f, *cur)
        if "GAME_OVER" in str(f.state):
            return "died-select"
        pos = cur
        for hop in range(maxhops):
            if max(abs(pos[0]-slot[0]), abs(pos[1]-slot[1])) <= 1:
                return "parked"
            vx, vy = slot[0]-pos[0], slot[1]-pos[1]
            n = max(abs(vx), abs(vy), 1)
            cands = [slot] if n <= 25 else []
            for dd in (24, 18, 12, 8, 5):
                cands.append((pos[0]+vx*dd//n, pos[1]+vy*dd//n))
            moved = False
            for cx0, cy0 in cands:
                for jx, jy in ((0,0),(2,0),(-2,0),(0,2),(0,-2),(3,3),(-3,-3),(3,-3),(-3,3)):
                    cx = int(min(62, max(1, cx0+jx))); cy = int(min(62, max(1, cy0+jy)))
                    allu = units(f, 14) + units(f, 15)
                    if any(max(abs(cx-ox), abs(cy-oy)) <= 2 for ox, oy in allu):
                        continue
                    e2 = copy.deepcopy(e)
                    f2 = stepc(e2, f, cx, cy)
                    if "GAME_OVER" in str(f2.state):
                        continue
                    if f2.levels_completed > lv0:
                        e, f = e2, f2
                        return "LEVEL"
                    s2 = selected(f2, col)
                    if s2 and s2[0] != pos:
                        e, f = e2, f2; pos = s2[0]; moved = True
                        break
                if moved:
                    break
            if not moved:
                return f"stuck@{pos}"
        return f"hopcap@{pos}"
    plan14 = [((23, 21), (52, 53)), ((39, 16), (58, 53)), ((14, 16), (55, 50)), ((34, 9), (55, 54))]
    plan15 = [((37, 34), (32, 57)), ((52, 40), (36, 57))]
    for start, slot in plan14 + plan15:
        col = 14 if (start, slot) in plan14 else 15
        r = drive_unit(col, start, slot)
        print(f"[R58] unit {col}@{start} -> slot {slot}: {r} lv={f.levels_completed}")
        if r in ("LEVEL", "died-select") or "GAME_OVER" in str(f.state):
            break
    G2 = np.asarray(f.frame[-1])
    print(f"[R58] FINAL lv={f.levels_completed} st={str(f.state).split('.')[-1]} fuel={r42_fuel(G2)} "
          f"rings={r41_sheep(G2)}")
