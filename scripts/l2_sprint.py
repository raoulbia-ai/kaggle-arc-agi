"""cd82 L2 breakthrough sprint (2026-09-06 mandate).

Phase A: drive the frozen agent (mode off) to L1 completion; deepcopy (env, agent)
         at the L2 entry frame -> a reproducible branch point.
Phase B: census the L2 board vs L1.
Phase C0: policy-continuation baseline — N branches with reseeded agent rng.
Phase C1: systematic single-key macros from the same state.

Every branch runs on ITS OWN deepcopy; the base state is never consumed.
Usage: python scripts/l2_sprint.py [seed] [phase...]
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

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 5
PHASES = sys.argv[2:] or ["A", "B", "C0", "C1"]
OUT = {}


def census(G):
    c, n = np.unique(G, return_counts=True)
    return {int(a): int(b) for a, b in zip(c, n)}


def drive(env, agent, fr, frames, max_steps, stop_level=None, log=lambda *a: None):
    """run the agent against env; returns (fr, steps, levels)."""
    for i in range(max_steps):
        st = str(fr.state)
        if "WIN" in st:
            break
        if "GAME_OVER" in st:
            fr = env.reset(); frames.append(fr); continue
        if stop_level is not None and fr.levels_completed >= stop_level:
            break
        a, d = agent.choose_action(frames, fr)
        fr = env.step(a, data=d)
        frames.append(fr)
    return fr, i, fr.levels_completed


# ---------------- Phase A: reach L2 entry, snapshot
arc = Arcade(operation_mode=OperationMode.OFFLINE)
env = arc.make("cd82", scorecard_id=arc.open_scorecard(tags=["l2sprint"]))
agent = LNX5Agent(seed=SEED)
agent.log = lambda *a: None
fr = env.reset(); frames = [fr]
agent.reset("cd82")
fr, steps, lv = drive(env, agent, fr, frames, 9000, stop_level=1)
assert lv >= 1, f"seed {SEED} did not reach L1 in 9000 steps"
BASE_ENV, BASE_AGENT = env, agent
BASE_FR, BASE_FRAMES = fr, frames
G2 = np.asarray(fr.frame[-1])
print(f"[A] L2 entry reached at step {steps} (seed {SEED}); snapshot taken")
OUT["entry_step"] = steps

if "B" in PHASES:
    print("[B] L2 board census:", census(G2))
    print("[B] available actions:", [int(getattr(a, 'value', a)) for a in fr.available_actions])
    OUT["census"] = census(G2)


def branch(n_steps, agent_seed=None, macro=None, keep_agent=True):
    """one experiment on fresh deepcopies; macro = list of action ids executed first."""
    e = copy.deepcopy(BASE_ENV)
    ag = copy.deepcopy(BASE_AGENT) if keep_agent else LNX5Agent(seed=agent_seed or 0)
    ag.log = lambda *a: None
    if not keep_agent:
        ag.reset("cd82")
    if agent_seed is not None:
        import random as _random
        ag.rng = _random.Random(agent_seed)
    f = BASE_FR
    fs = list(BASE_FRAMES)
    lv0 = f.levels_completed
    hist = []
    if macro:
        for aid in macro:
            act = GameAction.from_id(aid)
            f = e.step(act)
            fs.append(f)
            hist.append(aid)
            if "WIN" in str(f.state) or f.levels_completed > lv0:
                break
            if "GAME_OVER" in str(f.state):
                f = e.reset(); fs.append(f)
    if n_steps and f.levels_completed <= lv0 and "WIN" not in str(f.state):
        f, _, _ = drive(e, ag, f, fs, n_steps)
    G = np.asarray(f.frame[-1]) if f.frame else None
    return {"levels": f.levels_completed, "gained": f.levels_completed - lv0,
            "state": str(f.state), "census": census(G) if G is not None else None,
            "macro": macro, "agent_seed": agent_seed}


if "C0" in PHASES:
    print("[C0] policy-continuation baseline (12 branches x 1500 steps, reseeded rng):")
    wins = 0
    for i in range(12):
        r = branch(1500, agent_seed=100 + i)
        wins += r["gained"] > 0
        print(f"   branch {i}: +{r['gained']} levels ({r['state'].split('.')[-1]})")
    OUT["C0_wins"] = wins
    print(f"[C0] {wins}/12 branches completed L2 via the existing policy")

if "C1" in PHASES:
    print("[C1] single-key macros (key x reps), then 400 policy steps:")
    res = {}
    for k in (1, 2, 3, 4, 5):
        for reps in (3, 10, 30):
            r = branch(400, agent_seed=7, macro=[k] * reps)
            res[f"k{k}x{reps}"] = (r["gained"], r["state"].split(".")[-1])
    for kk, v in res.items():
        print(f"   {kk}: +{v[0]} {v[1]}")
    OUT["C1"] = {k: v[0] for k, v in res.items()}

json.dump(OUT, open(f"results/goal_probe/l2_sprint_s{SEED}.json", "w"), indent=1)
print("saved results/goal_probe/l2_sprint_s%d.json" % SEED)

if "C2" in PHASES:
    # deterministic replay of a winning C0 branch: full forensics
    ws = int(os.getenv("ARC_L2_WINSEED", "101"))
    e = copy.deepcopy(BASE_ENV)
    ag = copy.deepcopy(BASE_AGENT)
    ag.log = lambda *a: None
    import random as _random
    ag.rng = _random.Random(ws)
    t0 = len(ag.trace)
    f = BASE_FR; fs = list(BASE_FRAMES)
    lv0 = f.levels_completed
    acts = []
    for i in range(1500):
        st = str(f.state)
        if "WIN" in st or f.levels_completed > lv0:
            break
        if "GAME_OVER" in st:
            f = e.reset(); fs.append(f); acts.append(("RESET", None)); continue
        a, d = ag.choose_action(fs, f)
        f = e.step(a, data=d)
        fs.append(f)
        acts.append((int(getattr(a, "value", 0)), d))
    print(f"[C2] winning branch seed {ws}: L2 at branch-step {i}, +{f.levels_completed - lv0}")
    print("[C2] last 25 actions:", [(a, (d or {}).get('x'), (d or {}).get('y')) if d else a
                                    for a, d in acts[-25:]])
    print("[C2] agent trace tail (reasons):")
    for eent in ag.trace[t0:][-30:]:
        print("   ", {k: eent.get(k) for k in ("step", "phase", "reason", "level") if k in eent})
    if ag.lnx_levelups and ag.lnx_levelups[-1]["level"] == 2:
        print("[C2] L2 window:", json.dumps(ag.lnx_levelups[-1])[:600])

if "C3" in PHASES:
    # causal minimization of the winning branch: which ingredients matter?
    ws = int(os.getenv("ARC_L2_WINSEED", "101"))
    import random as _random
    e = copy.deepcopy(BASE_ENV); ag = copy.deepcopy(BASE_AGENT)
    ag.log = lambda *a: None; ag.rng = _random.Random(ws)
    f = BASE_FR; fs = list(BASE_FRAMES); lv0 = f.levels_completed
    acts = []          # (aid, data) actually executed, RESET as (0, None)
    while f.levels_completed <= lv0 and len(acts) < 1500:
        st = str(f.state)
        if "GAME_OVER" in st:
            f = e.reset(); fs.append(f); acts.append((0, None)); continue
        a, d = ag.choose_action(fs, f)
        f = e.step(a, data=d); fs.append(f)
        acts.append((int(getattr(a, "value", 0)), d))
    print(f"[C3] captured winning sequence: {len(acts)} actions")

    def replay(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        G_pre = None
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data({"x": d["x"], "y": d["y"]})
            G_pre = np.asarray(f2.frame[-1]) if f2.frame else G_pre
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb, e2, f2

    g, _, _ = replay(acts)
    print(f"[C3] full deterministic replay: +{g} (sanity)")
    last3 = acts[-3:]
    for name, seq in (("last3 only", last3), ("press5 only", acts[-1:]),
                      ("click(43,5)+5", acts[-2:]),
                      ("click(47,2)+5", [acts[-3], acts[-1]])):
        g, _, _ = replay(seq)
        print(f"[C3] {name}: +{g}")
    # prefix bisect with last3 appended
    for n in (0, 200, 400, 600, 800, 1000, 1100, len(acts) - 3):
        g, _, _ = replay(acts[:n] + last3)
        print(f"[C3] prefix {n} + last3: +{g}")
    # state forensics right before the final 3 actions
    _, e3, f3 = replay(acts[:-3] + [])
    G_pre3 = np.asarray(f3.frame[-1])
    print("[C3] census before last3:", census(G_pre3), "| at (47,2):", int(G_pre3[2, 47]),
          "| at (43,5):", int(G_pre3[5, 43]))
    print("[C3] census delta branch-start -> pre-last3:",
          {c: census(G_pre3).get(c, 0) - census(G2).get(c, 0)
           for c in set(census(G_pre3)) | set(census(G2))
           if census(G_pre3).get(c, 0) != census(G2).get(c, 0)})

if "C4" in PHASES:
    ws = int(os.getenv("ARC_L2_WINSEED", "101"))
    import random as _random
    e = copy.deepcopy(BASE_ENV); ag = copy.deepcopy(BASE_AGENT)
    ag.log = lambda *a: None; ag.rng = _random.Random(ws)
    f = BASE_FR; fs = list(BASE_FRAMES); lv0 = f.levels_completed
    acts = []
    while f.levels_completed <= lv0 and len(acts) < 1500:
        st = str(f.state)
        if "GAME_OVER" in st:
            f = e.reset(); fs.append(f); acts.append((0, None)); continue
        a, d = ag.choose_action(fs, f)
        f = e.step(a, data=d); fs.append(f)
        acts.append((int(getattr(a, "value", 0)), d))

    def replay(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data({"x": d["x"], "y": d["y"]})
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb, f2

    P = acts[:1182]
    c1, c2, c3 = acts[-3], acts[-2], acts[-1]
    for name, suf in (("nothing", []), ("press5", [c3]), ("clickB+5", [c2, c3]),
                      ("clickA+5", [c1, c3]), ("clickA only", [c1]), ("clickB only", [c2]),
                      ("clickA+B", [c1, c2]), ("last3", [c1, c2, c3]),
                      ("k1", [(1, None)]), ("k2", [(2, None)]), ("k4", [(4, None)])):
        g, _ = replay(P + suf)
        print(f"[C4] prefix1182 + {name}: +{g}")
    for n in (1120, 1140, 1160, 1170, 1176, 1180, 1182):
        g, _ = replay(acts[:n] + [c1, c2, c3])
        print(f"[C4] prefix {n} + last3: +{g}")
    # what happened 1100-1182
    _, fA = replay(acts[:1100] + [])
    _, fB = replay(acts[:1182] + [])
    GA = np.asarray(fA.frame[-1]); GB = np.asarray(fB.frame[-1])
    print("[C4] census 1100:", census(GA))
    print("[C4] census 1182:", census(GB))
    print("[C4] actions 1100-1182:", [a for a, d in acts[1100:1182]][:82])

if "C5" in PHASES:
    ws = int(os.getenv("ARC_L2_WINSEED", "101"))
    import random as _random
    e = copy.deepcopy(BASE_ENV); ag = copy.deepcopy(BASE_AGENT)
    ag.log = lambda *a: None; ag.rng = _random.Random(ws)
    f = BASE_FR; fs = list(BASE_FRAMES); lv0 = f.levels_completed
    acts = []
    while f.levels_completed <= lv0 and len(acts) < 1500:
        st = str(f.state)
        if "GAME_OVER" in st:
            f = e.reset(); fs.append(f); acts.append((0, None)); continue
        a, d = ag.choose_action(fs, f)
        f = e.step(a, data=d); fs.append(f)
        acts.append((int(getattr(a, "value", 0)), d))

    def replay(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data({"x": d["x"], "y": d["y"]})
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb, f2

    CA = acts[-3]; P5 = acts[-1]
    # H1 position test: from failing prefix 1176, try one move then clickA+5
    for mv in (1, 2, 3, 4):
        g, _ = replay(acts[:1176] + [(mv, None), CA, P5])
        print(f"[C5] prefix1176 + move{mv} + clickA+5: +{g}")
    for extra in range(1, 4):
        g, _ = replay(acts[:1176] + acts[1176:1176 + extra] + [CA, P5])
        print(f"[C5] prefix{1176 + extra} (own actions) + clickA+5: +{g}")
    # grid forensics: window around (47,2) and full-grid diffs between prefix states
    grids = {}
    for n in (1170, 1176, 1180, 1182):
        _, fx = replay(acts[:n] + [])
        grids[n] = np.asarray(fx.frame[-1])
        w = grids[n][0:8, 42:53]
        print(f"[C5] window rows0-7 cols42-52 at prefix {n}:")
        for row in w:
            print("      ", "".join(f"{v:2}" for v in row))
    for a, b in ((1170, 1176), (1176, 1182)):
        d = grids[a] != grids[b]
        ys, xs = np.where(d)
        print(f"[C5] diff {a}->{b}: {int(d.sum())} px at", list(zip(xs.tolist(), ys.tolist()))[:20])

if "C6" in PHASES:
    ws = int(os.getenv("ARC_L2_WINSEED", "101"))
    import random as _random
    e = copy.deepcopy(BASE_ENV); ag = copy.deepcopy(BASE_AGENT)
    ag.log = lambda *a: None; ag.rng = _random.Random(ws)
    f = BASE_FR; fs = list(BASE_FRAMES); lv0 = f.levels_completed
    acts = []
    while f.levels_completed <= lv0 and len(acts) < 1500:
        st = str(f.state)
        if "GAME_OVER" in st:
            f = e.reset(); fs.append(f); acts.append((0, None)); continue
        a, d = ag.choose_action(fs, f)
        f = e.step(a, data=d); fs.append(f)
        acts.append((int(getattr(a, "value", 0)), d))

    def replay(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data({"x": d["x"], "y": d["y"]})
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb, f2

    P = acts[:1182]; P5 = (5, None)
    def clk(x, y): return (6, {"x": x, "y": y})
    # mover location at the four prefixes (colour 2/15 cells in rows 28-44)
    for n in (1170, 1176, 1180, 1182):
        _, fx = replay(acts[:n])
        Gx = np.asarray(fx.frame[-1])
        m = np.isin(Gx[28:44], (2, 15))
        ys, xs = np.where(m)
        if len(ys):
            print(f"[C6] prefix {n}: mover(2/15) rows {ys.min()+28}-{ys.max()+28} cols {xs.min()}-{xs.max()}"
                  f" ({int(m.sum())} px)")
    # which click cells work at prefix 1182?
    tests = [("same box other edge (42,2)", clk(42, 2)), ("same box edge (44,6)", clk(44, 6)),
             ("box core 12 (44,4)", clk(44, 4)), ("colour-3 (50,1)", clk(50, 1)),
             ("orig clickA (47,2)", clk(47, 2))]
    for name, c in tests:
        g, _ = replay(P + [c, P5])
        print(f"[C6] 1182 + {name} +5: +{g}")
    # displace mover then clickA+5: which positions work?
    for pre in ((), (1,), (2,), (2, 2), (1, 1), (3,), (4,), (2, 1)):
        g, _ = replay(P + [(k, None) for k in pre] + [clk(47, 2), P5])
        print(f"[C6] 1182 + moves{pre} + clickA+5: +{g}")

if "C7" in PHASES:
    ws = int(os.getenv("ARC_L2_WINSEED", "101"))
    import random as _random
    e = copy.deepcopy(BASE_ENV); ag = copy.deepcopy(BASE_AGENT)
    ag.log = lambda *a: None; ag.rng = _random.Random(ws)
    f = BASE_FR; fs = list(BASE_FRAMES); lv0 = f.levels_completed
    acts = []
    while f.levels_completed <= lv0 and len(acts) < 1500:
        st = str(f.state)
        if "GAME_OVER" in st:
            f = e.reset(); fs.append(f); acts.append((0, None)); continue
        a, d = ag.choose_action(fs, f)
        f = e.step(a, data=d); fs.append(f)
        acts.append((int(getattr(a, "value", 0)), d))

    def replay(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data({"x": d["x"], "y": d["y"]})
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb, f2

    def cores_of(G):
        """one representative cell per colour-12 connected component (generic 'device core')."""
        m = (G == 12); seen = np.zeros_like(m); out = []
        ys, xs = np.where(m)
        for x0, y0 in zip(xs.tolist(), ys.tolist()):
            if seen[y0, x0]:
                continue
            stack = [(x0, y0)]; comp = []
            while stack:
                x, y = stack.pop()
                if seen[y, x]:
                    continue
                seen[y, x] = True; comp.append((x, y))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < m.shape[1] and 0 <= ny < m.shape[0] and m[ny, nx] and not seen[ny, nx]:
                            stack.append((nx, ny))
            out.append(comp[len(comp) // 2])
        return out

    def sweep(prefix, label):
        _, fx = replay(prefix)
        if not fx.frame:
            print(f"[C7] {label}: no frame"); return False
        Gx = np.asarray(fx.frame[-1])
        for facing in (None, 2, 4, 1, 3):
            for core in cores_of(Gx):
                seq = prefix + ([(facing, None)] if facing else []) + \
                      [(6, {"x": core[0], "y": core[1]}), (5, None)]
                g, _ = replay(seq)
                if g > 0:
                    print(f"[C7] {label}: WIN via facing={facing} core={core}")
                    return True
        print(f"[C7] {label}: no combo won")
        return False

    sweep(acts[:1182], "prefix1182 (control)")
    sweep([], "fresh L2 entry")
    sweep(acts[:600], "prefix600")
    sweep(acts[:1150], "prefix1150")
    # quota probe: entry + K raw wander moves (consume colour-0), then sweep
    import itertools
    wander = list(itertools.islice(itertools.cycle([(2, None), (4, None), (1, None), (3, None),
                                                    (2, None), (3, None), (4, None), (1, None)]), 80))
    sweep(wander, "entry + 80 wander moves")

if "C8" in PHASES:
    ws = int(os.getenv("ARC_L2_WINSEED", "101"))
    import random as _random
    e = copy.deepcopy(BASE_ENV); ag = copy.deepcopy(BASE_AGENT)
    ag.log = lambda *a: None; ag.rng = _random.Random(ws)
    f = BASE_FR; fs = list(BASE_FRAMES); lv0 = f.levels_completed
    acts = []
    while f.levels_completed <= lv0 and len(acts) < 1500:
        st = str(f.state)
        if "GAME_OVER" in st:
            f = e.reset(); fs.append(f); acts.append((0, None)); continue
        a, d = ag.choose_action(fs, f)
        f = e.step(a, data=d); fs.append(f)
        acts.append((int(getattr(a, "value", 0)), d))

    def replay(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data({"x": d["x"], "y": d["y"]})
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb, f2

    P = acts[:1182]
    _, fx = replay(P)
    Gx = np.asarray(fx.frame[-1])
    m = (Gx == 12); seen = np.zeros_like(m); cores = []
    ys, xs = np.where(m)
    for x0, y0 in zip(xs.tolist(), ys.tolist()):
        if seen[y0, x0]: continue
        stack = [(x0, y0)]; comp = []
        while stack:
            x, y = stack.pop()
            if seen[y, x]: continue
            seen[y, x] = True; comp.append((x, y))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < 64 and 0 <= ny < 64 and m[ny, nx] and not seen[ny, nx]:
                        stack.append((nx, ny))
        cores.append(comp[len(comp) // 2])
    print(f"[C8] {len(cores)} device cores:", cores)
    for core in cores:
        g, _ = replay(P + [(6, {"x": core[0], "y": core[1]}), (5, None)])
        print(f"[C8] 1182 + click core {core} +5: +{g}")
    for pre in ((2,)*3, (2,)*4, (4, 4), (4, 2), (2, 4), (3, 4), (1, 2), (4, 4, 4)):
        g, _ = replay(P + [(k, None) for k in pre] + [(6, {"x": 47, "y": 2}), (5, None)])
        print(f"[C8] 1182 + moves{pre} + boxA+5: +{g}")
    print("[C8] mover area rows 30-44 cols 24-50 at 1182:")
    for row in Gx[30:44, 24:50]:
        print("      ", "".join(f"{v:2}" for v in row))

if "C9" in PHASES:
    ws = int(os.getenv("ARC_L2_WINSEED", "101"))
    import random as _random
    e = copy.deepcopy(BASE_ENV); ag = copy.deepcopy(BASE_AGENT)
    ag.log = lambda *a: None; ag.rng = _random.Random(ws)
    f = BASE_FR; fs = list(BASE_FRAMES); lv0 = f.levels_completed
    acts = []
    while f.levels_completed <= lv0 and len(acts) < 1500:
        st = str(f.state)
        if "GAME_OVER" in st:
            f = e.reset(); fs.append(f); acts.append((0, None)); continue
        a, d = ag.choose_action(fs, f)
        f = e.step(a, data=d); fs.append(f)
        acts.append((int(getattr(a, "value", 0)), d))

    def replay(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data({"x": d["x"], "y": d["y"]})
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb, f2

    MAC = [(2, None), (6, {"x": 47, "y": 3}), (5, None)]
    results = {}
    for n in range(1148, 1184, 2):
        g, _ = replay(acts[:n] + MAC)
        results[n] = g
    print("[C9] enabling boundary:", results)
    lo = max(n for n, g in results.items() if g == 0 and any(results[m] for m in results if m > n))
    hi = min(n for n, g in results.items() if g > 0)
    _, fA = replay(acts[:lo]); _, fB = replay(acts[:hi])
    GA = np.asarray(fA.frame[-1]); GB = np.asarray(fB.frame[-1])
    print(f"[C9] boundary {lo}(fail) -> {hi}(win); actions between:", [a for a, d in acts[lo:hi]])
    print(f"[C9] census {lo}:", census(GA))
    print(f"[C9] census {hi}:", census(GB))
    d = GA != GB
    ys, xs = np.where(d)
    print(f"[C9] grid diff {int(d.sum())} px:", sorted(set(zip(xs.tolist(), ys.tolist())))[:30])
    for lbl, GG in (("fail", GA), ("win", GB)):
        print(f"[C9] {lbl} mover area rows 30-44 cols 24-50:")
        for row in GG[30:44, 24:50]:
            print("      ", "".join(f"{v:2}" for v in row))

if "C10" in PHASES:
    def replay(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data({"x": d["x"], "y": d["y"]})
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb, f2
    for key in (2, 4):
        for k in (1, 2, 3, 4, 5, 6, 8, 10, 12):
            g, _ = replay([(key, None)] * k + [(6, {"x": 47, "y": 3}), (5, None)])
            if g > 0:
                print(f"[C10] FRESH ENTRY WIN: fold key {key} x{k} + click(47,3) + press5")
                break
        else:
            print(f"[C10] key {key}: no k in 1..12 won")
            continue
        break
    else:
        pass
    # mixed folds
    for seq in ([2,2,4,4], [4,4,2,2], [2,4,2,4,2,4]):
        g, _ = replay([(k, None) for k in seq] + [(6, {"x": 47, "y": 3}), (5, None)])
        print(f"[C10] fresh + folds {seq} + click+5: +{g}")
    # and the other device with folds
    g, _ = replay([(2, None)] * 6 + [(6, {"x": 9, "y": 12}), (5, None)])
    print(f"[C10] fresh + 2x6 + other core (9,12) + 5: +{g}")

if "C11" in PHASES:
    ws = int(os.getenv("ARC_L2_WINSEED", "101"))
    import random as _random
    e = copy.deepcopy(BASE_ENV); ag = copy.deepcopy(BASE_AGENT)
    ag.log = lambda *a: None; ag.rng = _random.Random(ws)
    f = BASE_FR; fs = list(BASE_FRAMES); lv0 = f.levels_completed
    acts = []
    while f.levels_completed <= lv0 and len(acts) < 1500:
        st = str(f.state)
        if "GAME_OVER" in st:
            f = e.reset(); fs.append(f); acts.append((0, None)); continue
        a, d = ag.choose_action(fs, f)
        f = e.step(a, data=d); fs.append(f)
        acts.append((int(getattr(a, "value", 0)), d))
    def replay(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data({"x": d["x"], "y": d["y"]})
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb, f2
    ir = max(i for i, (a, d) in enumerate(acts) if a == 0)   # last death-reset index
    tail = acts[ir + 1:]
    print(f"[C11] last reset at {ir}; tail length {len(tail)}")
    g, _ = replay(tail)
    print(f"[C11] tail alone from FRESH entry: +{g}")
    moves_only = [(a, d) for a, d in tail if a in (1, 2, 3, 4)]
    g, _ = replay(moves_only + [(6, {"x": 47, "y": 3}), (5, None)])
    print(f"[C11] tail MOVES only + click(47,3)+5: +{g}")

if "SAVE" in PHASES:
    ws = int(os.getenv("ARC_L2_WINSEED", "101"))
    import random as _random
    e = copy.deepcopy(BASE_ENV); ag = copy.deepcopy(BASE_AGENT)
    ag.log = lambda *a: None; ag.rng = _random.Random(ws)
    f = BASE_FR; fs = list(BASE_FRAMES); lv0 = f.levels_completed
    acts = []
    while f.levels_completed <= lv0 and len(acts) < 1500:
        st = str(f.state)
        if "GAME_OVER" in st:
            f = e.reset(); fs.append(f); acts.append((0, None)); continue
        a, d = ag.choose_action(fs, f)
        f = e.step(a, data=d); fs.append(f)
        acts.append((int(getattr(a, "value", 0)), d))
    ir = max(i for i, (a, d) in enumerate(acts) if a == 0)
    json.dump(acts[ir + 1:], open("results/goal_probe/cd82_l2_recipe.json", "w"))
    print(f"[SAVE] recipe ({len(acts) - ir - 1} actions) saved")

if "C12" in PHASES:
    tail = [(a, d) for a, d in json.load(open("results/goal_probe/cd82_l2_recipe.json"))]
    e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
    for aid, d in tail:
        if aid == 0:
            f2 = e2.reset(); continue
        act = GameAction.from_id(aid)
        if aid == 6 and d:
            act.set_data({"x": d["x"], "y": d["y"]})
        f2 = e2.step(act, data=d)
        if f2.levels_completed > lvb or "WIN" in str(f2.state):
            break
    print(f"[C12] recipe replay on THIS seed's L2 entry: +{f2.levels_completed - lvb}")

if "C13" in PHASES:
    # growth-boundary sweep: which observable state feature gates the terminal suffix?
    tail = [(a, d) for a, d in json.load(open("results/goal_probe/cd82_l2_recipe.json"))]
    def replay13(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data({"x": d["x"], "y": d["y"]})
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb, f2
    SUF = [(2, None), (6, {"x": 47, "y": 3}), (5, None)]
    lead = tail[0]
    moves = [(a, d) for a, d in tail[1:] if a in (1, 2, 3, 4)]
    print(f"[C13] tail structure: lead={lead[0]}, {len(moves)} moves, "
          f"non-moves inside: {[a for a, d in tail[1:] if a not in (1, 2, 3, 4)]}")
    for name, seq in (("[lead]+moves+SUF", [lead] + moves + SUF),
                      ("moves+SUF (no lead)", moves + SUF),
                      ("[lead]+SUF only", [lead] + SUF)):
        g, _ = replay13(seq)
        print(f"[C13] {name}: +{g}")
    def feats(fx):
        G = np.asarray(fx.frame[-1])
        m = np.isin(G, (2, 15))
        best = 0
        seen = np.zeros_like(m)
        ys, xs = np.where(m)
        for x0, y0 in zip(xs.tolist(), ys.tolist()):
            if seen[y0, x0]:
                continue
            stack = [(x0, y0)]; seen[y0, x0] = True; n = 0
            while stack:
                cx, cy = stack.pop(); n += 1
                for nx in (cx - 1, cx, cx + 1):
                    for ny in (cy - 1, cy, cy + 1):
                        if 0 <= nx < 64 and 0 <= ny < 64 and m[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; stack.append((nx, ny))
            best = max(best, n)
        c = census(G)
        return {"c0": c.get(0, 0), "c15": c.get(15, 0), "c2": c.get(2, 0),
                "c4": c.get(4, 0), "avatar_max": best}
    print("[C13] growth prefix sweep ([lead]+moves[:k]+SUF):")
    for k in range(0, len(moves) + 1, 4):
        pre = [lead] + moves[:k]
        g, _ = replay13(pre + SUF)
        _, fx = replay13(pre)
        print(f"   k={k:3}: +{g} feats={feats(fx)}")

if "C14" in PHASES:
    tail = [(a, d) for a, d in json.load(open("results/goal_probe/cd82_l2_recipe.json"))]
    def replay14(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data({"x": d["x"], "y": d["y"]})
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb, f2
    SUF = [(2, None), (6, {"x": 47, "y": 3}), (5, None)]
    lead = tail[0]
    moves = [(a, d) for a, d in tail[1:] if a in (1, 2, 3, 4)]
    import itertools
    ext = moves + list(itertools.islice(itertools.cycle(moves[-8:]), 80))
    wins = []
    for k in range(0, 140, 2):
        g, _ = replay14([lead] + ext[:k] + SUF)
        wins.append((k, g))
    print("[C14] fine sweep:", "".join("W" if g else "." for k, g in wins),
          "(k=0..138 step 2)")
    kw = [k for k, g in wins if g]
    print("[C14] win ks:", kw)
    # locate the cycling element: diff a win state vs neighbouring fail state
    if kw:
        k_w = kw[0]
        k_f = k_w + 6 if not any(k == k_w + 6 for k in kw) else k_w + 10
        _, fw = replay14([lead] + ext[:k_w])
        _, ff = replay14([lead] + ext[:k_f])
        GW = np.asarray(fw.frame[-1]); GF = np.asarray(ff.frame[-1])
        d = GW != GF
        ys, xs = np.where(d)
        print(f"[C14] win k={k_w} vs fail k={k_f}: {int(d.sum())} px differ")
        # cluster the diff coarsely
        import collections
        cl = collections.Counter((x // 8, y // 8) for x, y in zip(xs.tolist(), ys.tolist()))
        print("[C14] diff blocks (8x8):", dict(cl))
        for (bx, by), n in cl.most_common(3):
            print(f"[C14] win block ({bx},{by}):")
            for row in GW[by*8:by*8+8, bx*8:bx*8+8]:
                print("      ", "".join(f"{v:2}" for v in row))
            print(f"[C14] fail block ({bx},{by}):")
            for row in GF[by*8:by*8+8, bx*8:bx*8+8]:
                print("      ", "".join(f"{v:2}" for v in row))

if "C15" in PHASES:
    tail = [(a, d) for a, d in json.load(open("results/goal_probe/cd82_l2_recipe.json"))]
    def replay15(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data({"x": d["x"], "y": d["y"]})
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb, f2
    lead = tail[0]
    moves = [(a, d) for a, d in tail[1:] if a in (1, 2, 3, 4)]
    W = moves[:60]
    A = (5, None); P = (2, None); CA = (6, {"x": 47, "y": 3}); CB = (6, {"x": 9, "y": 12})
    tests = [
        ("[5]+W+[2,CA,5]           (known good)", [A] + W + [P, CA, A]),
        ("[5,5]+W+[2,CA,5]         (double arm)", [A, A] + W + [P, CA, A]),
        ("W+[5,2,CA,5]             (arm late)", W + [A, P, CA, A]),
        ("[5]+W+[5,2,CA,5]         (re-arm)", [A] + W + [A, P, CA, A]),
        ("[5]+W+[2,CB,5]+[2,CA,5]  (failed combo first)", [A] + W + [P, CB, A, P, CA, A]),
        ("[5]+W+[2,CB,5,5,2,CA,5]  (arm between combos)", [A] + W + [P, CB, A, A, P, CA, A]),
    ]
    for name, seq in tests:
        g, _ = replay15(seq)
        print(f"[C15] {name}: +{g}")

if "C16" in PHASES:
    # arm longevity + death effects
    tail = [(a, d) for a, d in json.load(open("results/goal_probe/cd82_l2_recipe.json"))]
    def replay16(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        deaths = 0
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data({"x": d["x"], "y": d["y"]})
            f2 = e2.step(act, data=d)
            if "GAME_OVER" in str(f2.state):
                deaths += 1
                f2 = e2.reset()
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb, deaths
    lead = tail[0]
    moves = [(a, d) for a, d in tail[1:] if a in (1, 2, 3, 4)]
    import itertools
    def wander(n):
        return list(itertools.islice(itertools.cycle(moves), n))
    SUF = [(2, None), (6, {"x": 47, "y": 3}), (5, None)]
    for n in (60, 150, 300, 600):
        g, dth = replay16([lead] + wander(n) + SUF)
        print(f"[C16] arm + wander{n} + SUF: +{g} (deaths {dth})")
    g, dth = replay16([lead] + [(1, None)] * 3 + [(0, None)] + wander(60) + SUF)
    print(f"[C16] arm + death + wander60 + SUF: +{g} (deaths {dth})")
    g, dth = replay16([lead] + [(1, None)] * 3 + [(0, None)] + [lead] + wander(60) + SUF)
    print(f"[C16] arm + death + REARM + wander60 + SUF: +{g} (deaths {dth})")

if "C17" in PHASES:
    # which nav-target structure converts?  Simulate F69 exactly: arm -> greedy vec-nav to
    # structure S -> combo sweep.  Avatar located per step as the 2/15 component containing
    # colour-2 cells (the mover; the solid 15-rect has none).
    VEC = {2: (-1, 8), 1: (1, -8), 3: (-8, -1), 4: (8, 1)}
    def avatar_pos(G):
        m = np.isin(G, (2, 15))
        seen = np.zeros_like(m)
        best = None
        ys, xs = np.where(m)
        for x0, y0 in zip(xs.tolist(), ys.tolist()):
            if seen[y0, x0]:
                continue
            stack = [(x0, y0)]; seen[y0, x0] = True; cells = []
            has2 = False
            while stack:
                cx, cy = stack.pop(); cells.append((cx, cy))
                if G[cy, cx] == 2:
                    has2 = True
                for nx in (cx - 1, cx, cx + 1):
                    for ny in (cy - 1, cy, cy + 1):
                        if 0 <= nx < 64 and 0 <= ny < 64 and m[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; stack.append((nx, ny))
            if has2 and (best is None or len(cells) > len(best)):
                best = cells
        if not best:
            return None
        xs2 = [c[0] for c in best]; ys2 = [c[1] for c in best]
        return (sum(xs2) // len(xs2), sum(ys2) // len(ys2))

    def structures(G, bg):
        out = []
        for c in np.unique(G):
            if int(c) == int(bg):
                continue
            for x0, y0, x1, y1, n, _cells in _comp8_local(G, int(c)):
                if n >= 20:
                    out.append((n, int(c), ((x0 + x1) // 2, (y0 + y1) // 2)))
        return sorted(out, reverse=True)[:6]

    def _comp8_local(G, colour):
        m = (G == colour); seen = np.zeros_like(m); comps = []
        ys, xs = np.where(m)
        for x0, y0 in zip(xs.tolist(), ys.tolist()):
            if seen[y0, x0]:
                continue
            stack = [(x0, y0)]; seen[y0, x0] = True; cells = []
            while stack:
                cx, cy = stack.pop(); cells.append((cx, cy))
                for nx in (cx - 1, cx, cx + 1):
                    for ny in (cy - 1, cy, cy + 1):
                        if 0 <= nx < 64 and 0 <= ny < 64 and m[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; stack.append((nx, ny))
            xs2 = [q[0] for q in cells]; ys2 = [q[1] for q in cells]
            comps.append((min(xs2), min(ys2), max(xs2), max(ys2), len(cells), cells))
        return comps

    G0 = np.asarray(BASE_FR.frame[-1])
    bg0 = 5
    strs = structures(G0, bg0)
    print("[C17] structures (size, colour, centre):", [(n, c, ctr) for n, c, ctr in strs])
    cores12 = [(x, y) for n, c, (x, y) in strs if c == 12]

    def run_directed(T):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        def step(aid, d=None):
            nonlocal f2
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data(d)
            f2 = e2.step(act, data=d)
            if "GAME_OVER" in str(f2.state):
                f2 = e2.reset()
                step(5)                          # re-arm after death
            return f2.levels_completed > lvb or "WIN" in str(f2.state)
        if step(5):
            return 1
        for _ in range(30):
            G = np.asarray(f2.frame[-1])
            p = avatar_pos(G)
            if p is None:
                break
            if abs(p[0] - T[0]) + abs(p[1] - T[1]) <= 10:
                break
            ks = sorted(VEC, key=lambda k: abs(p[0] + VEC[k][0] - T[0]) + abs(p[1] + VEC[k][1] - T[1]))
            if step(ks[0]):
                return 1
        for pose in (2, 4):
            for core in (cores12 or [(47, 3), (9, 12)]):
                if step(pose):
                    return 1
                if step(6, {"x": core[0], "y": core[1]}):
                    return 1
                if step(5):
                    return 1
        return 0
    for n, c, ctr in strs:
        g = run_directed(ctr)
        print(f"[C17] target colour-{c} (size {n}) at {ctr}: +{g}")

if "C18" in PHASES:
    # live-pattern conversion-rate A/B: [arm, wander70(D), sweep] x 25 attempts, no reset,
    # for wander distributions D: uniform / recipe-cycle / safe-biased (down-right heavy).
    tail = [(a, d) for a, d in json.load(open("results/goal_probe/cd82_l2_recipe.json"))]
    rmoves = [a for a, d in tail[1:] if a in (1, 2, 3, 4)]
    import random as _r
    def attempt_run(dist, seed):
        rng = _r.Random(seed)
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        def step(aid, d=None):
            nonlocal f2
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data(d)
            f2 = e2.step(act, data=d)
            if "GAME_OVER" in str(f2.state):
                f2 = e2.reset(); step(5)
            return f2.levels_completed > lvb or "WIN" in str(f2.state)
        for att in range(25):
            if step(5):
                return att
            for j in range(70):
                if dist == "uniform":
                    k = rng.choice([1, 2, 3, 4])
                elif dist == "recipe":
                    k = rmoves[(att * 70 + j) % len(rmoves)]
                else:
                    k = rng.choice([2, 4, 2, 4, 1, 3])
                if step(k):
                    return att
            G = np.asarray(f2.frame[-1])
            m = (G == 12)
            cores = []
            ys, xs = np.where(m)
            if len(ys):
                cores = [(int(xs[0]), int(ys[0])), (int(xs[-1]), int(ys[-1]))]
            for pose in (2, 4):
                for core in cores:
                    if step(pose):
                        return att
                    if step(6, {"x": core[0], "y": core[1]}):
                        return att
                    if step(5):
                        return att
        return -1
    for dist in ("uniform", "recipe", "safe"):
        wins = [attempt_run(dist, 1000 + i) for i in range(6)]
        print(f"[C18] wander={dist}: wins at attempt {[w for w in wins]} "
              f"({sum(1 for w in wins if w >= 0)}/6 runs converted)")

if "C19" in PHASES:
    # progress-signal branch search for an UNSOLVED entry class: rank branches by anomalous
    # state events, not only level-ups.  Arms: policy continuation / attempt-style random+sweep.
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    c0 = census(G0)

    def run_branch(kind, seed, horizon=2000):
        e = copy.deepcopy(BASE_ENV); ag = copy.deepcopy(BASE_AGENT)
        ag.log = lambda *a: None
        rng = _r.Random(seed)
        ag.rng = _r.Random(seed)
        f = BASE_FR; fs = list(BASE_FRAMES); lv0 = f.levels_completed
        mins = {c: n for c, n in c0.items()}
        news = set(); big = 0; deaths = 0
        Gp = G0
        for i in range(horizon):
            st = str(f.state)
            if "WIN" in st or f.levels_completed > lv0:
                break
            if "GAME_OVER" in st:
                deaths += 1
                f = e.reset(); fs.append(f); continue
            if kind == "policy":
                a, d = ag.choose_action(fs, f)
            else:                                   # attempt-style: arm + random keys + rare sweeps
                if i % 90 == 0:
                    a, d = GameAction.from_id(5), None
                elif i % 90 > 80:
                    G = np.asarray(f.frame[-1])
                    m = (G == 12)
                    ys, xs = np.where(m)
                    if len(ys):
                        j = rng.randrange(len(ys))
                        a = GameAction.from_id(6); a.set_data({"x": int(xs[j]), "y": int(ys[j])})
                        d = {"x": int(xs[j]), "y": int(ys[j])}
                    else:
                        a, d = GameAction.from_id(rng.choice([1, 2, 3, 4])), None
                    if i % 90 == 89:
                        a, d = GameAction.from_id(5), None
                else:
                    a, d = GameAction.from_id(rng.choice([1, 2, 3, 4])), None
            f = e.step(a, data=d); fs.append(f)
            if not f.frame:
                continue
            G = np.asarray(f.frame[-1])
            if G.shape == Gp.shape:
                dpx = int((G != Gp).sum())
                if dpx > 150:
                    big += 1
            cc = census(G)
            for c, n in cc.items():
                if c not in c0:
                    news.add(int(c))
                mins[c] = min(mins.get(c, n), n)
            Gp = G
        gained = f.levels_completed - lv0
        elim = [c for c, n in mins.items() if n == 0 and c0.get(c, 0) > 0]
        return dict(kind=kind, seed=seed, gained=gained, deaths=deaths, big=big,
                    new_colours=sorted(news), eliminated=sorted(elim),
                    min4=mins.get(4), min0=mins.get(0), min12=mins.get(12))

    rows = []
    for k in ("policy", "attempt"):
        for s in range(24):
            r = run_branch(k, 300 + s)
            rows.append(r)
            if r["gained"] or r["eliminated"] or r["new_colours"]:
                print(f"[C19] {k} s{300 + s}: +{r['gained']} lvl, deaths {r['deaths']}, "
                      f"big {r['big']}, elim {r['eliminated']}, new {r['new_colours']}, "
                      f"min0/4/12 {r['min0']}/{r['min4']}/{r['min12']}")
    import collections as _c
    print("[C19] summary: wins", sum(1 for r in rows if r["gained"]),
          "| any-elim", sum(1 for r in rows if r["eliminated"]),
          "| any-new-colour", sum(1 for r in rows if r["new_colours"]))
    print("[C19] min colour-0 reached:", min(r["min0"] for r in rows if r["min0"] is not None),
          "| min colour-4:", min(r["min4"] for r in rows if r["min4"] is not None))
    json.dump(rows, open("results/goal_probe/c19_seed1class.json", "w"))

if "C20" in PHASES:
    # dissect a C19 winner: capture the exact winning action stream, then minimise
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    ws = int(os.getenv("ARC_C20_SEED", "300"))

    def cap(seed, horizon=2000):
        e = copy.deepcopy(BASE_ENV)
        rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        acts = []
        for i in range(horizon):
            st = str(f.state)
            if "WIN" in st or f.levels_completed > lv0:
                break
            if "GAME_OVER" in st:
                f = e.reset(); acts.append((0, None)); continue
            if i % 90 == 0:
                a, d = 5, None
            elif i % 90 > 80:
                G = np.asarray(f.frame[-1])
                m = (G == 12)
                ys, xs = np.where(m)
                if len(ys):
                    j = rng.randrange(len(ys))
                    a, d = 6, {"x": int(xs[j]), "y": int(ys[j])}
                else:
                    a, d = rng.choice([1, 2, 3, 4]), None
                if i % 90 == 89:
                    a, d = 5, None
            else:
                a, d = rng.choice([1, 2, 3, 4]), None
            act = GameAction.from_id(a)
            if a == 6:
                act.set_data(d)
            f = e.step(act, data=d)
            acts.append((a, d))
        return acts, f.levels_completed - lv0

    acts, g = cap(ws)
    print(f"[C20] winner {ws}: +{g} in {len(acts)} actions")
    print("[C20] last 15:", [(a, (d or {}).get('x'), (d or {}).get('y')) if d else a
                             for a, d in acts[-15:]])

    def replay(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data(d)
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb

    print(f"[C20] full replay sanity: +{replay(acts)}")
    n = len(acts)
    for k in (n - 5, n - 10, n - 15, n - 20, n // 2, 0):
        if k < 0:
            continue
        print(f"[C20] suffix from {k} alone: +{replay(acts[k:])}")
    for k in (20, 50, 80, 95, 110, 140, 170):
        if k < n:
            print(f"[C20] prefix {k} + last10: +{replay(acts[:k] + acts[-10:])}")

if "C21" in PHASES:
    import random as _r
    ws = int(os.getenv("ARC_C20_SEED", "300"))
    # recapture winner actions (deterministic)
    def cap(seed, horizon=2000):
        e = copy.deepcopy(BASE_ENV)
        rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        acts = []
        for i in range(horizon):
            st = str(f.state)
            if "WIN" in st or f.levels_completed > lv0:
                break
            if "GAME_OVER" in st:
                f = e.reset(); acts.append((0, None)); continue
            if i % 90 == 0:
                a, d = 5, None
            elif i % 90 > 80:
                G = np.asarray(f.frame[-1])
                m = (G == 12)
                ys, xs = np.where(m)
                if len(ys):
                    j = rng.randrange(len(ys))
                    a, d = 6, {"x": int(xs[j]), "y": int(ys[j])}
                else:
                    a, d = rng.choice([1, 2, 3, 4]), None
                if i % 90 == 89:
                    a, d = 5, None
            else:
                a, d = rng.choice([1, 2, 3, 4]), None
            act = GameAction.from_id(a)
            if a == 6:
                act.set_data(d)
            f = e.step(act, data=d)
            acts.append((a, d))
        return acts
    acts = cap(ws)
    P = acts[:80]
    clicks = [(a, d) for a, d in acts[80:] if a == 6]
    upper = [(a, d) for a, d in clicks if d["y"] < 20]
    lower = [(a, d) for a, d in clicks if d["y"] >= 20]
    print(f"[C21] winner clicks: {len(clicks)} ({len(upper)} upper cluster, {len(lower)} lower)")

    def replay(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data(d)
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb
    F5 = (5, None)
    tests = [("all8+5", clicks + [F5]),
             ("upper only+5", upper + [F5]),
             ("lower only+5", lower + [F5]),
             ("first upper + first lower + 5", upper[:1] + lower[:1] + [F5]),
             ("first upper only+5", upper[:1] + [F5]),
             ("first lower only+5", lower[:1] + [F5]),
             ("5 alone", [F5])]
    for name, suf in tests:
        print(f"[C21] prefix80 + {name}: +{replay(P + suf)}")
    # position-independence: click centre cells of each 12-component instead of winner cells
    _, f80 = None, None
    e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR
    for aid, d in P:
        act = GameAction.from_id(aid)
        if aid == 6 and d:
            act.set_data(d)
        f2 = e2.step(act, data=d)
    G80 = np.asarray(f2.frame[-1])
    m = (G80 == 12); seen = np.zeros_like(m); comps = []
    ys, xs = np.where(m)
    for x0, y0 in zip(xs.tolist(), ys.tolist()):
        if seen[y0, x0]:
            continue
        stack = [(x0, y0)]; seen[y0, x0] = True; cells = []
        while stack:
            cx, cy = stack.pop(); cells.append((cx, cy))
            for nx in (cx - 1, cx, cx + 1):
                for ny in (cy - 1, cy, cy + 1):
                    if 0 <= nx < 64 and 0 <= ny < 64 and m[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; stack.append((nx, ny))
        comps.append(cells[len(cells) // 2])
    print(f"[C21] colour-12 components at prefix80: {len(comps)} -> {comps}")
    gen = [(6, {"x": x, "y": y}) for x, y in comps] + [F5]
    print(f"[C21] prefix80 + one-click-per-component + 5: +{replay(P + gen)}")

if "C22" in PHASES:
    import random as _r
    ws = int(os.getenv("ARC_C20_SEED", "300"))
    def cap(seed, horizon=2000):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed; acts = []
        for i in range(horizon):
            st = str(f.state)
            if "WIN" in st or f.levels_completed > lv0:
                break
            if "GAME_OVER" in st:
                f = e.reset(); acts.append((0, None)); continue
            if i % 90 == 0:
                a, d = 5, None
            elif i % 90 > 80:
                G = np.asarray(f.frame[-1]); m = (G == 12)
                ys, xs = np.where(m)
                if len(ys):
                    j = rng.randrange(len(ys)); a, d = 6, {"x": int(xs[j]), "y": int(ys[j])}
                else:
                    a, d = rng.choice([1, 2, 3, 4]), None
                if i % 90 == 89:
                    a, d = 5, None
            else:
                a, d = rng.choice([1, 2, 3, 4]), None
            act = GameAction.from_id(a)
            if a == 6:
                act.set_data(d)
            f = e.step(act, data=d); acts.append((a, d))
        return acts
    acts = cap(ws)
    print("[C22] acts[78:82] =", [(a, (d or {}).get('x')) if d else a for a, d in acts[78:82]])
    def replay(seq):
        e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR; lvb = f2.levels_completed
        for aid, d in seq:
            if aid == 0:
                f2 = e2.reset(); continue
            act = GameAction.from_id(aid)
            if aid == 6 and d:
                act.set_data(d)
            f2 = e2.step(act, data=d)
            if f2.levels_completed > lvb or "WIN" in str(f2.state):
                break
        return f2.levels_completed - lvb
    F5 = (5, None)
    clicks = [(a, d) for a, d in acts[81:] if a == 6]
    P81 = acts[:81]
    print(f"[C22] prefix81 + clicks+5: +{replay(P81 + clicks + [F5])}")
    for k in (1, 2, 3, 4):
        print(f"[C22] prefix80 + move{k} + clicks+5: +{replay(acts[:80] + [(k, None)] + clicks + [F5])}")
    # generalised: pose-move + one click per 12-component + 5
    e2 = copy.deepcopy(BASE_ENV); f2 = BASE_FR
    for aid, d in P81:
        act = GameAction.from_id(aid)
        if aid == 6 and d:
            act.set_data(d)
        f2 = e2.step(act, data=d)
    G81 = np.asarray(f2.frame[-1]); m = (G81 == 12); seen = np.zeros_like(m); comps = []
    ys, xs = np.where(m)
    for x0, y0 in zip(xs.tolist(), ys.tolist()):
        if seen[y0, x0]:
            continue
        stack = [(x0, y0)]; seen[y0, x0] = True; cells = []
        while stack:
            cx, cy = stack.pop(); cells.append((cx, cy))
            for nx in (cx - 1, cx, cx + 1):
                for ny in (cy - 1, cy, cy + 1):
                    if 0 <= nx < 64 and 0 <= ny < 64 and m[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; stack.append((nx, ny))
        comps.append(cells[len(cells) // 2])
    for sub in ([comps[0]], [comps[-1]], comps):
        gen = [(6, {"x": x, "y": y}) for x, y in sub] + [F5]
        print(f"[C22] prefix81 + clicks{sub} + 5: +{replay(P81 + gen)}")

if "C23" in PHASES:
    # A0-true research: which ACTION CLASS induces first appearance of the blinking device?
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    entry12 = {(x, y) for y, x in zip(*np.where(G0 == 12))}

    def run_prog(prog, seed, horizon=600):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        ag = copy.deepcopy(BASE_AGENT); ag.log = lambda *a: None; ag.rng = _r.Random(seed)
        f = BASE_FR; fs = list(BASE_FRAMES); lv0 = f.levels_completed
        first = None
        for i in range(horizon):
            st = str(f.state)
            if "WIN" in st or f.levels_completed > lv0:
                break
            if "GAME_OVER" in st:
                f = e.reset(); fs.append(f); continue
            if prog == "policy":
                a, d = ag.choose_action(fs, f)
            elif prog == "moves":
                a, d = GameAction.from_id(rng.choice([1, 2, 3, 4])), None
            elif prog == "arm0+moves":
                a, d = (GameAction.from_id(5), None) if i == 0 else \
                       (GameAction.from_id(rng.choice([1, 2, 3, 4])), None)
            elif prog == "arm90+moves":
                a, d = (GameAction.from_id(5), None) if i % 90 == 0 else \
                       (GameAction.from_id(rng.choice([1, 2, 3, 4])), None)
            elif prog == "moves+12clicks":
                if i % 40 == 39 and entry12:
                    x, y = sorted(entry12)[rng.randrange(len(entry12))]
                    a = GameAction.from_id(6); a.set_data({"x": x, "y": y}); d = {"x": x, "y": y}
                else:
                    a, d = GameAction.from_id(rng.choice([1, 2, 3, 4])), None
            else:  # full: arm90 + moves + 12-clicks + 5
                if i % 90 == 0:
                    a, d = GameAction.from_id(5), None
                elif i % 90 > 80:
                    G = np.asarray(f.frame[-1]); m = (G == 12)
                    ys, xs = np.where(m)
                    if len(ys):
                        j = rng.randrange(len(ys))
                        a = GameAction.from_id(6); a.set_data({"x": int(xs[j]), "y": int(ys[j])})
                        d = {"x": int(xs[j]), "y": int(ys[j])}
                    else:
                        a, d = GameAction.from_id(rng.choice([1, 2, 3, 4])), None
                    if i % 90 == 89:
                        a, d = GameAction.from_id(5), None
                else:
                    a, d = GameAction.from_id(rng.choice([1, 2, 3, 4])), None
            f = e.step(a, data=d); fs.append(f)
            if f.frame and first is None:
                G = np.asarray(f.frame[-1])
                if {(x, y) for y, x in zip(*np.where(G == 12))} - entry12:
                    first = i
        return first, f.levels_completed - lv0

    for prog in ("policy", "moves", "arm0+moves", "arm90+moves", "moves+12clicks", "full"):
        res = [run_prog(prog, 500 + k) for k in range(3)]
        print(f"[C23] {prog:16}: first-blink {[r[0] for r in res]} levels {[r[1] for r in res]}")

if "C24" in PHASES:
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    entry12 = sorted({(x, y) for y, x in zip(*np.where(G0 == 12))})
    other = sorted({(x, y) for y, x in zip(*np.where(G0 == 15))})[:40]

    def run_v(variant, seed, horizon=400):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        first = None
        for i in range(horizon):
            st = str(f.state)
            if "WIN" in st or f.levels_completed > lv0:
                break
            if "GAME_OVER" in st:
                f = e.reset(); continue
            a = d = None
            if variant == "click12+5":               # click entry-12 then 5, every 12 steps
                if i % 12 == 10 and entry12:
                    x, y = entry12[rng.randrange(len(entry12))]
                    a = GameAction.from_id(6); a.set_data({"x": x, "y": y}); d = {"x": x, "y": y}
                elif i % 12 == 11:
                    a = GameAction.from_id(5)
            elif variant == "click12only":           # dense clicks, never 5
                if i % 6 == 5 and entry12:
                    x, y = entry12[rng.randrange(len(entry12))]
                    a = GameAction.from_id(6); a.set_data({"x": x, "y": y}); d = {"x": x, "y": y}
            elif variant == "5only":                 # dense 5s, no clicks
                if i % 6 == 5:
                    a = GameAction.from_id(5)
            elif variant == "click15+5":             # control: click non-device structure + 5
                if i % 12 == 10 and other:
                    x, y = other[rng.randrange(len(other))]
                    a = GameAction.from_id(6); a.set_data({"x": x, "y": y}); d = {"x": x, "y": y}
                elif i % 12 == 11:
                    a = GameAction.from_id(5)
            if a is None:
                a, d = GameAction.from_id(rng.choice([1, 2, 3, 4])), None
            f = e.step(a, data=d)
            if f.frame and first is None:
                G = np.asarray(f.frame[-1])
                if {(x, y) for y, x in zip(*np.where(G == 12))} - set(entry12):
                    first = i
        return first

    for v in ("click12+5", "click12only", "5only", "click15+5"):
        res = [run_v(v, 600 + k) for k in range(4)]
        print(f"[C24] {v:12}: first-blink {res}")

if "C25" in PHASES:
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    entry12 = sorted({(x, y) for y, x in zip(*np.where(G0 == 12))})
    print(f"[C25] entry-12 cells: {len(entry12)}; bbox x {min(c[0] for c in entry12)}-{max(c[0] for c in entry12)}")

    def induce_then(seed, conv_mode):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        f = e.step(GameAction.from_id(5))          # ARM early (C15/C22 requirement)
        induced = None
        for i in range(400):
            st = str(f.state)
            if "GAME_OVER" in st:
                f = e.reset(); continue
            if f.levels_completed > lv0:
                return "early-level", None
            if i % 6 == 5:
                x, y = entry12[rng.randrange(len(entry12))]
                a = GameAction.from_id(6); a.set_data({"x": x, "y": y}); d = {"x": x, "y": y}
            else:
                a, d = GameAction.from_id(rng.choice([1, 2, 3, 4])), None
            f = e.step(a, data=d)
            if f.frame:
                G = np.asarray(f.frame[-1])
                new = {(x, y) for y, x in zip(*np.where(G == 12))} - set(entry12)
                if new:
                    induced = sorted(new)
                    break
        if induced is None:
            return "no-induction", None
        loc = f"n={len(induced)} bbox x {min(c[0] for c in induced)}-{max(c[0] for c in induced)} y {min(c[1] for c in induced)}-{max(c[1] for c in induced)}"
        # conversion attempt
        for pose in (2, 4, 1, 3):
            fa = GameAction.from_id(pose); f = e.step(fa)
            if "GAME_OVER" in str(f.state):
                f = e.reset()
            targets = induced if conv_mode == "induced" else entry12
            for x, y in targets[:6]:
                a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
                f = e.step(a, data={"x": x, "y": y})
                if "GAME_OVER" in str(f.state):
                    f = e.reset(); continue
                f = e.step(GameAction.from_id(5))
                if f.levels_completed > lv0 or "WIN" in str(f.state):
                    return f"CONVERTED pose{pose}", loc
                if "GAME_OVER" in str(f.state):
                    f = e.reset()
        return "no-conversion", loc

    for mode in ("induced", "entry"):
        for k in range(4):
            res, loc = induce_then(700 + k, mode)
            print(f"[C25] click-{mode} run {k}: {res} | induced {loc}")

if "C26" in PHASES:
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    entry12 = sorted({(x, y) for y, x in zip(*np.where(G0 == 12))})

    def cycle(e, f, rng, lv0):
        """one armed induce+convert cycle on env e from frame f; returns (converted, f, spawn_bbox)."""
        f = e.step(GameAction.from_id(5))
        induced = None
        for i in range(200):
            if "GAME_OVER" in str(f.state):
                f = e.reset(); f = e.step(GameAction.from_id(5))
            if f.levels_completed > lv0:
                return True, f, "early"
            if i % 6 == 5:
                x, y = entry12[rng.randrange(len(entry12))]
                a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
                f = e.step(a, data={"x": x, "y": y})
            else:
                f = e.step(GameAction.from_id(rng.choice([1, 2, 3, 4])))
            if f.frame:
                G = np.asarray(f.frame[-1])
                new = {(x, y) for y, x in zip(*np.where(G == 12))} - set(entry12)
                if len(new) >= 20:
                    induced = sorted(new)
                    break
        if induced is None:
            return False, f, "no-spawn"
        bbox = f"x{min(c[0] for c in induced)}-{max(c[0] for c in induced)}"
        f = e.step(GameAction.from_id(2))
        for x, y in induced[:4]:
            a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
            f = e.step(a, data={"x": x, "y": y})
            if "GAME_OVER" in str(f.state):
                f = e.reset(); continue
            f = e.step(GameAction.from_id(5))
            if f.levels_completed > lv0 or "WIN" in str(f.state):
                return True, f, bbox
            if "GAME_OVER" in str(f.state):
                f = e.reset()
        return False, f, bbox

    # (a) same-life repeated cycles: does the object respawn/relocate without reset?
    for k in range(4):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(800 + k)
        f = BASE_FR; lv0 = f.levels_completed
        outs = []
        for c in range(4):
            ok, f, bbox = cycle(e, f, rng, lv0)
            outs.append((ok, bbox))
            if ok:
                break
        print(f"[C26a] run {k} same-life cycles: {outs}")
    # (b) reset-reroll cycles: voluntary RESET between cycles
    for k in range(4):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(900 + k)
        f = BASE_FR; lv0 = f.levels_completed
        outs = []
        for c in range(4):
            ok, f, bbox = cycle(e, f, rng, lv0)
            outs.append((ok, bbox))
            if ok:
                break
            f = e.reset()                       # reroll the level
        print(f"[C26b] run {k} reset-reroll cycles: {outs}")

if "C27" in PHASES:
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    entry12 = sorted({(x, y) for y, x in zip(*np.where(G0 == 12))})

    def cyc(seed, variant):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        if variant != "noarm":
            f = e.step(GameAction.from_id(5))
        induced = None
        for i in range(200):
            if "GAME_OVER" in str(f.state):
                f = e.reset()
                if variant != "noarm":
                    f = e.step(GameAction.from_id(5))
            if f.levels_completed > lv0:
                return "early"
            if i % 6 == 5:
                x, y = entry12[rng.randrange(len(entry12))]
                a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
                f = e.step(a, data={"x": x, "y": y})
            else:
                f = e.step(GameAction.from_id(rng.choice([1, 2, 3, 4])))
            if f.frame:
                G = np.asarray(f.frame[-1])
                new = {(x, y) for y, x in zip(*np.where(G == 12))} - set(entry12)
                if len(new) >= 20:
                    induced = sorted(new)
                    break
        if induced is None:
            return "no-spawn"
        if variant != "nopose":
            f = e.step(GameAction.from_id(2))
        if variant == "no-click":
            for _ in range(4):
                f = e.step(GameAction.from_id(5))
                if f.levels_completed > lv0 or "WIN" in str(f.state):
                    return "CONVERTED"
                if "GAME_OVER" in str(f.state):
                    f = e.reset()
        else:
            for x, y in induced[:4]:
                a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
                f = e.step(a, data={"x": x, "y": y})
                if "GAME_OVER" in str(f.state):
                    f = e.reset(); continue
                f = e.step(GameAction.from_id(5))
                if f.levels_completed > lv0 or "WIN" in str(f.state):
                    return "CONVERTED"
                if "GAME_OVER" in str(f.state):
                    f = e.reset()
        return "fail"

    for variant in ("full", "no-click", "nopose", "noarm"):
        res = [cyc(1000 + k, variant) for k in range(6)]
        print(f"[C27] {variant:9}: {res} ({sum(1 for r in res if r == 'CONVERTED')}/6)")

if "C28" in PHASES:
    from arc_action_economy.goal_agent import _components8
    # Stage 1 (stop-D mandate): observational separation.  Full recipe UNCHANGED; record
    # avatar position/state at wander-end, spawn, commit.  Pre-registered comparison:
    # avatar inside-or-adjacent (cheb<=4) to the TEMPLATE (largest colour-15 component
    # bbox) at commit separates converters from failures across banks.
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    entry12 = sorted({(x, y) for y, x in zip(*np.where(G0 == 12))})

    def avatar(G):
        m = np.isin(G, (2, 15)); seen = np.zeros_like(m); best = None
        ys, xs = np.where(m)
        for x0, y0 in zip(xs.tolist(), ys.tolist()):
            if seen[y0, x0]:
                continue
            stack = [(x0, y0)]; seen[y0, x0] = True; cells = []; has2 = False
            while stack:
                cx, cy = stack.pop(); cells.append((cx, cy))
                if G[cy, cx] == 2:
                    has2 = True
                for nx in (cx - 1, cx, cx + 1):
                    for ny in (cy - 1, cy, cy + 1):
                        if 0 <= nx < 64 and 0 <= ny < 64 and m[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; stack.append((nx, ny))
            if has2 and (best is None or len(cells) > len(best)):
                best = cells
        if not best:
            return None
        return (sum(c[0] for c in best) // len(best), sum(c[1] for c in best) // len(best))

    def template_bbox(G):
        best = None
        for _x0, _y0, _x1, _y1, n, cells in _components8(G, 15):
            pure = [c for c in cells if True]
            if best is None or n > best[0]:
                best = (n, (_x0, _y0, _x1, _y1))
        return best[1] if best else None

    def dist_to_bbox(p, bb):
        if p is None or bb is None:
            return None
        x, y = p; x0, y0, x1, y1 = bb
        dx = max(x0 - x, 0, x - x1); dy = max(y0 - y, 0, y - y1)
        return max(dx, dy)

    def cyc28(seed):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        rec = {"seed": seed}
        f = e.step(GameAction.from_id(5)); t_arm = 0
        induced = None; t_sp = None
        for i in range(200):
            if "GAME_OVER" in str(f.state):
                f = e.reset(); f = e.step(GameAction.from_id(5)); t_arm = i
            if f.levels_completed > lv0:
                rec["out"] = "early"; return rec
            if i % 6 == 5:
                x, y = entry12[rng.randrange(len(entry12))]
                a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
                f = e.step(a, data={"x": x, "y": y})
            else:
                f = e.step(GameAction.from_id(rng.choice([1, 2, 3, 4])))
            if f.frame:
                G = np.asarray(f.frame[-1])
                new = {(x, y) for y, x in zip(*np.where(G == 12))} - set(entry12)
                if len(new) >= 20:
                    induced = sorted(new); t_sp = i
                    break
        if induced is None:
            rec["out"] = "no-spawn"; return rec
        G = np.asarray(f.frame[-1])
        bb = template_bbox(G)
        rec["spawn_bbox"] = f"x{min(c[0] for c in induced)}-{max(c[0] for c in induced)}"
        rec["av_wander_end"] = avatar(G)
        rec["d_wander"] = dist_to_bbox(rec["av_wander_end"], bb)
        f = e.step(GameAction.from_id(2))
        conv = False
        for j, (x, y) in enumerate(induced[:4]):
            a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
            f = e.step(a, data={"x": x, "y": y})
            if "GAME_OVER" in str(f.state):
                f = e.reset(); continue
            if f.frame:
                Gc = np.asarray(f.frame[-1])
                if j == 0:
                    rec["av_commit"] = avatar(Gc)
                    rec["d_commit"] = dist_to_bbox(rec["av_commit"], template_bbox(Gc))
                    rec["in_region"] = rec["d_commit"] is not None and rec["d_commit"] <= 4
                    rec["obj_age"] = None if t_sp is None else 0
                    rec["t_arm_to_commit"] = None if t_sp is None else t_sp - t_arm
            f = e.step(GameAction.from_id(5))
            if f.levels_completed > lv0 or "WIN" in str(f.state):
                conv = True; break
            if "GAME_OVER" in str(f.state):
                f = e.reset()
        rec["out"] = "CONV" if conv else "fail"
        return rec

    rows = []
    for bank in (700, 800, 900, 1000):
        for k in range(5):
            r = cyc28(bank + k)
            rows.append(r)
            print(f"[C28] {r.get('seed')}: {r.get('out'):8} spawn={r.get('spawn_bbox')} "
                  f"av_commit={r.get('av_commit')} d_commit={r.get('d_commit')} "
                  f"in_region={r.get('in_region')}")
    conv_d = [r["d_commit"] for r in rows if r.get("out") == "CONV" and r.get("d_commit") is not None]
    fail_d = [r["d_commit"] for r in rows if r.get("out") == "fail" and r.get("d_commit") is not None]
    print(f"[C28] PRE-REGISTERED TEST: d_commit converters {conv_d} vs failures {fail_d}")
    json.dump(rows, open("results/goal_probe/c28_avatar.json", "w"), indent=1)

if "C29" in PHASES:
    # Stage 2 paired intervention: same rng cycle to post-spawn, then A natural commit /
    # B nav avatar to the (42,49) commit location (last move key 2) / C nav away.
    import random as _r
    from arc_action_economy.goal_agent import _components8
    G0 = np.asarray(BASE_FR.frame[-1])
    entry12 = sorted({(x, y) for y, x in zip(*np.where(G0 == 12))})
    VEC = {2: (-1, 8), 1: (1, -8), 3: (-8, -1), 4: (8, 1)}

    def avatar(G):
        m = np.isin(G, (2, 15)); seen = np.zeros_like(m); best = None
        ys, xs = np.where(m)
        for x0, y0 in zip(xs.tolist(), ys.tolist()):
            if seen[y0, x0]:
                continue
            stack = [(x0, y0)]; seen[y0, x0] = True; cells = []; has2 = False
            while stack:
                cx, cy = stack.pop(); cells.append((cx, cy))
                if G[cy, cx] == 2:
                    has2 = True
                for nx in (cx - 1, cx, cx + 1):
                    for ny in (cy - 1, cy, cy + 1):
                        if 0 <= nx < 64 and 0 <= ny < 64 and m[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; stack.append((nx, ny))
            if has2 and (best is None or len(cells) > len(best)):
                best = cells
        if not best:
            return None
        return (sum(c[0] for c in best) // len(best), sum(c[1] for c in best) // len(best))

    def to_spawn(seed):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        f = e.step(GameAction.from_id(5))
        for i in range(200):
            if "GAME_OVER" in str(f.state):
                f = e.reset(); f = e.step(GameAction.from_id(5))
            if f.levels_completed > lv0:
                return None
            if i % 6 == 5:
                x, y = entry12[rng.randrange(len(entry12))]
                a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
                f = e.step(a, data={"x": x, "y": y})
            else:
                f = e.step(GameAction.from_id(rng.choice([1, 2, 3, 4])))
            if f.frame:
                G = np.asarray(f.frame[-1])
                new = {(x, y) for y, x in zip(*np.where(G == 12))} - set(entry12)
                if len(new) >= 20:
                    return e, f, sorted(new), lv0
        return None

    def commit(e, f, induced, lv0):
        f = e.step(GameAction.from_id(2))
        for x, y in induced[:4]:
            a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
            f = e.step(a, data={"x": x, "y": y})
            if "GAME_OVER" in str(f.state):
                f = e.reset(); continue
            f = e.step(GameAction.from_id(5))
            if f.levels_completed > lv0 or "WIN" in str(f.state):
                return True, f
            if "GAME_OVER" in str(f.state):
                f = e.reset()
        return False, f

    def nav(e, f, target, lv0):
        for _ in range(14):
            if not f.frame:
                break
            G = np.asarray(f.frame[-1])
            p = avatar(G)
            if p is None:
                break
            if max(abs(p[0] - target[0]), abs(p[1] - target[1])) <= 2:
                break
            ks = sorted(VEC, key=lambda k: abs(p[0] + VEC[k][0] - target[0])
                        + abs(p[1] + VEC[k][1] - target[1]))
            f = e.step(GameAction.from_id(ks[0]))
            if "GAME_OVER" in str(f.state):
                f = e.reset()
            if f.levels_completed > lv0:
                return f, True
        return f, False

    for seed in (700, 701, 704, 800, 802, 804, 1000, 1001, 1002, 1003):
        base = to_spawn(seed)
        if base is None:
            print(f"[C29] {seed}: no spawn"); continue
        res = {}
        _cx = sum(c[0] for c in base[2]) // len(base[2])
        _cy = sum(c[1] for c in base[2]) // len(base[2])
        for arm_name, tgt in (("B-abs", (42, 49)), ("Bc-centroid", (_cx, _cy)),
                              ("Bd-below", (_cx, _cy + 6))):
            e2 = copy.deepcopy(base[0]); f2 = base[1]
            # NB: f2 frame object is shared but env is copied; re-step a no-op? use as-is
            lv0 = base[3]
            early = False
            if tgt is not None:
                f2, early = nav(e2, f2, tgt, lv0)
            if early:
                res[arm_name] = "CONV(nav)"
                continue
            ok, _f = commit(e2, f2, base[2], lv0)
            res[arm_name] = "CONV" if ok else "fail"
        print(f"[C29] {seed}: {res}")

if "C30" in PHASES:
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    print("[C30] board rows 42-56, cols 34-52 at L2 entry:")
    for row in G0[42:57, 34:53]:
        print("      ", "".join(f"{v:2}" for v in row))
    c = np.unique(G0[45:54, 38:47], return_counts=True)
    print("[C30] cells around (42,49):", dict(zip(c[0].tolist(), c[1].tolist())))

if "C31" in PHASES:
    # relational vs absolute commit-location predicate (reuses C29 helpers via exec order)
    pass

if "C32" in PHASES:
    # transient-cue test: does ANY observable ever distinguish the pad cell from matched
    # background controls, across the full winning cycle?  (42,49) used ONLY as offline label.
    import random as _r
    from arc_action_economy.goal_agent import _components8
    G0 = np.asarray(BASE_FR.frame[-1])
    entry12 = sorted({(x, y) for y, x in zip(*np.where(G0 == 12))})
    PAD = (42, 49)
    bg = 5
    rng0 = _r.Random(1)
    controls = []
    while len(controls) < 24:
        x, y = rng0.randrange(6, 58), rng0.randrange(6, 58)
        if G0[y, x] == bg and (x, y) != PAD:
            controls.append((x, y))
    watch = [PAD] + controls
    series = {c: [] for c in watch}
    events = []

    e = copy.deepcopy(BASE_ENV); rng = _r.Random(700)
    f = BASE_FR; lv0 = f.levels_completed

    def snap(tag):
        if f.frame:
            G = np.asarray(f.frame[-1])
            for c in watch:
                series[c].append(int(G[c[1], c[0]]))
            events.append((len(series[PAD]) - 1, tag))

    snap("entry")
    f = e.step(GameAction.from_id(5)); snap("arm")
    induced = None
    for i in range(200):
        if "GAME_OVER" in str(f.state):
            f = e.reset(); f = e.step(GameAction.from_id(5)); snap("death-rearm")
        if i % 6 == 5:
            x, y = entry12[rng.randrange(len(entry12))]
            a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
            f = e.step(a, data={"x": x, "y": y}); snap("poke")
        else:
            f = e.step(GameAction.from_id(rng.choice([1, 2, 3, 4]))); snap("move")
        if f.frame:
            G = np.asarray(f.frame[-1])
            new = {(x, y) for y, x in zip(*np.where(G == 12))} - set(entry12)
            if len(new) >= 20:
                induced = sorted(new); snap("SPAWN")
                break
    VEC = {2: (-1, 8), 1: (1, -8), 3: (-8, -1), 4: (8, 1)}
    def av(G):
        m = np.isin(G, (2, 15)); seen = np.zeros_like(m); best = None
        ys, xs = np.where(m)
        for x0, y0 in zip(xs.tolist(), ys.tolist()):
            if seen[y0, x0]:
                continue
            stack = [(x0, y0)]; seen[y0, x0] = True; cells = []; has2 = False
            while stack:
                cx, cy = stack.pop(); cells.append((cx, cy))
                if G[cy, cx] == 2: has2 = True
                for nx in (cx-1, cx, cx+1):
                    for ny in (cy-1, cy, cy+1):
                        if 0 <= nx < 64 and 0 <= ny < 64 and m[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; stack.append((nx, ny))
            if has2 and (best is None or len(cells) > len(best)):
                best = cells
        return None if not best else (sum(c[0] for c in best)//len(best),
                                      sum(c[1] for c in best)//len(best))
    for _ in range(14):
        G = np.asarray(f.frame[-1]); p = av(G)
        if p is None or max(abs(p[0]-PAD[0]), abs(p[1]-PAD[1])) <= 2:
            break
        ks = sorted(VEC, key=lambda k: abs(p[0]+VEC[k][0]-PAD[0]) + abs(p[1]+VEC[k][1]-PAD[1]))
        f = e.step(GameAction.from_id(ks[0])); snap("nav")
        if "GAME_OVER" in str(f.state):
            f = e.reset(); snap("death")
    f = e.step(GameAction.from_id(2)); snap("pose2")
    for x, y in (induced or [])[:4]:
        a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
        f = e.step(a, data={"x": x, "y": y}); snap("commit-click")
        f = e.step(GameAction.from_id(5)); snap("commit-5")
        if f.levels_completed > lv0 or "WIN" in str(f.state):
            snap("LEVELUP"); break
    # analysis: any cell whose series deviates from initial value; pad vs controls
    def deviates(c):
        s = series[c]
        return [(t, v) for t, v in enumerate(s) if v != s[0]]
    pad_dev = deviates(PAD)
    ctrl_devs = {c: deviates(c) for c in controls}
    n_ctrl_dev = sum(1 for v in ctrl_devs.values() if v)
    print(f"[C32] outcome level={f.levels_completed}; frames={len(series[PAD])}")
    print(f"[C32] PAD deviations: {pad_dev[:10]}")
    print(f"[C32] controls with any deviation: {n_ctrl_dev}/24")
    ev = {t: tag for t, tag in events}
    for t, v in pad_dev[:10]:
        print(f"[C32]   pad t={t} value={v} event={ev.get(t)}")

if "C33" in PHASES:
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    entry12 = sorted({(x, y) for y, x in zip(*np.where(G0 == 12))})
    VEC = {2: (-1, 8), 1: (1, -8), 3: (-8, -1), 4: (8, 1)}

    def av(G):
        m = np.isin(G, (2, 15)); seen = np.zeros_like(m); best = None
        ys, xs = np.where(m)
        for x0, y0 in zip(xs.tolist(), ys.tolist()):
            if seen[y0, x0]:
                continue
            stack = [(x0, y0)]; seen[y0, x0] = True; cells = []; has2 = False
            while stack:
                cx, cy = stack.pop(); cells.append((cx, cy))
                if G[cy, cx] == 2: has2 = True
                for nx in (cx-1, cx, cx+1):
                    for ny in (cy-1, cy, cy+1):
                        if 0 <= nx < 64 and 0 <= ny < 64 and m[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; stack.append((nx, ny))
            if has2 and (best is None or len(cells) > len(best)):
                best = cells
        return None if not best else (sum(c[0] for c in best)//len(best),
                                      sum(c[1] for c in best)//len(best))

    def obj12(G):
        new = {(x, y) for y, x in zip(*np.where(G == 12))} - set(entry12)
        if len(new) < 20:
            return None
        return (sum(c[0] for c in new)//len(new), sum(c[1] for c in new)//len(new))

    e = copy.deepcopy(BASE_ENV); rng = _r.Random(700)
    f = BASE_FR; lv0 = f.levels_completed
    f = e.step(GameAction.from_id(5))
    for i in range(200):
        if "GAME_OVER" in str(f.state):
            f = e.reset(); f = e.step(GameAction.from_id(5))
        if i % 6 == 5:
            x, y = entry12[rng.randrange(len(entry12))]
            a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
            f = e.step(a, data={"x": x, "y": y})
        else:
            f = e.step(GameAction.from_id(rng.choice([1, 2, 3, 4])))
        G = np.asarray(f.frame[-1])
        if obj12(G):
            break
    print("[C33] follow test: nav avatar to 4 corners, tracking object centroid")
    for tgt in ((15, 15), (48, 15), (48, 48), (15, 48)):
        for _ in range(10):
            G = np.asarray(f.frame[-1]); p = av(G)
            if p is None or max(abs(p[0]-tgt[0]), abs(p[1]-tgt[1])) <= 3:
                break
            ks = sorted(VEC, key=lambda k: abs(p[0]+VEC[k][0]-tgt[0]) + abs(p[1]+VEC[k][1]-tgt[1]))
            f = e.step(GameAction.from_id(ks[0]))
            if "GAME_OVER" in str(f.state):
                f = e.reset()
        G = np.asarray(f.frame[-1])
        print(f"[C33]   avatar->{tgt}: av={av(G)} obj={obj12(G)}")

if "C34" in PHASES:
    # Stage 3: ACTIVE PAD SEARCH (coordinate-free procedure).  Tiles = coarse grid over the
    # board interior; per tile: nav (object follows) -> pose-2 -> click -> interact -> check.
    import random as _r
    G0 = np.asarray(BASE_FR.frame[-1])
    entry12 = sorted({(x, y) for y, x in zip(*np.where(G0 == 12))})
    VEC = {2: (-1, 8), 1: (1, -8), 3: (-8, -1), 4: (8, 1)}

    def av(G):
        m = np.isin(G, (2, 15)); seen = np.zeros_like(m); best = None
        ys, xs = np.where(m)
        for x0, y0 in zip(xs.tolist(), ys.tolist()):
            if seen[y0, x0]:
                continue
            stack = [(x0, y0)]; seen[y0, x0] = True; cells = []; has2 = False
            while stack:
                cx, cy = stack.pop(); cells.append((cx, cy))
                if G[cy, cx] == 2: has2 = True
                for nx in (cx-1, cx, cx+1):
                    for ny in (cy-1, cy, cy+1):
                        if 0 <= nx < 64 and 0 <= ny < 64 and m[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; stack.append((nx, ny))
            if has2 and (best is None or len(cells) > len(best)):
                best = cells
        return None if not best else (sum(c[0] for c in best)//len(best),
                                      sum(c[1] for c in best)//len(best))

    def search(seed):
        e = copy.deepcopy(BASE_ENV); rng = _r.Random(seed)
        f = BASE_FR; lv0 = f.levels_completed
        actions = 0
        def step(a, d=None):
            nonlocal f, actions
            f = e.step(a, data=d); actions += 1
            if "GAME_OVER" in str(f.state):
                f = e.reset()
                f = e.step(GameAction.from_id(5)); actions += 1
            return f.levels_completed > lv0 or "WIN" in str(f.state)
        if step(GameAction.from_id(5)):
            return "early", actions
        induced = None
        for i in range(200):
            if i % 6 == 5:
                x, y = entry12[rng.randrange(len(entry12))]
                a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
                if step(a, {"x": x, "y": y}):
                    return "early", actions
            else:
                if step(GameAction.from_id(rng.choice([1, 2, 3, 4]))):
                    return "early", actions
            G = np.asarray(f.frame[-1])
            new = {(x, y) for y, x in zip(*np.where(G == 12))} - set(entry12)
            if len(new) >= 20:
                induced = sorted(new)
                break
        if induced is None:
            return "no-spawn", actions
        # coarse 4x4 tiling of the interior (coordinate-free procedure)
        xs = [10 + k * 14 for k in range(4)]
        ys = [10 + k * 14 for k in range(4)]
        tiles = [(x, y) for y in ys for x in xs]
        rng.shuffle(tiles)
        for tx, ty in tiles:
            for _ in range(8):
                G = np.asarray(f.frame[-1]); p = av(G)
                if p is None or max(abs(p[0]-tx), abs(p[1]-ty)) <= 4:
                    break
                ks = sorted(VEC, key=lambda k: abs(p[0]+VEC[k][0]-tx) + abs(p[1]+VEC[k][1]-ty))
                if step(GameAction.from_id(ks[0])):
                    return f"CONV(nav) tile({tx},{ty})", actions
            if step(GameAction.from_id(2)):
                return f"CONV(pose) tile({tx},{ty})", actions
            x, y = induced[0]
            a = GameAction.from_id(6); a.set_data({"x": x, "y": y})
            if step(a, {"x": x, "y": y}):
                return f"CONV(click) tile({tx},{ty})", actions
            if step(GameAction.from_id(5)):
                return f"CONVERTED tile({tx},{ty})", actions
        return "exhausted", actions

    for bank in (700, 800, 900, 1000):
        for k in range(3):
            res, cost = search(bank * 10 + k)
            print(f"[C34] seed {bank * 10 + k}: {res} ({cost} actions)")
