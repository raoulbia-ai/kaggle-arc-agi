"""Diagnostic: click a game at given points, report object-level changes per click (no source use).
Usage: python scripts/click_probe.py GAME "x,y;x,y;R;..." [--png DIR]
Prints per click: state, level, number of changed pixels, and per colour the components before/after
(bbox, size) that changed, plus centroid displacement of colours whose count is unchanged.
"""
import sys, os, numpy as np
os.environ.setdefault("OPERATION_MODE", "OFFLINE")
from arc_agi import Arcade, OperationMode
from arcengine import GameAction
sys.path.insert(0, "src")
from arc_action_economy.nav_agent import _components, _colour_stats
from arc_action_economy.probe_dump import to_png

g = sys.argv[1]; acts = sys.argv[2].split(";")
png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
arc = Arcade(operation_mode=OperationMode.OFFLINE)
env = arc.make(g); fr = env.reset()
def grid(f): return np.asarray(f.frame[-1])
def bg(G):
    v, c = np.unique(G, return_counts=True); return int(v[c.argmax()])
G = grid(fr)
print("bg", bg(G), "colours", {int(c): int((G == c).sum()) for c in np.unique(G)})
for c in np.unique(G):
    c = int(c)
    if c == bg(G): continue
    print(f"  colour {c}: comps", [(x0, y0, x1, y1, n) for (x0, y0, x1, y1, n) in _components(G, c) if (x1-x0+1)*(y1-y0+1) <= 400][:8])
if png: to_png(G, f"{png}/{g}_000.png")
for i, a in enumerate(acts, 1):
    a = a.strip()
    if a == "R": fr = env.step(GameAction.RESET)
    else:
        x, y = map(int, a.split(",")); fr = env.step(GameAction.ACTION6, data={"x": x, "y": y})
    H = grid(fr)
    diff = G != H
    print(f"{i:3d} click {a:>7} state={str(fr.state).split('.')[-1]:<9} lv={fr.levels_completed} nframes={len(fr.frame)} changed={int(diff.sum())}")
    sp = _colour_stats(G, bg(G)); sh = _colour_stats(H, bg(H))
    for c in sorted(set(sp) | set(sh)):
        p, q = sp.get(c), sh.get(c)
        if p == q: continue
        if p and q and p[0] == q[0]:
            print(f"      colour {c:2d} n={p[0]:3d} centroid ({p[1]:.1f},{p[2]:.1f})->({q[1]:.1f},{q[2]:.1f}) d=({q[1]-p[1]:+.1f},{q[2]-p[2]:+.1f}) bbox {p[3:]}->{q[3:]}")
        else:
            print(f"      colour {c:2d} n {p[0] if p else 0}->{q[0] if q else 0} bbox {p[3:] if p else None}->{q[3:] if q else None}")
    if png: to_png(H, f"{png}/{g}_{i:03d}.png")
    G = H
