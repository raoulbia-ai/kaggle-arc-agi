"""Controlled interaction probe: run scripted actions, print per-colour (count, centroid, bbox) diffs per step.
Usage: python scripts/probe_relations.py GAME "1;1;4;5;2;R;click:x,y" [--png DIR]   (diagnosis only)"""
import os, sys, numpy as np
os.environ["OPERATION_MODE"] = "OFFLINE"; sys.path.insert(0, "src")
from arc_agi import Arcade, OperationMode
from arcengine import GameAction
g = sys.argv[1]; acts = [a for a in sys.argv[2].split(";") if a] if len(sys.argv) > 2 else []
png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
if png:
    from arc_action_economy.probe_dump import to_png; os.makedirs(png, exist_ok=True)
def stats(G):
    out = {}
    for c in np.unique(G):
        ys, xs = np.where(G == c)
        out[int(c)] = (len(xs), round(float(xs.mean()), 1), round(float(ys.mean()), 1), int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    return out
def comps(G, c):
    from arc_action_economy.nav_agent import _components
    return _components(G, c)
arc = Arcade(operation_mode=OperationMode.OFFLINE); env = arc.make(g); fr = env.reset()
G = np.asarray(fr.frame[-1]); prev = stats(G)
print("avail", fr.available_actions, "levels", fr.levels_completed, "/", fr.win_levels)
print("colours:", {c: (s[0], f"bbox {s[3]},{s[4]}-{s[5]},{s[6]}", f"n_comp {len(comps(G, c))}") for c, s in prev.items()})
if png: to_png(G, f"{png}/{g}_000.png")
for i, a in enumerate(acts, 1):
    a = a.strip()
    if a == "R": fr = env.step(GameAction.RESET)
    elif a.startswith("click:"):
        x, y = map(int, a[6:].split(",")); fr = env.step(GameAction.ACTION6, data={"x": x, "y": y})
    else: fr = env.step(GameAction.from_id(int(a)))
    G = np.asarray(fr.frame[-1]); cur = stats(G)
    ch = {c: f"{prev.get(c)} -> {cur.get(c)}" for c in sorted(set(cur) | set(prev)) if cur.get(c) != prev.get(c)}
    print(f"{i:3d} act {a:>10} {str(fr.state).split('.')[-1]:<12} levels={fr.levels_completed} nframes={len(fr.frame)} changed: {ch}")
    if png: to_png(G, f"{png}/{g}_{i:03d}.png")
    prev = cur
    if "GAME_OVER" in str(fr.state): print("    GAME_OVER")
