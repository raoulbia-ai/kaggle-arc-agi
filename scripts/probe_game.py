"""Diagnostic: drive a game with a scripted action list, print level/state per step, dump PNG frames.
Usage: python scripts/probe_game.py GAME "1,1,2,3,click:10,20,R" [--png DIR]
Actions: 1..7 (ACTION1..7), 'click:x,y' -> ACTION6, 'R' -> RESET.  Diagnosis only.
"""
import sys, os, json, numpy as np
os.environ.setdefault("OPERATION_MODE", "OFFLINE")
from arc_agi import Arcade, OperationMode
from arcengine import GameAction
sys.path.insert(0, "src")
from arc_action_economy.probe_dump import to_png

g = sys.argv[1]; acts = sys.argv[2].split(";") if len(sys.argv) > 2 else []
png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
arc = Arcade(operation_mode=OperationMode.OFFLINE)
env = arc.make(g)
fr = env.reset()
def grid(f): return np.asarray(f.frame[-1])
def show(i, f, a):
    print(f"{i:3d} {a:>12} state={str(f.state).split('.')[-1]:<12} levels={f.levels_completed}/{f.win_levels} nframes={len(f.frame)} avail={f.available_actions}", flush=True)
    if png: to_png(grid(f), f"{png}/{g}_{i:03d}.png")
show(0, fr, "reset")
for i, a in enumerate(acts, 1):
    a = a.strip()
    if a == "R": fr = env.step(GameAction.RESET); show(i, fr, a); continue
    if a.startswith("click:"):
        x, y = map(int, a[6:].split(",")); fr = env.step(GameAction.ACTION6, data={"x": x, "y": y}); show(i, fr, a); continue
    fr = env.step(GameAction.from_id(int(a))); show(i, fr, a)
    if "GAME_OVER" in str(fr.state): print("   GAME_OVER"); 
