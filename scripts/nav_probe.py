"""Run NavAgent in-process to a given level and print a coarse board map (diagnosis)."""
import os, sys, numpy as np
os.environ["OPERATION_MODE"] = "OFFLINE"; sys.path.insert(0, "src")
from arc_agi import Arcade, OperationMode
from arcengine import GameAction
from arc_action_economy.nav_agent import NavAgent
g, lv = sys.argv[1], int(sys.argv[2])
arc = Arcade(operation_mode=OperationMode.OFFLINE); env = arc.make(g); fr = env.reset(); frames = [fr]
ag = NavAgent(seed=0, log=lambda *a: None); ag.reset(g); n = 0
while fr.levels_completed < lv and n < 600:
    if "GAME_OVER" in str(fr.state): fr = env.reset(); frames.append(fr); n += 1; continue
    a, d = ag.choose_action(frames, fr); fr = env.step(a, data=d); frames.append(fr); n += 1
G = np.asarray(fr.frame[-1]); print("level", fr.levels_completed, "after", n, "actions; colours", {int(v): int(c) for v, c in zip(*np.unique(G, return_counts=True))})
sym = {0: "#", 2: "r", 5: ".", 8: "B", 9: "P", 14: "E", 15: "o", 4: "y", 6: "="}
for y in range(0, 64, 3):
    print(f"{y:2d} " + "".join(sym.get(int(G[min(63, y + 1), min(63, x + 1)]), "?") for x in range(0, 64, 3)))
for c in (8, 15, 9, 14):
    ys, xs = np.where(G == c); print(c, "bboxes:", sorted(set(zip((xs // 6 * 6).tolist(), (ys // 6 * 6).tolist())))[:12] if len(xs) else None)
