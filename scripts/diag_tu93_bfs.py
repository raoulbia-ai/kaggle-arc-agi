"""Diagnosis: is tu93 solvable by 'BFS over the visible track to the exit' with our action interface?
Lattice inferred from the probe (nodes every 6 px, connectors between). No source constants."""
import os, sys, numpy as np, collections, time
os.environ["OPERATION_MODE"] = "OFFLINE"; sys.path.insert(0, "src")
from arc_agi import Arcade, OperationMode
from arcengine import GameAction
from arc_action_economy.probe_dump import to_png
D = {1: (0, -6), 2: (0, 6), 3: (-6, 0), 4: (6, 0)}
def grid(f): return np.asarray(f.frame[-1])
def find(G, c):
    ys, xs = np.where(G == c); return (int(xs.min()), int(ys.min())) if len(xs) else None
def passable(G, x, y, dx, dy):
    """node (x,y) -> (x+dx,y+dy): destination node pixel and the connector between must not be background(5)."""
    tx, ty = x + dx, y + dy
    if not (0 <= tx < 62 and 0 <= ty < 62): return False
    mx, my = x + dx // 2 + 1, y + dy // 2 + 1
    return G[ty + 1, tx + 1] != 5 and G[my, mx] != 5
def bfs(G, start, goal):
    prev = {start: None}; q = collections.deque([start])
    while q:
        p = q.popleft()
        if p == goal:
            path = []
            while prev[p] is not None: path.append(prev[p][1]); p = prev[p][0]
            return path[::-1]
        for a, (dx, dy) in D.items():
            if passable(G, p[0], p[1], dx, dy):
                n = (p[0] + dx, p[1] + dy)
                if n not in prev: prev[n] = (p, a); q.append(n)
    return None
arc = Arcade(operation_mode=OperationMode.OFFLINE); env = arc.make("tu93"); fr = env.reset()
t0 = time.time(); total = 0; level_actions = collections.Counter(); resets = 0
while fr.levels_completed < 3 and total < 300:
    G = grid(fr); lv = fr.levels_completed
    piece, exit_ = find(G, 9), find(G, 14)
    if piece is None or exit_ is None:
        print("cannot see piece/exit", piece, exit_); to_png(G, f"results/goal_probe/tu93/diag_fail_{total}.png"); break
    path = bfs(G, piece, exit_)
    print(f"level {lv}: piece {piece} exit {exit_} path {path}", flush=True)
    if path is None: to_png(G, f"results/goal_probe/tu93/diag_nopath_l{lv}.png"); break
    for a in path:
        before = find(grid(fr), 9)
        fr = env.step(GameAction.from_id(a)); total += 1; level_actions[lv] += 1
        st = str(fr.state).split(".")[-1]
        if st == "GAME_OVER":
            resets += 1; fr = env.step(GameAction.RESET); total += 1; print("  GAME_OVER -> reset"); break
        if fr.levels_completed > lv:
            print(f"  LEVEL UP after {level_actions[lv]} actions on level {lv}"); to_png(grid(fr), f"results/goal_probe/tu93/level{fr.levels_completed+1}_first.png"); break
        after = find(grid(fr), 9)
        if after == before:
            print(f"  blocked: {a} at {before} (model wrong) -> replan"); break
print(f"levels {fr.levels_completed} total actions {total} per level {dict(level_actions)} resets {resets} {time.time()-t0:.1f}s")
