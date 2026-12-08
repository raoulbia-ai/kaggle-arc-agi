"""IV-1 determinism preflight (docs/iv/prereg.md): per game, a fixed 60-action script
is executed twice from fresh RESET; every frame byte-compared.  PASS = identical
everywhere.  Any FAIL excludes the game from IV-1 (no statistical fallback).

  python scripts/iv_preflight.py --games dc22,re86,tu93,sb26,lf52,ft09,sp80
Writes results/iv/preflight.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, "src")

from arc_intervene.twins import IVEnv, Done

OUT = pathlib.Path("results/iv")
CLICK_CELLS = [(8, 8), (32, 32), (16, 48), (48, 16), (56, 56), (24, 40)]


def script_for(env):
    """Deterministic 60-action script from the legal alphabet at the start state."""
    ids = [i for i in env.legal_ids() if i not in (0, 6)]
    can_click = 6 in env.legal_ids()
    seq = []
    k = 0
    for i in range(60):
        if can_click and i % 7 == 6:
            seq.append(("c", CLICK_CELLS[(i // 7) % len(CLICK_CELLS)]))
        elif ids:
            seq.append(("a", ids[k % len(ids)]))
            k += 1
        else:
            seq.append(("c", CLICK_CELLS[i % len(CLICK_CELLS)]))
    return seq


def one_pass(env, seq):
    frames = []
    G = env.reset()
    frames.append((G.tobytes(), env.levels, ""))
    for step in seq:
        if step[0] == "c":
            G, note = env.act(("c", "cell"), step[1])
        else:
            G, note = env.act(step, None)
        frames.append((G.tobytes(), env.levels, note))
        if note == "DEATH":
            G = env.reset()
            frames.append((G.tobytes(), env.levels, "reset-after-death"))
    return frames


def preflight(game):
    t0 = time.monotonic()
    env = IVEnv(game, 400)
    env.reset()
    seq = script_for(env)
    try:
        a = one_pass(env, seq)
        b = one_pass(env, seq)
    except Done as e:
        return {"game": game, "verdict": "SKIP", "why": f"ended early: {e}"}
    div = None
    for i, (fa, fb) in enumerate(zip(a, b)):
        if fa[0] != fb[0] or fa[1] != fb[1]:
            div = i
            break
    secs = time.monotonic() - t0
    return {"game": game, "verdict": "DET" if div is None and len(a) == len(b) else "NONDET",
            "frames_compared": min(len(a), len(b)), "first_divergence": div,
            "actions": env.actions, "seconds": round(secs, 2),
            "aps": round(env.actions / max(secs, 1e-9), 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="dc22,re86,tu93,sb26,lf52,ft09,sp80")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for g in args.games.split(","):
        r = preflight(g)
        rows[g] = r
        print(f"{g:6} {r['verdict']:7} frames={r.get('frames_compared')} "
              f"div={r.get('first_divergence')} aps={r.get('aps')}", flush=True)
    (OUT / "preflight.json").write_text(json.dumps(rows, indent=1))
    print(f"-> {OUT/'preflight.json'}")
