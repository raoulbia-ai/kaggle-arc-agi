"""Blind held-out evaluation #2 (Gate 4): frozen IV-2 agent on the opaque gym-style
game in heldout_arc_blind_bundle_v2.  Source never read; interaction via reset()/step()
only, through a PURE INTERFACE ADAPTER (no game knowledge, no agent changes):

  - agent action ids 1..5 -> game actions 0..4 verbatim (id - 1); no click action.
  - step() returns (obs, reward, done, info); the adapter presents an arcengine-shaped
    frame: state = WIN if done with reward > 0, GAME_OVER if done otherwise,
    NOT_FINISHED else; levels_completed = cumulative count of positive-reward events
    (sparse-reward assumption, recorded as an adapter decision).
  - every call is recorded (action, reward, done, grid) for the frozen evidence trail.

  python scripts/iv_heldout2.py --dir <bundle_dir> --budget 48000
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "src")

OUT = pathlib.Path("results/iv")


class Frame:
    def __init__(self, G, state, levels, reward=None):
        self.frame = [np.asarray(G, dtype=np.uint8).tolist()]
        self.state = state
        self.levels_completed = levels
        self.available_actions = [1, 2, 3, 4, 5]
        self.reward = reward


class Adapter:
    """Gym-style -> arcengine-style, recording everything."""

    def __init__(self, game):
        self.g = game
        self.levels = 0
        self.done = False
        self.log = []
        self.grids = []

    def _snap(self, op, aid, G, reward, done):
        self.grids.append(np.asarray(G, dtype=np.uint8).copy())
        self.log.append({"op": op, "aid": aid, "reward": None if reward is None else float(reward),
                         "done": bool(done) if done is not None else None,
                         "levels": self.levels})

    def reset(self):
        G = self.g.reset()
        self.done = False
        self._snap("reset", None, G, None, None)
        return Frame(G, "NOT_FINISHED", self.levels)

    def step(self, aid, data=None):
        G, reward, done, _info = self.g.step(int(aid) - 1)
        self._snap("step", int(aid) - 1, G, reward, done)
        state = "NOT_FINISHED"
        if done:
            if reward is not None and reward > 0:
                # solved episode = LEVEL UP: auto-reset (gym episodes need reset to
                # continue), present the fresh grid - the ARC-faithful mapping, and the
                # run keeps learning across episodes instead of ending at first solve
                self.levels += 1
                G = self.g.reset()
                self._snap("reset", None, G, None, None)
            else:
                state = "GAME_OVER"   # failed episode = death; the agent resets
        return Frame(G, state, self.levels, reward)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--budget", type=int, default=48000)
    ap.add_argument("--tag", default="heldout2")
    a = ap.parse_args()
    sys.path.insert(0, a.dir)
    from blind_game import MyGame            # opaque import; source never read

    from arc_intervene.loop import run_game
    OUT.mkdir(parents=True, exist_ok=True)
    rec = Adapter(MyGame())
    res = run_game(None, a.budget, env=rec, out=OUT / f"{a.tag}_iv.json")
    np.savez_compressed(OUT / f"{a.tag}_trace.npz", grids=np.stack(rec.grids))
    (OUT / f"{a.tag}_trace.json").write_text(json.dumps(rec.log))
    print(json.dumps({k: res[k] for k in ("actions", "levels", "deaths", "diverged",
                                          "validated_n", "conditional_n")}, indent=1))
    print(f"trace: {len(rec.log)} env calls recorded")


if __name__ == "__main__":
    main()
