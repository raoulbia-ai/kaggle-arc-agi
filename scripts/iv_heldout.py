"""Blind held-out evaluation of frozen IV-1 (BLIND_RUN.md protocol).

The game source is OPAQUE: MyGame is imported and driven only via reset()/step().
A recording proxy captures every action, click coordinate, grid, reset, and level
transition for the frozen evidence record.  The agent is unmodified (freeze e771282).

  python scripts/iv_heldout.py --dir <bundle_dir> --budget 4000
Writes results/iv/heldout_iv.json (agent result) and results/iv/heldout_trace.npz+json.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "src")

OUT = pathlib.Path("results/iv")


class RecordingEnv:
    """Opaque pass-through that records the full interaction trace."""

    def __init__(self, game):
        self.g = game
        self.log = []                 # {"op","aid","data","state","levels"}
        self.grids = []

    def _snap(self, op, aid, data, fr):
        G = np.asarray(fr.frame[-1], dtype=np.uint8)
        self.grids.append(G.copy())
        self.log.append({"op": op, "aid": aid, "data": data, "state": str(fr.state),
                         "levels": int(fr.levels_completed)})
        return fr

    def reset(self):
        return self._snap("reset", None, None, self.g.reset())

    def step(self, aid, data=None):
        return self._snap("step", aid, dict(data) if data else None, self.g.step(aid, data))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--budget", type=int, default=4000)
    a = ap.parse_args()
    sys.path.insert(0, a.dir)
    from heldout_game import MyGame          # opaque import; source never read

    from arc_intervene.loop import run_game
    OUT.mkdir(parents=True, exist_ok=True)
    rec = RecordingEnv(MyGame())
    res = run_game(None, a.budget, env=rec, out=OUT / "heldout_iv.json")
    np.savez_compressed(OUT / "heldout_trace.npz", grids=np.stack(rec.grids))
    (OUT / "heldout_trace.json").write_text(json.dumps(rec.log))
    print(json.dumps({k: res[k] for k in ("actions", "levels", "deaths", "diverged",
                                          "validated_n", "conditional_n")}, indent=1))
    print(f"trace: {len(rec.log)} env calls recorded")


if __name__ == "__main__":
    main()
