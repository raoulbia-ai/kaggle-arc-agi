"""V6 blind gate: frozen phase-CTRL agent (0f0528b, freeze marker 1cb3ae7) on the
opaque arcengine-shaped game.  Source never read; recording pass-through only;
budget 8,000 (prereg docs/iv/phase-ctrl-prereg.md).

Ground-truth commitment (logged before run):
SHA256(GROUND_TRUTH_KEEP_PRIVATE.md)=
7fda236ebbb1e692895334033f6ae92196e056692487610698b3e81ca9e7e026
reset_determinism_selftest: PASS
"""
from __future__ import annotations
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, "src")
OUT = pathlib.Path("results/iv")

class Rec:
    def __init__(self, game):
        self.g = game; self.log = []; self.grids = []
    def _snap(self, op, aid, fr):
        self.grids.append(np.asarray(fr.frame[-1], dtype=np.uint8).copy())
        self.log.append({"op": op, "aid": aid, "state": str(fr.state),
                         "levels": int(fr.levels_completed),
                         "reward": getattr(fr, "reward", None)})
        return fr
    def reset(self):
        return self._snap("reset", None, self.g.reset())
    def step(self, aid, data=None):
        return self._snap("step", int(aid), self.g.step(int(aid)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--budget", type=int, default=8000)
    a = ap.parse_args()
    sys.path.insert(0, a.dir)
    from heldout_v6 import MyGame                 # opaque import; source never read
    from arc_intervene.ctrl import run_ctrl
    OUT.mkdir(parents=True, exist_ok=True)
    rec = Rec(MyGame())
    res = run_ctrl(None, a.budget, env=rec, out=OUT / "heldout6_ctrl.json")
    np.savez_compressed(OUT / "heldout6_trace.npz", grids=np.stack(rec.grids))
    (OUT / "heldout6_trace.json").write_text(json.dumps(rec.log))
    print(json.dumps({k: res[k] for k in ("actions", "levels", "deaths", "diverged",
                                          "win", "certified_n", "options_n",
                                          "levelup_options", "valuations_visited")},
                     indent=1))
    print(f"trace: {len(rec.log)} env calls recorded")

if __name__ == "__main__":
    main()
