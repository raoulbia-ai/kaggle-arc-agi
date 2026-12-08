"""V7 TERMINAL blind gate: frozen phase-ABST agent (impl 6a3b906, freeze marker
d0428c2, prereg bb52137) on the opaque arcengine-shaped game.  Source never read;
recording pass-through only; budget 8,000 (prereg).

Ground-truth commitment (logged before run):
SHA256(GROUND_TRUTH_KEEP_PRIVATE.md)=
cba161d28b4bcbe5343ccc47a5dc33675838d42b2663390de00f1bb8698e7dcc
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
    from heldout_v7 import MyGame                 # opaque import; source never read
    from arc_intervene.abst import run_abst
    OUT.mkdir(parents=True, exist_ok=True)
    rec = Rec(MyGame())
    res = run_abst(None, a.budget, env=rec, out=OUT / "heldout7_abst.json")
    np.savez_compressed(OUT / "heldout7_trace.npz", grids=np.stack(rec.grids))
    (OUT / "heldout7_trace.json").write_text(json.dumps(rec.log))
    print(json.dumps({k: res[k] for k in
                      ("actions", "levels", "deaths", "diverged", "win",
                       "certified_n", "options_n", "levelup_options",
                       "abstract_states", "raw_states", "dup_exp", "total_exp",
                       "max_comp_depth", "level_actions")}, indent=1))
    print("classes:", json.dumps(res["classes"], indent=1))
    print("compositions:", res["compositions"][-12:])
    print(f"trace: {len(rec.log)} env calls recorded")

if __name__ == "__main__":
    main()
