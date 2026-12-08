"""V8 TERMINAL blind gate: frozen phase-ACTV agent (impl 6159f2e, journal
freeze marker ba9e1af, prereg a13be5e, blind-gate prereg e028d14) on the opaque
independently authored game.  Source never read; recording pass-through only;
budget 8,000 (prereg).  No agent/threshold/planner changes after bundle receipt.

Ground-truth commitment (logged before run):
SHA256(GROUND_TRUTH_KEEP_PRIVATE.md)=
cd0c0d70a5e8dd3c2257f1ce02210298db5a492b5fc58162ef9db25f394000f2
reset_determinism_selftest: PASS
"""
from __future__ import annotations
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, "src")
OUT = pathlib.Path("results/iv")

SCALARS = ("actions", "levels", "deaths", "diverged", "win", "certified_n",
           "options_n", "levelup_options", "abstract_states", "raw_states",
           "dup_exp", "total_exp", "max_comp_depth", "level_actions",
           "reexec_frac")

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
    from heldout_v8 import MyGame                 # opaque import; source never read
    from arc_intervene.actv import run_actv
    OUT.mkdir(parents=True, exist_ok=True)
    rec = Rec(MyGame())
    res = run_actv(None, a.budget, env=rec, out=OUT / "heldout8_actv.json")
    np.savez_compressed(OUT / "heldout8_trace.npz", grids=np.stack(rec.grids))
    (OUT / "heldout8_trace.json").write_text(json.dumps(rec.log))
    print(json.dumps({k: res.get(k) for k in SCALARS if k in res}, indent=1))
    print("classes:", json.dumps(res.get("classes", {}), indent=1))
    print("entry_conds:", json.dumps(res.get("entry_conds", {}), indent=1))
    print("deliberate:", json.dumps(res.get("deliberate", {}), indent=1))
    print("compositions:", res.get("compositions", [])[-12:])
    print(f"trace: {len(rec.log)} env calls recorded")

if __name__ == "__main__":
    main()
