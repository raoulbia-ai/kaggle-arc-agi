"""V9 TERMINAL blind gate: frozen phase-CONTR agent in the frozen SIMPLE
configuration (freeze commit 6a9f3fd, impl d5ba4ab, prereg 0b7f1d5, blind-gate
prereg 6a9f3fd:docs/iv/v9-blind-gate-prereg.md) on the opaque independently
authored game.  Source never read; recording pass-through only; budget 8,000
(prereg).  No agent/threshold/planner changes after bundle receipt.

Ground-truth commitment (logged before run):
SHA256(GROUND_TRUTH_KEEP_PRIVATE.md)=
d4c0bfd93e13743eb2663983983d4d8279830a3a16910128f4d5d1b827012ffb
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
           "reexec_frac", "steps_seen", "trials", "exp_steps", "exp_frac",
           "dup_suppressed", "wait_routes", "nulls_n", "accounting_violation")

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
    from heldout_v9 import MyGame                 # opaque import; source never read
    from arc_intervene.contr import run_contr
    OUT.mkdir(parents=True, exist_ok=True)
    rec = Rec(MyGame())
    res = run_contr(None, a.budget, env=rec, out=OUT / "heldout9_contr.json")
    np.savez_compressed(OUT / "heldout9_trace.npz", grids=np.stack(rec.grids))
    (OUT / "heldout9_trace.json").write_text(json.dumps(rec.log))
    print(json.dumps({k: res.get(k) for k in SCALARS if k in res}, indent=1))
    for k in ("classes", "entry_conds", "deliberate", "conds", "actuated",
              "cand_states", "resolved"):
        print(f"{k}:", json.dumps(res.get(k, {}), indent=1))
    print("compositions:", res.get("compositions", [])[-12:])
    print("trial_log:", res.get("trial_log", [])[-40:])
    print(f"trace: {len(rec.log)} env calls recorded")

if __name__ == "__main__":
    main()
