"""V5 TERMINAL blind composition gate: frozen IV-4 agent (3a9ce5f4 + bugfix-only
8a4a409/52b82a2) on the opaque arcengine-shaped game.  Replacement for invalid V4
(adapter/action-ID exposure); source never read; recording pass-through only;
budget 48,000 (V4 prereg carried over).

Ground-truth commitment (logged before run):
SHA256(GROUND_TRUTH_KEEP_PRIVATE.md)=
f63f8c7a8bc4b091c76d57205cec655216116d3c0ae3e153241de2891dacea51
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
    ap.add_argument("--budget", type=int, default=48000)
    a = ap.parse_args()
    sys.path.insert(0, a.dir)
    from heldout_composition_v5 import MyGame     # opaque import; source never read
    from arc_intervene.loop import run_game
    OUT.mkdir(parents=True, exist_ok=True)
    rec = Rec(MyGame())
    res = run_game(None, a.budget, env=rec, out=OUT / "heldout5_iv.json")
    np.savez_compressed(OUT / "heldout5_trace.npz", grids=np.stack(rec.grids))
    (OUT / "heldout5_trace.json").write_text(json.dumps(rec.log))
    print(json.dumps({k: res[k] for k in ("actions", "levels", "deaths", "diverged",
                                          "validated_n", "conditional_n")}, indent=1))
    print("options:", [(o["sig"], o["event"], o["attempts"], o["successes"],
                        o["controllable"]) for o in res.get("options", [])][:10])
    print("compositions:", [(c["depth"], c["novel_state"])
                            for c in res.get("compositions", [])][:12])
    print(f"trace: {len(rec.log)} env calls recorded")

if __name__ == "__main__":
    main()
