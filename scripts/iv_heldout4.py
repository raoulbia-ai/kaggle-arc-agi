"""V4 blind composition gate: frozen IV-4 agent (3a9ce5f4) on the opaque arcengine-shaped
game.  Source never read; recording pass-through only; budget 48,000 (prereg)."""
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
    from heldout_composition_v4 import MyGame     # opaque import; source never read
    from arc_intervene.loop import run_game
    OUT.mkdir(parents=True, exist_ok=True)
    rec = Rec(MyGame())
    res = run_game(None, a.budget, env=rec, out=OUT / "heldout4_iv.json")
    np.savez_compressed(OUT / "heldout4_trace.npz", grids=np.stack(rec.grids))
    (OUT / "heldout4_trace.json").write_text(json.dumps(rec.log))
    print(json.dumps({k: res[k] for k in ("actions", "levels", "deaths", "diverged",
                                          "validated_n", "conditional_n")}, indent=1))
    print("options:", [(o["sig"], o["event"], o["attempts"], o["successes"],
                        o["controllable"]) for o in res.get("options", [])][:10])
    print("compositions:", [(c["depth"], c["novel_state"])
                            for c in res.get("compositions", [])][:12])
    print(f"trace: {len(rec.log)} env calls recorded")

if __name__ == "__main__":
    main()
