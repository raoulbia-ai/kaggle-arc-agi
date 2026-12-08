"""cd82 L2 reliability audit (2026-09-07): classify every failed live attempt.

Reruns the fixed 10-seed live set with pure LOGGING around _ci_sweep (no policy
change): per sweep at L2 -> pose chosen, targets (+colours), whether a TRANSIENT
colour-12 component (absent from the L2 entry board) exists, and whether a target
hits it.  Failure classes:
  A: transient device never selected as a target in any L2 sweep
  B: device targeted, but never with pose in {2,4} while present
  C: pose+target opportunity occurred and still no conversion (model incomplete /
     execution loss)
Usage: python scripts/l2_reliability_audit.py [seeds...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "src"); sys.path.insert(0, "submission")
os.environ["ARC_LNX_MODE"] = "off"
os.environ["OPERATION_MODE"] = "OFFLINE"

from arc_agi import Arcade, OperationMode          # noqa: E402
import arc_action_economy.goal_agent as ga         # noqa: E402
from arc_action_economy.lnx5_agent import LNX5Agent  # noqa: E402

SEEDS = [int(s) for s in sys.argv[1:]] or list(range(10))

AUDIT = {"sweeps": [], "entry12": None, "level": 0}
_orig = ga.GoalAgent._ci_sweep


def comps12(G):
    m = (G == 12)
    seen = np.zeros_like(m)
    out = []
    ys, xs = np.where(m)
    for x0, y0 in zip(xs.tolist(), ys.tolist()):
        if seen[y0, x0]:
            continue
        stack = [(x0, y0)]
        seen[y0, x0] = True
        cells = set()
        while stack:
            cx, cy = stack.pop()
            cells.add((cx, cy))
            for nx in (cx - 1, cx, cx + 1):
                for ny in (cy - 1, cy, cy + 1):
                    if 0 <= nx < 64 and 0 <= ny < 64 and m[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((nx, ny))
        out.append(cells)
    return out


def spy(self, G, latest):
    probes = _orig(self, G, latest)
    lvl = max(self.level, AUDIT["level"])
    if lvl == 1 and AUDIT["entry12"] is not None:
        cur = comps12(G)
        entry_cells = set().union(*AUDIT["entry12"]) if AUDIT["entry12"] else set()
        transient = [c for c in cur if not (c & entry_cells)]
        tcells = set().union(*transient) if transient else set()
        pose = next((a for a, d, t in probes if t.startswith("ci pose")), None)
        targets = [(d["x"], d["y"], int(G[d["y"], d["x"]]))
                   for a, d, t in probes if a == 6 and d]
        hit = any((x, y) in tcells for x, y, c in targets)
        AUDIT["sweeps"].append({"step": self.xm_step, "pose": pose,
                                "n_targets": len(targets),
                                "target_colours": sorted({c for _x, _y, c in targets}),
                                "transient_present": bool(transient),
                                "transient_targeted": hit})
    return probes


ga.GoalAgent._ci_sweep = spy

rows = {}
for seed in SEEDS:
    AUDIT["sweeps"] = []
    AUDIT["entry12"] = None
    AUDIT["level"] = 0
    arc = Arcade(operation_mode=OperationMode.OFFLINE)
    env = arc.make("cd82", scorecard_id=arc.open_scorecard(tags=["l2audit"]))
    ag = LNX5Agent(seed=seed)
    ag.log = lambda *a: None
    fr = env.reset()
    frames = [fr]
    ag.reset("cd82")
    for i in range(8000):
        st = str(fr.state)
        if "WIN" in st:
            break
        if "GAME_OVER" in st:
            fr = env.reset()
            frames.append(fr)
            continue
        lv = int(getattr(fr, "levels_completed", 0) or 0)
        if lv == 1 and AUDIT["entry12"] is None and fr.frame:
            AUDIT["entry12"] = comps12(np.asarray(fr.frame[-1]))
        AUDIT["level"] = max(AUDIT["level"], lv)
        if lv >= 2:
            break
        a, d = ag.choose_action(frames, fr)
        fr = env.step(a, data=d)
        frames.append(fr)
    sw = AUDIT["sweeps"]
    l2 = int(getattr(fr, "levels_completed", 0) or 0) >= 2
    n_present = sum(1 for s2 in sw if s2["transient_present"])
    n_hit = sum(1 for s2 in sw if s2["transient_targeted"])
    n_hit_pose = sum(1 for s2 in sw if s2["transient_targeted"] and s2["pose"] in (2, 4))
    if l2:
        cls = "WIN"
    elif n_hit == 0 and n_present == 0:
        cls = "A0 (device never even present at any sweep)"
    elif n_hit == 0:
        cls = "A (present but never targeted)"
    elif n_hit_pose == 0:
        cls = "B (targeted, pose 2/4 never coincided)"
    else:
        cls = "C (pose+target occurred, no conversion)"
    rows[seed] = {"l2": l2, "sweeps_at_L2": len(sw), "present": n_present,
                  "targeted": n_hit, "targeted_pose24": n_hit_pose, "class": cls}
    print(f"seed {seed}: L2={l2} sweeps@L2={len(sw)} present={n_present} "
          f"targeted={n_hit} pose24+target={n_hit_pose} -> {cls}", flush=True)

json.dump(rows, open("results/goal_probe/l2_audit.json", "w"), indent=1)
print("saved results/goal_probe/l2_audit.json")

# ---- detail mode (env ARC_L2_DETAIL=1): per-step device-presence sampling + sweep detail
