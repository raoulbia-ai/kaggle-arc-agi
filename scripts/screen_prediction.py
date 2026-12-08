"""Screen games for whether DELTA PREDICTION is a measurable task.

The previous probe died because its target was degenerate on 19 of 25 games
(F10-F12) and nobody checked before spending ~9 GPU-hours. The target has now
changed - predict which cells change and to what - so the old certification does
not transfer and must be redone. This is free: no model, CPU, seconds.

A game is usable only if the task is neither empty nor trivially solved by
memory. Three model-free baselines set the floor:

  empty     always predict "nothing changes"
  repeat    predict whatever this action did the LAST time it was taken
  last      predict whatever the previous transition did, regardless of action

`repeat` is the one that matters. These are deterministic environments, so if
replaying an action's previous effect already reconstructs the next frame, the
dynamics are a lookup table and there is nothing for a world model to learn.

Usage: OPERATION_MODE=OFFLINE uv run python scripts/screen_prediction.py [steps] [seed]
"""

import glob
import json
import sys

import numpy as np

sys.path.insert(0, "src")

from arc_action_economy.encoding import (BORDER, cell_metrics, encode_action,
                                         transition_delta)

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 120
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1


def transitions(pts):
    """(action, delta) for consecutive same-shape frames."""
    out = []
    for a, b in zip(pts, pts[1:]):
        ga, gb = np.asarray(a["grid"]), np.asarray(b["grid"])
        if ga.shape != gb.shape:
            continue
        out.append((encode_action(a["executed"]), transition_delta(ga, gb)))
    return out


def score(preds, truths):
    ms = [cell_metrics(p, t) for p, t in zip(preds, truths)]
    return (float(np.mean([m["f1"] for m in ms])),
            float(np.mean([m["exact"] for m in ms])))


print(f"border={BORDER} (status-display rings excluded)\n")
print(f"{'game':6} {'n':>4} {'silent':>7} {'cells/Δ':>8} {'uniqΔ':>6} "
      f"{'empty_f1':>9} {'repeat_f1':>10} {'headroom':>9}  verdict")
rows = {}
for path in sorted(glob.glob(f"results/screen/probes_*_s{SEED}_n{STEPS}.json")):
    game = json.loads(open(path).read())["game"]
    tr = transitions(json.loads(open(path).read())["points"])
    if len(tr) < 20:
        print(f"{game:6} too few transitions"); continue
    acts = [a for a, _ in tr]
    deltas = [d for _, d in tr]

    silent = float(np.mean([d == "" for d in deltas]))
    sizes = [len(d.split()) for d in deltas if d]
    uniq = len(set(deltas))

    empty_f1, _ = score([""] * len(deltas), deltas)

    # repeat: this action's previous effect (causal - past only)
    seen, rep = {}, []
    for a, d in tr:
        rep.append(seen.get(a, ""))
        seen[a] = d
    repeat_f1, repeat_exact = score(rep, deltas)

    floor = max(empty_f1, repeat_f1)
    headroom = 1.0 - floor
    if silent > 0.9:
        verdict = "DEAD (almost nothing ever changes)"
    elif repeat_f1 > 0.9:
        verdict = "TRIVIAL (lookup table)"
    elif headroom < 0.25:
        verdict = "low headroom"
    else:
        verdict = "USABLE"
    print(f"{game:6} {len(tr):>4} {silent:>7.2f} {np.mean(sizes) if sizes else 0:>8.1f} "
          f"{uniq:>6} {empty_f1:>9.3f} {repeat_f1:>10.3f} {headroom:>9.3f}  {verdict}")
    rows[game] = {"n": len(tr), "silent": silent, "uniq_deltas": uniq,
                  "empty_f1": empty_f1, "repeat_f1": repeat_f1,
                  "repeat_exact": repeat_exact, "headroom": headroom,
                  "verdict": verdict}

out = f"results/screen/predict_screen_s{SEED}_n{STEPS}.json"
open(out, "w").write(json.dumps(rows, indent=1))
for v in ["USABLE", "low headroom", "TRIVIAL (lookup table)", "DEAD (almost nothing ever changes)"]:
    names = [g for g, r in rows.items() if r["verdict"] == v]
    print(f"\n{v} ({len(names)}): {names}")
