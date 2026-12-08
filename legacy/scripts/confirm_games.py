"""Certify screened games across seeds — the screen selects, this confirms.

F10 was written up from a single 40-point fit and had to be corrected the same
day when doubling the data flipped its sign. So a one-seed screen (F11) may
name candidates but must not certify them. This re-runs the same model-free
check over several independent seeds and longer episodes, and reports the
SPREAD, not just the mean: a game only qualifies if it is measurable on every
seed, not on average.

Usage: OPERATION_MODE=OFFLINE uv run python scripts/confirm_games.py [steps] [seed,seed,...] [game,...]
"""
import json, pathlib, statistics, sys
import numpy as np

sys.path.insert(0, "src")
from arc_agi import Arcade, OperationMode
from arc_action_economy.metrics import direction_metrics
from arc_action_economy.probe_record import record_episode
from sklearn.linear_model import LogisticRegression

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 120
SEEDS = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 3]
GAMES = (sys.argv[3].split(",") if len(sys.argv) > 3
         else sorted(p.name for p in pathlib.Path("environment_files").iterdir() if p.is_dir()))
MIN_MINORITY = 8
out = pathlib.Path("results/screen"); out.mkdir(parents=True, exist_ok=True)


def featurise(points):
    names = sorted({p["executed"]["name"] for p in points})
    X, y, seen = [], [], {}
    for p in points:
        g = np.asarray(p["grid"]); act = p["executed"]["name"]; h = seen.get(act, [])
        X.append([*[1.0 if act == n else 0.0 for n in names],
                  *[float((g == c).sum()) for c in range(16)],
                  float(len(np.unique(g))), float(len(h)),
                  float(sum(h) / len(h)) if h else .5, float(h[-1]) if h else .5])
        y.append(bool(p["actual_changed"]))
        seen.setdefault(act, []).append(int(bool(p["actual_changed"])))
    return np.array(X, float), np.array(y, bool)


def blocked(X, y, folds=5):
    pred = [None] * len(y)
    for b in np.array_split(np.arange(len(y)), folds):
        m = np.ones(len(y), bool); m[b] = False
        if len(np.unique(y[m])) < 2:
            for i in b: pred[i] = bool(y[m][0])
            continue
        clf = LogisticRegression(max_iter=2000, C=0.5).fit(X[m], y[m])
        for i, v in zip(b, clf.predict(X[b])): pred[i] = bool(v)
    return list(zip(pred, [bool(v) for v in y]))


print(f"{len(GAMES)} games x seeds {SEEDS} x {STEPS} steps — no model used\n")
print(f"{'game':6} " + " ".join(f"{'s'+str(s):>16}" for s in SEEDS) +
      f" {'mean':>7} {'min':>7} {'verdict':>10}")
rows = {}
for g in GAMES:
    cells = []
    for s in SEEDS:
        try:
            rp = out / f"probes_{g}_s{s}_n{STEPS}.json"
            rec = (json.loads(rp.read_text()) if rp.exists()
                   else record_episode(Arcade(operation_mode=OperationMode.OFFLINE), g,
                                       steps=STEPS, seed=s))
            if not rp.exists(): rp.write_text(json.dumps(rec))
            pts = rec["points"]; y = [bool(p["actual_changed"]) for p in pts]
            minority = min(sum(y), len(y) - sum(y))
            if minority < MIN_MINORITY:
                cells.append((minority, None)); continue
            X, yy = featurise(pts)
            cells.append((minority, direction_metrics(blocked(X, yy))["mcc"]))
        except Exception as e:
            cells.append((0, None))
    mccs = [c[1] for c in cells if c[1] is not None]
    if len(mccs) < len(SEEDS):
        verdict = "UNSTABLE" if mccs else "DEAD"
    elif min(mccs) > 0.55:
        verdict = "too easy"
    elif min(mccs) > 0.10:
        verdict = "CERTIFIED"
    else:
        verdict = "no signal"
    cellstr = " ".join(f"{'n='+str(c[0]):>7}/{('%+.2f' % c[1]) if c[1] is not None else '  --':>7}"
                       for c in cells)
    print(f"{g:6} {cellstr} "
          f"{statistics.mean(mccs) if mccs else float('nan'):>+7.3f} "
          f"{min(mccs) if mccs else float('nan'):>+7.3f} {verdict:>10}")
    rows[g] = {"cells": [[c[0], c[1]] for c in cells], "verdict": verdict,
               "mean_mcc": statistics.mean(mccs) if mccs else None,
               "min_mcc": min(mccs) if mccs else None}

(out / f"confirm_n{STEPS}_seeds{'-'.join(map(str, SEEDS))}.json").write_text(json.dumps(rows, indent=1))
for v in ["CERTIFIED", "too easy", "UNSTABLE", "no signal", "DEAD"]:
    names = [g for g, r in rows.items() if r["verdict"] == v]
    print(f"\n{v} ({len(names)}): {names}")
