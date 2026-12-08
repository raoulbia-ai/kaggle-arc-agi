"""Screen every available game for whether the probe question is MEASURABLE.

F10: two of the three games we spent ~9 GPU-hours on had 3 and 4 positive
events in 40 probe points — no estimator can measure skill from that. This
screens all games first, model-free (engine + CPU only), so GPU time only ever
goes to games where the question can actually be answered.

A game passes if:
  * both outcomes occur often enough (>= MIN_MINORITY of the rarer class), and
  * a model-free baseline finds real signal (blocked-CV MCC > 0.1), which shows
    the question is answerable rather than merely balanced.

Usage: OPERATION_MODE=OFFLINE uv run python scripts/screen_games.py [steps] [seed]
"""
import json, pathlib, sys, time
import numpy as np

sys.path.insert(0, "src")
from arc_agi import Arcade, OperationMode
from arc_action_economy.metrics import direction_metrics
from arc_action_economy.probe_record import record_episode
from sklearn.linear_model import LogisticRegression

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 80
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
MIN_MINORITY = 8

games = sorted(p.name for p in pathlib.Path("environment_files").iterdir() if p.is_dir())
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
    """Contiguous blocks — probe points are a time series, so LOO leaks (F10)."""
    pred = [None] * len(y)
    for b in np.array_split(np.arange(len(y)), folds):
        m = np.ones(len(y), bool); m[b] = False
        if len(np.unique(y[m])) < 2:
            for i in b: pred[i] = bool(y[m][0])
            continue
        clf = LogisticRegression(max_iter=2000, C=0.5).fit(X[m], y[m])
        for i, v in zip(b, clf.predict(X[b])): pred[i] = bool(v)
    return list(zip(pred, [bool(v) for v in y]))


print(f"screening {len(games)} games, {STEPS} steps, seed {SEED} — no model used\n")
print(f"{'game':6} {'pts':>4} {'base':>6} {'minority':>9} {'trivial':>8} {'mcc':>7}  verdict")
rows = []
for g in games:
    t0 = time.monotonic()
    try:
        arc = Arcade(operation_mode=OperationMode.OFFLINE)
        rec_path = out / f"probes_{g}_s{SEED}_n{STEPS}.json"
        if rec_path.exists():
            rec = json.loads(rec_path.read_text())
        else:
            rec = record_episode(arc, g, steps=STEPS, seed=SEED)
            rec_path.write_text(json.dumps(rec))
        pts = rec["points"]
        y = [bool(p["actual_changed"]) for p in pts]
        minority = min(sum(y), len(y) - sum(y))
        if minority < MIN_MINORITY:
            print(f"{g:6} {len(pts):>4} {sum(y)/len(y):>6.3f} {minority:>9} "
                  f"{'-':>8} {'-':>7}  DEAD (too few of the rarer outcome)")
            rows.append((g, len(pts), sum(y)/len(y), minority, None, "dead")); continue
        X, yy = featurise(pts)
        m = direction_metrics(blocked(X, yy))
        ok = m["mcc"] > 0.1
        print(f"{g:6} {len(pts):>4} {sum(y)/len(y):>6.3f} {minority:>9} "
              f"{m['trivial_baseline']:>8.3f} {m['mcc']:>+7.3f}  "
              f"{'USABLE' if ok else 'balanced but no signal'}  ({time.monotonic()-t0:.0f}s)")
        rows.append((g, len(pts), sum(y)/len(y), minority, m["mcc"], "usable" if ok else "nosignal"))
    except Exception as e:
        print(f"{g:6} {'-':>4} error: {type(e).__name__}: {str(e)[:70]}")
        rows.append((g, 0, None, 0, None, f"error:{type(e).__name__}"))

(out / f"screen_s{SEED}_n{STEPS}.json").write_text(json.dumps(rows, indent=1))
usable = [r for r in rows if r[5] == "usable"]
print(f"\nUSABLE: {len(usable)}/{len(games)} -> {[r[0] for r in usable]}")
print(f"dead (unmeasurable): {[r[0] for r in rows if r[5]=='dead']}")
print(f"balanced but no baseline signal: {[r[0] for r in rows if r[5]=='nosignal']}")
