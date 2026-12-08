"""Oracle check: is the probe question answerable AT ALL from the given context?

Four rungs (2B-27B) score ~zero predictive skill on "will this action change the
board?". Two explanations are indistinguishable from the model scores alone:
  (a) the models are too weak, or
  (b) the question carries no learnable signal in the context we supply,
      in which case the instrument measures nothing and the ladder is moot.

This separates them WITHOUT any model, by asking how well the question can be
answered by predictors that get the same information (or more):

  trivial   always predict the majority class            (the floor)
  history   causal, no vision: what did THIS action do   (online, past only)
            last time in this episode?
  learned   regularised logistic regression / shallow tree on grid + action +
            history features. Scored under BLOCKED (contiguous) CV, not
            leave-one-out: probe points are a time series, so a held-out frame
            has near-duplicate neighbours in the training set and LOO is
            optimistic (ls20: LOO +0.544 vs blocked +0.345). LOO is printed
            alongside only to show the size of that gap.
  in-sample same model fit and scored on all points        (can the features
            separate the classes at all? a ceiling, not a claim)

If `learned` cannot beat `trivial`, explanation (b) holds and the probe design
is at fault, not the ladder.

Usage: uv run python scripts/oracle_check.py [game ...]
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "src")
from arc_action_economy.metrics import direction_metrics

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

GAMES = sys.argv[1:] or ["ls20", "ft09", "tn36"]
REC = {g: pathlib.Path(f"results/probes_{g}_s1_n40.json") for g in GAMES}


def featurise(points):
    """Features available to the model in its prompt: the frame, the action,
    and the transitions so far. No outcome leakage — history uses past only."""
    names = sorted({p["executed"]["name"] for p in points})
    X, y = [], []
    seen: dict[str, list[int]] = {}
    for p in points:
        g = np.asarray(p["grid"])
        act = p["executed"]["name"]
        hist = seen.get(act, [])
        row = [
            *[1.0 if act == n else 0.0 for n in names],      # which action
            *[float((g == c).sum()) for c in range(16)],      # colour histogram
            float(len(np.unique(g))),                          # distinct colours
            float(p["step"]),                                  # time index
            float(len(hist)),                                  # times tried
            float(sum(hist) / len(hist)) if hist else 0.5,     # its hit rate so far
            float(hist[-1]) if hist else 0.5,                  # what it did last time
        ]
        X.append(row)
        y.append(bool(p["actual_changed"]))
        seen.setdefault(act, []).append(int(bool(p["actual_changed"])))
    return np.array(X, float), np.array(y, bool)


def loo(make, X, y):
    """Leave-one-out CV. Degenerate folds (one class) fall back to that class."""
    pred = []
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        if len(np.unique(y[m])) < 2:
            pred.append(bool(y[m][0])); continue
        clf = make().fit(X[m], y[m])
        pred.append(bool(clf.predict(X[i:i + 1])[0]))
    return list(zip(pred, list(y)))


def blocked(make, X, y, folds=5):
    """Contiguous-block CV — the honest split for a temporally ordered episode."""
    pred = [None] * len(y)
    for b in np.array_split(np.arange(len(y)), folds):
        m = np.ones(len(y), bool); m[b] = False
        if len(np.unique(y[m])) < 2:
            for i in b: pred[i] = bool(y[m][0])
            continue
        clf = make().fit(X[m], y[m])
        for i, v in zip(b, clf.predict(X[b])): pred[i] = bool(v)
    return list(zip(pred, [bool(v) for v in y]))


def history_causal(points):
    """Online, vision-free: predict what this action did last time; else majority."""
    seen: dict[str, list[int]] = {}
    out, run = [], []
    for p in points:
        act = p["executed"]["name"]; hist = seen.get(act, [])
        if hist:
            guess = sum(hist) / len(hist) >= 0.5
        else:
            guess = (sum(run) / len(run) >= 0.5) if run else True
        actual = bool(p["actual_changed"])
        out.append((bool(guess), actual))
        seen.setdefault(act, []).append(int(actual)); run.append(int(actual))
    return out


MODELS = {
    "logreg": lambda: LogisticRegression(max_iter=2000, C=0.5),
    "tree3": lambda: DecisionTreeClassifier(max_depth=3, random_state=0),
}

print(f"{'game':6} {'predictor':12} {'n':>3} {'acc':>6} {'trivial':>8} "
      f"{'lift':>7} {'bal':>6} {'mcc':>7}")
summary = {}
for g in GAMES:
    if not REC[g].exists():
        print(f"{g}: no recording"); continue
    pts = json.loads(REC[g].read_text())["points"]
    pos = sum(p["actual_changed"] for p in pts)
    # A cell with a handful of positives cannot measure skill at all — print it
    # first so no table below is read as a measurement when it is noise.
    print(f"{g}: {pos}/{len(pts)} positives"
          f"{'   <-- TOO FEW: not measurable' if min(pos, len(pts) - pos) < 8 else ''}")
    X, y = featurise(pts)
    rows = [("trivial", [(bool(y.mean() >= .5), bool(v)) for v in y]),
            ("history", history_causal(pts))]
    for name, make in MODELS.items():
        rows.append((f"{name}-blocked", blocked(make, X, y)))
        rows.append((f"{name}-LOO", loo(make, X, y)))
        clf = make().fit(X, y)
        rows.append((f"{name}-insample", list(zip([bool(v) for v in clf.predict(X)],
                                                  [bool(v) for v in y]))))
    for name, pairs in rows:
        m = direction_metrics(pairs)
        print(f"{g:6} {name:12} {m['n']:>3} {m['accuracy']:>6.3f} "
              f"{m['trivial_baseline']:>8.3f} {m['lift']:>+7.3f} "
              f"{str(m['balanced_accuracy']):>6} {m['mcc']:>+7.3f}")
        summary.setdefault(name, []).append(m["mcc"])
    print()

print("mean MCC across games (per-game unit, per F7/F9):")
for name, v in summary.items():
    print(f"  {name:14} {sum(v)/len(v):+.3f}")
print("\nLLM rungs for comparison (from F9): r1 +0.107  r2 +0.027  r3 +0.037  r4 -0.023")
