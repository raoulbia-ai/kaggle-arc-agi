"""Shared fidelity metrics (F3): raw accuracy is uninterpretable without the
base rate, because the board changes ~80% of the time — a model that always
says "it will change" scores ~0.8 while knowing nothing.

Every fidelity number reported anywhere must come from here, so the agent's
live probe summary and the offline cell analyzer cannot drift apart.
"""

from __future__ import annotations


def direction_metrics(pairs: list[tuple[bool, bool]]) -> dict:
    """pairs: (predicted_changed, actual_changed).

    Returns raw accuracy plus the three numbers that make it interpretable:
      base_rate         — fraction of transitions that actually changed
      trivial_baseline  — accuracy of always predicting the majority class
      lift              — accuracy - trivial_baseline (negative = worse than
                          a constant predictor; F3 found exactly this)
      balanced_accuracy — mean of sensitivity and specificity (chance = 0.5)
      mcc               — Matthews correlation (chance = 0.0, robust to skew)
    """
    n = len(pairs)
    if not n:
        return {"n": 0}

    tp = sum(1 for p, a in pairs if p and a)
    tn = sum(1 for p, a in pairs if not p and not a)
    fp = sum(1 for p, a in pairs if p and not a)
    fn = sum(1 for p, a in pairs if not p and a)

    accuracy = (tp + tn) / n
    base_rate = (tp + fn) / n
    trivial = max(base_rate, 1 - base_rate)

    # Balanced accuracy is undefined for a class that never occurs; fall back
    # to the available half rather than silently reporting 0.5.
    sens = tp / (tp + fn) if (tp + fn) else None
    spec = tn / (tn + fp) if (tn + fp) else None
    if sens is not None and spec is not None:
        balanced = (sens + spec) / 2
    else:
        balanced = sens if sens is not None else spec

    denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = ((tp * tn - fp * fn) / denom) if denom else 0.0

    return {
        "n": n,
        "accuracy": round(accuracy, 3),
        "base_rate": round(base_rate, 3),
        "trivial_baseline": round(trivial, 3),
        "lift": round(accuracy - trivial, 3),
        "balanced_accuracy": round(balanced, 3) if balanced is not None else None,
        "mcc": round(mcc, 3),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def mean_or_none(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(float(sum(vals)) / len(vals), 3) if vals else None
