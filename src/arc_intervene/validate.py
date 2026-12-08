"""IV-1 withheld sequential validation (design-spec section 4, F62 discipline).

A CANDIDATE event rule is VALIDATED only after N_VALIDATION pre-logged predictions at
states the event family has NEVER OBSERVED, all correct.  Any miss demotes (the miss is
absorbed as evidence - the v1 livelock fix).  Conditional rules validate on both
predicted sides when the pool allows it.
"""
from __future__ import annotations

from .operators import N_VALIDATION, rule_predict_side


def validation_targets(ef, pool_feats):
    """Fresh states for validating event family ef, balanced by predicted side for cond
    rules.  pool_feats: {state_key: feats}."""
    fresh = [(k, f) for k, f in pool_feats.items() if k not in ef.obs]
    if ef.rule and ef.rule[0] == "sound":
        sep = ef.rule[1]
        return [kf for kf in fresh if rule_predict_side(sep, kf[1])]
    if ef.rule and ef.rule[0] == "cond":
        sep = ef.rule[1]
        s1 = [kf for kf in fresh if rule_predict_side(sep, kf[1])]
        s0 = [kf for kf in fresh if not rule_predict_side(sep, kf[1])]
        out, i = [], 0
        while i < len(s0) or i < len(s1):
            if i < len(s1):
                out.append(s1[i])
            if i < len(s0):
                out.append(s0[i])
            i += 1
        return out
    fresh.sort(key=lambda kf: len(kf[0][1]))       # cheapest prefixes first
    return fresh


def run_validation(ef, targets, events_of, log=lambda *a: None):
    """Sequential pre-logged predictions.  events_of(state_key) runs the twin pair and
    returns the observed event SET (None = untestable there, skipped).
    Returns True iff ef reached VALIDATED."""
    correct = 0
    for state_key, feats in targets:
        if ef.status != "CANDIDATE":
            return False
        pred = ef.predict(feats)
        if pred is None:
            continue
        fx = events_of(state_key)
        if fx is None:
            continue
        actual = ef.event in fx
        ok = actual == pred
        ef.val_log.append({"state": str(state_key), "predicted": pred, "ok": ok})
        ef.add(state_key, feats, actual)           # absorbs; demotes CANDIDATE on miss
        if not ok:
            log(f"    validation MISS {ef.action_sig}/{ef.event}: demoted (d={ef.demotions})")
            return False
        correct += 1
        if correct >= N_VALIDATION:
            ef.status = "VALIDATED"
            log(f"    VALIDATED {ef.action_sig} event {ef.event} rule={ef.rule}")
            return True
    return False
