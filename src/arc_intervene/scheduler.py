"""IV-2 unified experiment scheduler (redesign, 2026-09-02).

Replaces the four interacting selection heuristics (boundary requests + request-driven
construction + phase-residue coverage + novelty alternation) with ONE demand queue and
ONE supply mechanism.

A demand is "obtain a fresh tested state satisfying P":
  RULE  (priority 0/1 alternating): an event family asked for one side of its candidate
        condition; P = predicted side of a separator, state unseen by that family.
  COV   (priority 1/0 alternating): context coverage; P = mover adjacent to colour c
        with prefix length congruent to r mod 4 (phase residue).
  NOVEL (priority 2, always last): any untested pool state, breadth/depth alternating,
        unseen grid hashes first.

Supply order for every demand: (1) an untested pool state already satisfying P;
(2) synthesis - BFS transport to a goal cell adjacent to the target colour plus an
in-place delay, the ONE generator shared by all demand kinds.  A demand whose supply
fails sleeps until the movement-rule signature changes (one retry rule for everything).

Rule and coverage priorities ALTERNATE per round so neither can starve the other.
"""
from __future__ import annotations

import numpy as np

from .twins import bg_colour, ReplayDivergence
from .operators import features, rule_predict_side, invert_event
from .transport import (mover_colour, move_ops, bfs_steps, delay_steps,
                        adjacent_cells, mover_pos, inert_sigs, dkey)

MAX_SAME_HASH = 3
SYN_TRIES = 6             # synthesis candidates examined per demand per round
FAIL_CAP = 2              # supply failures before a demand sleeps


def ops_signature(ops):
    return hash(tuple(sorted((repr(k), repr(v[2].rule), v[2].status)
                             for k, v in ops.items())))


def target_colour_of(sep, mover):
    for (k, _op, _v) in sep:
        if k.startswith("d") and "_" in k[1:]:
            try:
                a, b = (int(x) for x in k[1:].split("_"))
            except ValueError:
                continue
            if mover in (a, b):
                return b if a == mover else a
    return None


def interactable_colours(G0, mover):
    bg = bg_colour(G0)
    return sorted(c for c in {int(v) for v in np.unique(G0)}
                  if c not in (bg, mover) and 0 < int((G0 == c).sum()) <= 64)


# ------------------------------------------------------------------ demands
def collect_demands(ag, mover, ops):
    """[(priority, key, kind, payload)] for the current level, unsatisfied only.
    The three kinds ROTATE priority per round (rule -> coverage -> novelty -> ...):
    strict preemption starves whichever engine a given game doesn't need first -
    click-heavy games live on novelty, relational games on coverage."""
    rot = getattr(ag, "_round", 0) % 3
    prio = {k: (i - rot) % 3 for i, k in enumerate(("side", "cov", "novel"))}
    out = []
    padfam = ag.fams.get(ag.pad)
    pad_events = set(padfam.events) if padfam else set()
    for fam in ag.fams.values():
        for ef in fam.events.values():
            if ef.request:
                if ef.action_sig != ag.pad and invert_event(ef.event) in pad_events:
                    continue      # mirror copy: the pad's own demand covers the mechanism
                _, sep, want = ef.request
                key = ("side", repr(ef.action_sig), repr(ef.event), want)
                n1 = sum(1 for _, pres in ef.obs.values() if pres)
                closeness = min(n1, len(ef.obs) - n1)   # nearest to the 8/side bar wins
                # strategic preference: positive-REWARD demands first (the game's own
                # value signal), then pad-family demands (rare pad-caused mechanisms),
                # then scope refinement of everything else
                strat = 0 if (ef.event[0] == "REWARD" and ef.event[1] == "+") \
                    else (1 if ef.action_sig == ag.pad else 2)
                out.append((prio["side"], key, "side", (ef, sep, want),
                            (strat, -closeness)))
    if mover is not None and len(ops) >= 2:
        G0 = ag.lab.state_grid(())
        for c in interactable_colours(G0, mover):
            for r in range(4):
                if (c, r) not in ag.cov_done:
                    out.append((prio["cov"], ("cov", c, r), "cov", (c, r), (1, 0)))
    out.append((prio["novel"], ("novel",), "novel", None, (1, 0)))
    served = getattr(ag, "demand_served", {})
    # bounded unfairness: a demand may run at most ~3 serves ahead of the least-served
    # (starvation-free); inside a bucket, the family CLOSEST to its adoption bar wins
    out.sort(key=lambda d: (d[0], served.get(d[1], 0) // 3, d[4], repr(d[1])))
    return [d[:4] for d in out]


# ------------------------------------------------------------------ supply
def find_in_pool(ag, pred, exclude_obs_of=None):
    cands = []
    for p, f in ag.pool.items():
        if p in ag.tested:
            continue
        if exclude_obs_of is not None and (ag.level_at, p) in exclude_obs_of.obs:
            continue
        if pred(p, f):
            cands.append(p)
    return min(cands, key=lambda p: (len(p), repr(p))) if cands else None


def synthesize(ag, mover, ops, colour, residue=None, side=None, tries=SYN_TRIES):
    """The one prefix generator: BFS to a cell adjacent to `colour` + in-place delay.
    residue: require total length ≡ residue (mod 4).  side: (sep, want, ef) - the
    arrival state must sit on `want` of `sep` and be unseen by ef.  Registers every
    built state in the pool (a miss is still a new state); returns a hit or None."""
    G0 = ag.lab.state_grid(())
    start = mover_pos(G0, mover)
    inert = ag.delay_units(ops)
    floor = ag.floor_colour(mover, ops)
    examined = 0
    for cell in sorted(adjacent_cells(G0, colour, start, floor=floor)):
        base = bfs_steps(G0, mover, ops, colour, goal_cells={cell}, floor=floor)
        if base is None:
            continue
        if residue is not None:
            e0 = (residue - len(base)) % 4
            es = [e0 + 4 * k for k in range(3)]
        else:
            es = list(range(12))
        for e in es:
            if examined >= tries:
                return None
            if e == 0:
                prefix = base
            else:
                if base != () and base not in ag.lab.prefix_frames:
                    try:
                        ag.lab.state_grid(base)
                    except ReplayDivergence:
                        break
                Gb = ag.lab.state_grid(base)
                delay = delay_steps(Gb, features(Gb, base), mover, ops, e, inert,
                                    floor=floor)
                if delay is None:
                    continue
                prefix = base + delay
            if prefix in ag.tested:
                continue
            if prefix in ag.pool:
                f = ag.pool[prefix]
            else:
                examined += 1
                try:
                    Gp = ag.lab.state_grid(prefix)
                except ReplayDivergence:
                    continue
                f = features(Gp, prefix)
                ag.pool[prefix] = f
                ag.pool_hash[prefix] = hash(Gp.tobytes())
            if f.get(dkey(mover, colour), 99) > 1:
                continue                              # transport model missed
            if residue is not None and len(prefix) % 4 != residue:
                continue
            if side is not None:
                sep, want, ef = side
                if rule_predict_side(sep, f) != want:
                    continue
                if (ag.level_at, prefix) in ef.obs:
                    continue
            return prefix
    return None


def select(ag):
    """The scheduler: serve the highest-priority satisfiable demand."""
    ag._round = getattr(ag, "_round", 0) + 1
    try:
        G0 = ag.lab.state_grid(())
    except Exception:
        G0 = None
    mover = mover_colour(ag.fams, G0)
    ops = move_ops(ag.fams, mover) if mover is not None else {}
    sig = ops_signature(ops)
    def may_build(key):
        # synthesis (expensive: real env actions) sleeps per-demand after FAIL_CAP
        # failures until the movement rules change; pool scans stay free always
        att, at_sig, _ = ag.demand_fail.get(key, (0, None, -1))
        return not (att >= FAIL_CAP and at_sig == sig)

    for prio, key, kind, payload in collect_demands(ag, mover, ops):
        prefix = None
        if kind == "side":
            ef, sep, want = payload
            prefix = find_in_pool(
                ag, lambda p, f: rule_predict_side(sep, f) == want, exclude_obs_of=ef)
            if prefix is None and want == 1 and mover is not None and len(ops) >= 2 \
                    and may_build(key):
                n1 = sum(1 for _, pres in ef.obs.values() if pres)
                if n1 < 3:
                    # a separator fitted on 1-2 positives is noise: sweep phase residues
                    # at the EVENT'S OWN colour instead of trusting it
                    tc = ef.event[0] if isinstance(ef.event[0], int) else None
                    if tc is not None:
                        r = ag.demand_served.get(key, 0) % 4
                        prefix = synthesize(ag, mover, ops, tc, residue=r)
                else:
                    for s2 in getattr(ef, "request_seps", [sep]):
                        tc = target_colour_of(s2, mover)
                        if tc is not None:
                            prefix = synthesize(ag, mover, ops, tc,
                                                side=(sep, want, ef))
                            if prefix is not None:
                                break
        elif kind == "cov":
            c, r = payload
            prefix = find_in_pool(
                ag, lambda p, f: f.get(dkey(mover, c), 99) <= 1 and len(p) % 4 == r)
            if prefix is None and may_build(key):
                prefix = synthesize(ag, mover, ops, c, residue=r)
        else:                                         # novel
            untested = [p for p in ag.pool if p not in ag.tested]
            fresh = [p for p in untested if ag.hashes[ag.pool_hash[p]] == 0]
            pick = None
            if fresh:
                pick = min(fresh, key=lambda p: (len(p), repr(p))) if ag._round % 2 \
                    else max(fresh, key=lambda p: (len(p), repr(p)))
            else:
                dup = [p for p in untested if ag.hashes[ag.pool_hash[p]] < MAX_SAME_HASH]
                pick = min(dup, key=lambda p: (len(p), repr(p))) if dup else None
            return ("family", None, pick) if pick is not None else None
        if prefix is not None:
            ag.demand_fail.pop(key, None)
            ag.demand_served[key] = ag.demand_served.get(key, 0) + 1
            if kind == "side" and payload[0].action_sig != ag.pad:
                return ("pair", payload[0].action_sig, prefix)
            return ("family", None, prefix)
        ag.demand_fail[key] = (ag.demand_fail.get(key, (0, None, -1))[0] + 1, sig,
                               len(ag.pool))
    return None
