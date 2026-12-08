"""Single frozen retrospective (docs/iv/llm-abstraction-spec.md) on the V7 trace.

Builds the anonymized evidence packet the frozen learner could have produced
blind, checks the factorisation-failure trigger, runs the exhaustive DSL
enumeration baseline, and applies the frozen 60/40 held-out verifier.
No ground-truth access; trace only.
"""
from __future__ import annotations

import collections
import itertools
import json

import numpy as np

AV = 7
VARS = [(1, 1), (1, 2), (2, 8), (8, 8)]      # frozen learner's control variables
PREC = 0.8
GAIN = 0.2


def build_evidence():
    calls = json.load(open("results/iv/heldout7_trace.json"))
    G = np.load("results/iv/heldout7_trace.npz")["grids"]
    N = len(calls)
    DIRS = {1: (0, -1), 2: (1, 0), 3: (0, 1), 4: (-1, 0)}
    under = {}
    occ_entry = {}
    H, W = G.shape[1:]
    for y in range(H):
        for x in range(W):
            v = int(G[0][y, x])
            if v != AV:
                under[(y, x)] = v
    episode = 0
    events = []          # (eid, episode, parent_tuple, success)

    def tup():
        return tuple(under.get(c) for c in VARS)

    for i in range(1, N):
        g0, g1 = G[i - 1], G[i]
        if calls[i]["op"] == "reset":
            episode += 1
            occ_entry.clear()
        pre = tup()
        # gate entry attempts (before masked update)
        if calls[i]["op"] == "step":
            ys, xs = np.where(g0 == AV)
            if len(ys) == 1:
                p0 = (int(ys[0]), int(xs[0]))
                d = DIRS.get(calls[i]["aid"])
                if d:
                    tgt = (p0[0] + d[0], p0[1] + d[1])
                    ys2, xs2 = np.where(g1 == AV)
                    p1 = (int(ys2[0]), int(xs2[0])) if len(ys2) == 1 else p0
                    if tgt == (7, 6):
                        events.append(("e2", episode, pre, p1 == tgt))
                    if tgt == (3, 11):
                        events.append(("e3", episode, pre, p1 == tgt))
        # masked update + seal-write departures
        ys, xs = np.where(g0 != g1)
        for y, x in zip(ys.tolist(), xs.tolist()):
            cell = (y, x)
            v0, v1 = int(g0[y, x]), int(g1[y, x])
            if v1 == AV:
                occ_entry[cell] = under.get(cell)
                continue
            if v0 == AV:
                entry = occ_entry.pop(cell, None)
                if cell == (2, 8) and entry == 8 and calls[i]["op"] == "step":
                    events.append(("e1", episode, pre, v1 == 9))
                under[cell] = v1
                continue
            under[cell] = v1
    return events, episode + 1


def precision_table(events, eid, keyfn):
    """success/total per key for one event id."""
    t = collections.defaultdict(lambda: [0, 0])
    for e, _ep, tup_, s in events:
        if e != eid:
            continue
        k = keyfn(tup_)
        t[k][1] += 1
        if s:
            t[k][0] += 1
    return t


def best_predictor(events, eid, idxs):
    """Best precision achievable predicting `eid` from the given variable
    index subset (support >= 3, or rare-event clause: >=2 succ, 0 fail)."""
    t = precision_table(events, eid, lambda tp: tuple(tp[i] for i in idxs))
    best = 0.0
    bk = None
    for k, (s, n) in t.items():
        ok = (n >= 3 and s / n >= best) or (s >= 2 and s == n)
        if ok and (n and s / n > best):
            best = s / n
            bk = k
    return best, bk, t


def main():
    events, n_ep = build_evidence()
    counts = collections.Counter(e[0] for e in events)
    succ = collections.Counter(e[0] for e in events if e[3])
    print(f"episodes: {n_ep}; events: " +
          ", ".join(f"{k}={succ[k]}/{counts[k]}" for k in sorted(counts)))
    split = int(0.6 * n_ep)
    train = [e for e in events if e[1] < split]
    held = [e for e in events if e[1] >= split]
    print(f"split at episode {split}: train events "
          f"{collections.Counter((e[0], e[3]) for e in train)}")
    print(f"held-out events {collections.Counter((e[0], e[3]) for e in held)}")

    eids = sorted(counts)
    nv = len(VARS)
    # trigger: some event lacks a single-variable predictor at PREC but has a
    # multi-variable tuple reaching PREC (train evidence)
    trig = []
    for eid in eids:
        singles = max(best_predictor(train, eid, (i,))[0] for i in range(nv))
        multi = max(best_predictor(train, eid, c)[0]
                    for r in (2, 3) for c in itertools.combinations(range(nv), r))
        if singles < PREC and multi >= PREC and counts[eid] >= 3:
            trig.append((eid, round(singles, 2), round(multi, 2)))
    print(f"\nTRIGGER: {'FIRED ' + str(trig) if trig else 'not fired'}")

    # exhaustive DSL enumeration (parents <= 3): score on train, verify on held
    proposals = []
    n_comb = 0
    for r in (2, 3):
        for c in itertools.combinations(range(nv), r):
            n_comb += 1
            gains_t, claimed = {}, []
            for eid in eids:
                s1 = max(best_predictor(train, eid, (i,))[0] for i in c)
                sj, _k, tt = best_predictor(train, eid, c)
                if sj - s1 >= GAIN and sj >= PREC:
                    claimed.append(eid)
                    gains_t[eid] = sj - s1
            if len(claimed) < 2:
                continue
            states = len(precision_table(train, claimed[0],
                                         lambda tp: tuple(tp[i] for i in c)))
            score = sum(gains_t.values()) - 0.1 * (len(c) + min(states, 4))
            proposals.append((score, c, claimed, gains_t))
    print(f"combinations evaluated: {n_comb}")
    if not proposals:
        print("no proposal meets the train bar -> nothing to verify")
        return
    proposals.sort(key=lambda p: (-p[0], len(p[1])))
    score, c, claimed, gains_t = proposals[0]
    print(f"\nBEST TRAIN PROPOSAL: parents={[VARS[i] for i in c]} "
          f"claims={claimed} train gains={ {k: round(v,2) for k,v in gains_t.items()} } "
          f"score={score:.2f}")

    # frozen verifier on held-out
    verified = []
    for eid in claimed:
        s1 = max(best_predictor(held, eid, (i,))[0] for i in c)
        sj, key, tt = best_predictor(held, eid, c)
        # rare-event clause / precision & counterexample checks
        stats = tt.get(key, [0, 0])
        okprec = (stats[1] >= 3 and sj >= PREC) or \
                 (stats[0] >= 2 and stats[0] == stats[1])
        fails = stats[1] - stats[0]
        ok = okprec and (fails / max(1, stats[1]) <= 0.2) and (sj - s1 >= GAIN)
        verified.append((eid, ok, round(sj, 2), round(s1, 2), stats))
        print(f"  held-out {eid}: joint={sj:.2f}@{key}(n={stats[1]}) "
              f"single={s1:.2f} -> {'ACCEPT' if ok else 'reject'}")
    n_ok = sum(1 for _e, ok, *_ in verified if ok)
    print(f"\nVERDICT: {'ACCEPTED' if n_ok >= 2 else 'REJECTED'} "
          f"({n_ok}/{len(verified)} events verified; needs >=2)")


if __name__ == "__main__":
    main()
