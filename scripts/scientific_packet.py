"""Deterministic scientific-packet + candidate generation over a ConsAgent
(docs/iv/hybrid-prereg.md).  The model receives ANSWERS - contrasts, nulls,
counterexamples, remote effects, control, reachability, progress - plus 2-5
deterministically generated candidates.  Nothing here consults ground truth.
"""
from __future__ import annotations

import collections

import numpy as np


def _cellvar(k):
    return isinstance(k, tuple) and len(k) == 2 and not isinstance(k[0], str)


def gen_candidates(ag, cap=5):
    """Deterministic candidate set: [{id, text, directive}] ordered by a
    stable priority (progress-referenced first, then ledger value, then
    unexplained-object probes, then reset)."""
    out = []
    # standing persistent progress x adopted conditional gates -> crossing
    standing = []
    for var, st in ag.vstats.items():
        if not st["act"] or not _cellvar(var):
            continue
        if ag.classify(var).startswith("persistent"):
            s0 = st["start"].most_common(1)
            cur = ag._ctx_val(var)
            if s0 and cur is not None and cur != s0[0][0]:
                standing.append((var, cur))
    for val in sorted(ag.entry_obs, key=repr):
        ec = ag.entry_cond(val)
        if ec is None:
            continue
        tag = " WHILE persistent progress stands" if standing else ""
        out.append({"id": f"cross_{val}",
                    "text": f"cross the conditional gate value {val} "
                            f"(condition {ec}) and explore beyond{tag}",
                    "directive": {"kind": "cross", "value": val}})
    # top ledger candidates (incl. parked/sleeping)
    rows = []
    for k, o in ag.options.items():
        if o.certified or o.outcome[0] == "MOVE" or o.useful:
            continue
        if o.successes < 1:
            continue
        row = ag.cands.get(k, {})
        rows.append((o.successes, k, o, row))
    rows.sort(key=lambda r: (-r[0], repr(r[1])))
    for _s, k, o, row in rows[:2]:
        hy = row.get("hypo")
        out.append({"id": f"test_{abs(hash(repr(k))) % 997}",
                    "text": f"deliberately test {o.outcome} (kind {o.kind}, "
                            f"target value {o.tval}) under hypothesis "
                            f"{hy if hy else 'none yet'}",
                    "directive": {"kind": "test_opt", "key": k}})
    # unexplained interesting values: many stored nulls, zero effects
    seen_vals = collections.Counter()
    for sig, d in ag.nulls.items():
        seen_vals[sig[1]] += d["n"]
    effect_vals = {o.tval for o in ag.options.values() if o.tval is not None}
    for v, n in seen_vals.most_common(3):
        if v in effect_vals:
            continue
        out.append({"id": f"probe_{v}",
                    "text": f"re-probe value {v} tiles (all {n} stored "
                            f"interactions were null so far) under contexts "
                            f"not yet tried",
                    "directive": {"kind": "probe_value", "value": v}})
    out.append({"id": "reset",
                "text": "voluntary reset and replay the known prefix",
                "directive": {"kind": "reset"}})
    return out[:cap]


def build_packet(ag, trigger, candidates):
    L = []
    G = ag.G
    m = ag.mover
    p = ag.mover_pos()
    L.append("STATE: grid %dx%d; mover colour %s at %s; actions used %d; "
             "levels %d; resets so far %d."
             % (G.shape[0], G.shape[1], m, p, ag.steps_seen, ag.level,
                getattr(ag, "resets_n", 0)))
    vals = sorted(set(int(v) for v in np.unique(G)))
    L.append("VALUES on board: %s." % vals)
    L.append("EVENT/TRIGGER: %s" % trigger)
    # CONTRAST + COUNTEREXAMPLES for top uncertified options
    cx = []
    for k, o in ag.options.items():
        if o.certified or o.outcome[0] == "MOVE" or o.successes < 1:
            continue
        succ = o.succ_ctx[-1] if o.succ_ctx else {}
        sig_nulls = []
        for sig, d in ag.nulls.items():
            if sig[1] == o.tval:
                for ctx, (n, _t) in list(d["ctxs"].items())[:4]:
                    sig_nulls.append((dict(ctx), n))
        cx.append("  %s: last success context %s; stored null contexts %s"
                  % (o.outcome, {str(a): b for a, b in succ.items()},
                     [({str(a): b for a, b in c.items()}, n)
                      for c, n in sig_nulls[:4]]))
    L.append("CONTRAST (uncertified transitions):\n"
             + ("\n".join(cx[:4]) if cx else "  none yet"))
    rej = [k for k, v in ag.resolved.items() if v == "rejected"]
    L.append("COUNTEREXAMPLES: %d hypotheses already screen-rejected against "
             "stored negatives%s"
             % (len(rej), (": " + "; ".join(str(r) for r in rej[:3])) if rej
                else "."))
    # REMOTE
    rem = []
    for z, cnt in ag.actu.items():
        groups = collections.Counter()
        for sg, n in cnt.items():
            if sg is not None:
                groups[(sg[0], sg[1])] += n
        if groups:
            (gk, gv), n = max(groups.items(), key=lambda kv: kv[1])
            rem.append("  cell %s changes attributed to %s value-%s "
                       "interactions %d/%d times (no-interaction changes: %d)"
                       % (z, gk, gv, n, sum(cnt.values()), cnt[None]))
    L.append("REMOTE EFFECTS:\n" + ("\n".join(rem[:4]) if rem else "  none"))
    # CONTROL
    prod = [f"  {o.outcome} via {o.kind}({o.tval}) - {o.successes} successes"
            + (" [certified]" if o.certified else "")
            for o in sorted(ag.options.values(), key=lambda x: -x.successes)
            if o.outcome[0] in ("D", "Z")][:6]
    L.append("CONTROL (known transitions):\n"
             + ("\n".join(prod) if prod else "  none"))
    # REACHABILITY
    ecs = [f"  value {v} enterable iff {ag.entry_cond(v)}"
           for v in sorted(ag.entry_obs, key=repr)
           if ag.entry_cond(v) is not None]
    L.append("REACHABILITY:\n" + ("\n".join(ecs) if ecs else
                                  "  no conditional edges adopted"))
    # PROGRESS
    prog = []
    for var, st in ag.vstats.items():
        if not st["act"] or not _cellvar(var):
            continue
        cls = ag.classify(var)
        if cls.startswith("persistent"):
            s0 = st["start"].most_common(1)
            cur = ag._ctx_val(var)
            mark = " << STANDS OFF ITS START VALUE NOW" \
                if (s0 and cur is not None and cur != s0[0][0]) else ""
            prog.append(f"  {var}: {cls}, start {s0[0][0] if s0 else '?'}, "
                        f"current {cur}{mark}")
    L.append("PROGRESS (persistent variables):\n"
             + ("\n".join(prog) if prog else "  none"))
    L.append("CANDIDATES:\n" + "\n".join(
        f"  {c['id']}: {c['text']}" for c in candidates))
    L.append("OPEN QUESTION: which single candidate should the next ~80 "
             "actions pursue? (You may answer OTHER only with a motivating "
             "observation from the evidence above.)")
    return "\n\n".join(L)
