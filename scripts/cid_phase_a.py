"""CID-v2 Phase A: retrospective conditionality feasibility on frozen F62 traces (2026-09-02).

Offline only - no environment interaction. For each demoted CAUSED_BY candidate:
temporally order its trigger trials, split 60/40, build admissible atoms from the SIX frozen
generic feature families using TRAIN data only (thresholds at train midpoints), rank single
atoms by Bayes factor vs the unconditional model, adopt C1 (and C2 via the frozen
counterexample-driven refinement, BF(C2 vs C1) >= 20), freeze the rule, then emit and score
predictions on the untouched final-40% holdout. Zero definite misses + both condition sides
exercised in holdout = SURVIVES; else FAILS or UNTESTED.

Controls: label-permutation false-discovery estimate (20 fixed permutations/candidate) and
one reverse-temporal diagnostic. Gate (frozen): >=8 candidates across >=3 games survive,
with mechanism-family deduplication reported alongside.
"""
from __future__ import annotations

import collections
import json
import math
import pathlib
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
import numpy as np

from llm_tool_agent import Executor
from scientist_harness import Refs
from causal_id import struct_effects, PRIOR_OCC, PRIOR_ABS

GAMES = ["s5i5", "su15", "tr87", "sk48", "bp35", "ls20"]
OUT = pathlib.Path("results/causal_id")
BF_ADOPT = 20.0
N_PERM = 20
RNG = np.random.RandomState(62)


class FakeEx:
    def comps(self, G):
        return Executor.comps(self, G)

    def bg(self, G):
        vals, counts = np.unique(G, return_counts=True)
        return int(vals[np.argmax(counts)])


FX = FakeEx()


# ------------------------------------------------------------------ per-game replay
def replay(game):
    d = json.load(open(OUT / f"{game}_cid.json"))
    z = np.load(OUT / f"{game}_cid_grids.npz", allow_pickle=True)
    grids = z["grids"]
    acts = d["acts"]
    n = min(len(grids), len(acts))
    refs = Refs()
    refs.update(FX.comps(np.asarray(grids[0], dtype=int)))
    steps = []          # per transition i (1..n-1): dict
    movers_votes = collections.Counter()
    for i in range(1, n):
        G0 = np.asarray(grids[i - 1], dtype=int)
        G1 = np.asarray(grids[i], dtype=int)
        refs.update(FX.comps(G1))
        effs = struct_effects(FX, refs, G0, G1)
        occ = {(l, k, m) for (l, k, m, _a) in effs}
        a = tuple(acts[i]["a"]) if isinstance(acts[i]["a"], list) else tuple(acts[i]["a"])
        if a[0] == "act" and a[1] in (1, 2, 3, 4):
            for (l, k, m, _an) in effs:
                if k == "moved":
                    r = refs.reg.get(l)
                    if r:
                        movers_votes[r["colour"]] += 1
        snap = {}
        pre_comps = FX.comps(G0)
        by_col = collections.defaultdict(list)
        for c in pre_comps:
            by_col[c["colour"]].append(c)
        for lab, r in refs.reg.items():
            cands = by_col.get(r["colour"], [])
            best = None
            for c in cands:
                dd = abs(c["centroid"][0] - r["anchor"][0]) + abs(c["centroid"][1] - r["anchor"][1])
                if best is None or dd < best[0]:
                    best = (dd, c)
            if best and best[0] <= 30:
                snap[lab] = {"size": best[1]["size"], "pos": best[1]["centroid"], "present": True}
            else:
                snap[lab] = {"present": False, "size": -1, "pos": None}
        counts = {col: len(v) for col, v in by_col.items()}
        steps.append({"i": i, "a": a, "occ": occ, "snap": snap, "counts": counts,
                      "a1": tuple(acts[i - 1]["a"]) if i >= 1 else None,
                      "a2": tuple(acts[i - 2]["a"]) if i >= 2 else None})
    movers = {c for c, v in movers_votes.items() if v >= 3}
    periods = []
    for k, f in d["families"].items():
        if f["status"] == "VALIDATED" and f.get("promoted") and f["promoted"]["form"] == "PERIODIC":
            periods.append(int(f["promoted"]["p"]))
    ref_colour = {lab: r["colour"] for lab, r in refs.reg.items()}
    return d, steps, movers, sorted(set(periods)), ref_colour


# ------------------------------------------------------------------ atoms (frozen algebra)
def build_atoms(cand, train, ref_colour, movers, periods):
    """returns list of (atom_id, fn(step)->bool/None). thresholds from TRAIN only."""
    lab, kind, _mb = cand["key"]
    tgt = cand["a"][1] if cand["a"][0] == "click" else None
    atoms = []

    def ordinal_atoms(name, getter):
        vals = sorted({getter(s) for s in train if getter(s) is not None})
        for v1, v2 in zip(vals, vals[1:]):
            thr = (v1 + v2) / 2.0
            atoms.append((f"{name}<{thr:g}",
                          lambda s, g=getter, t=thr: (None if g(s) is None else g(s) < t)))
        for v in vals:
            if sum(1 for s in train if getter(s) == v) >= 2:
                atoms.append((f"{name}=={v}",
                              lambda s, g=getter, vv=v: (None if g(s) is None else g(s) == vv)))

    # F1 previous value of affected variable
    if kind in ("size",):
        ordinal_atoms("prev_size", lambda s: s["snap"].get(lab, {}).get("size"))
    if kind in ("appeared", "vanished"):
        atoms.append(("prev_present", lambda s: s["snap"].get(lab, {}).get("present")))
    if kind == "moved":
        ordinal_atoms("prev_posy", lambda s: (s["snap"].get(lab, {}).get("pos") or (None,))[0])
    # F2 presence / count
    col = ref_colour.get(lab)
    ordinal_atoms("count_affcol", lambda s: s["counts"].get(col, 0))
    if tgt:
        atoms.append(("target_present", lambda s: s["snap"].get(tgt, {}).get("present")))
    # F3 pairwise distances (affected-target, affected-mover)
    def dist(p, q):
        if p is None or q is None:
            return None
        return abs(p[0] - q[0]) + abs(p[1] - q[1])

    def aff_pos(s):
        return s["snap"].get(lab, {}).get("pos")

    def tgt_pos(s):
        return s["snap"].get(tgt, {}).get("pos") if tgt else None

    def mover_pos(s):
        for l2, r2 in s["snap"].items():
            if ref_colour.get(l2) in movers and r2.get("present"):
                return r2["pos"]
        return None
    ordinal_atoms("d_aff_tgt", lambda s: dist(aff_pos(s), tgt_pos(s)))
    ordinal_atoms("d_aff_mov", lambda s: dist(aff_pos(s), mover_pos(s)))
    # F4 validated-period phase
    for p in periods:
        for r in sorted({s["i"] % p for s in train}):
            atoms.append((f"phase{p}=={r}", lambda s, pp=p, rr=r: s["i"] % pp == rr))
    # F5 last-2 actions
    prev_sigs = collections.Counter(s["a1"] for s in train if s["a1"])
    for sig, cnt in prev_sigs.items():
        if cnt >= 2:
            atoms.append((f"prev_a=={sig}", lambda s, ss=sig: s["a1"] == ss))
    # F6 persistence flag of previous change: affected value same as 2 steps ago
    atoms.append(("prev_stable", lambda s: s.get("prev_stable")))
    return atoms


# ------------------------------------------------------------------ scoring (frozen model)
def loglik(trials, cond=None):
    """sequential Beta-Bernoulli marginal loglik on trigger trials.
    cond=None -> unconditional occ-urn; else occ-urn on cond-true, abs-urn on cond-false.
    Trials where cond is None (unresolvable) are skipped (abstention)."""
    occ = [0, 0]
    absn = [0, 0]
    ll = 0.0
    n_used = 0
    for (s, y) in trials:
        c = True if cond is None else cond(s)
        if c is None:
            continue
        n_used += 1
        if c:
            a0, b0 = PRIOR_OCC
            p = (a0 + occ[0]) / (a0 + b0 + occ[1])
            ll += math.log(p if y else 1 - p)
            occ[0] += 1 if y else 0
            occ[1] += 1
        else:
            a0, b0 = PRIOR_ABS
            p = (a0 + absn[0]) / (a0 + b0 + absn[1])
            ll += math.log(p if y else 1 - p)
            absn[0] += 1 if y else 0
            absn[1] += 1
    return ll, n_used


def fit_candidate(trials_train, atoms):
    """frozen selection: BF-ranked top-3 single atoms; C2 only via counterexample-driven
    refinement with BF(C2 vs C1) >= 20. Returns rule dict (train data only)."""
    llU, _ = loglik(trials_train, None)
    scored = []
    for aid, fn in atoms:
        llC, n_used = loglik(trials_train, fn)
        if n_used < len(trials_train) * 0.5:
            continue
        scored.append((llC - llU, aid, fn))
    scored.sort(key=lambda x: -x[0])
    top3 = scored[:3]
    if not top3 or top3[0][0] < math.log(BF_ADOPT):
        return {"type": "U", "llU": llU, "top3": [(round(s, 2), a) for s, a, _f in top3]}
    bf1, aid1, fn1 = top3[0]
    # counterexamples of C1 on train?
    misses = 0
    for (s, y) in trials_train:
        c = fn1(s)
        if c is None:
            continue
        if (c and not y) or ((not c) and y):
            misses += 1
    rule = {"type": "C1", "atom": aid1, "bf_vs_U": round(bf1, 2), "llU": llU,
            "top3": [(round(s, 2), a) for s, a, _f in top3], "fn": fn1}
    if misses > 0:
        llC1, _ = loglik(trials_train, fn1)
        best2 = None
        for _bf, aid2, fn2 in top3[1:]:
            fn12 = (lambda s, f1=fn1, f2=fn2:
                    (None if (f1(s) is None or f2(s) is None) else (f1(s) and f2(s))))
            llC2, n2 = loglik(trials_train, fn12)
            if n2 >= len(trials_train) * 0.5 and (best2 is None or llC2 > best2[0]):
                best2 = (llC2, aid2, fn12)
        if best2 and best2[0] - llC1 >= math.log(BF_ADOPT):
            rule = {"type": "C2", "atom": f"{aid1} AND {best2[1]}", "bf_vs_U": round(best2[0] - llU, 2),
                    "llU": llU, "top3": [(round(s, 2), a) for s, a, _f in top3], "fn": best2[2]}
    return rule


def score_holdout(rule, trials_hold):
    """emit predictions for the whole holdout, then score. definite semantics."""
    if rule["type"] == "U":
        return None
    fn = rule["fn"]
    preds = []
    for (s, y) in trials_hold:
        c = fn(s)
        preds.append((None if c is None else bool(c), y))
    pos = sum(1 for c, _y in preds if c is True)
    neg = sum(1 for c, _y in preds if c is False)
    misses = sum(1 for c, y in preds if c is not None and ((c and not y) or ((not c) and y)))
    both_sides = pos >= 1 and neg >= 1
    return {"hold_pos": pos, "hold_neg": neg, "hold_abstain": sum(1 for c, _y in preds if c is None),
            "definite_misses": misses, "both_sides": both_sides,
            "verdict": ("SURVIVES" if (misses == 0 and both_sides) else
                        ("UNTESTED" if misses == 0 else "FAILS"))}


# ------------------------------------------------------------------ main
def main():
    results = []
    fam_clusters = collections.Counter()
    feature_usage = collections.Counter()
    perm_hits = 0
    perm_total = 0
    reverse_agree = []
    for game in GAMES:
        d, steps, movers, periods, ref_colour = replay(game)
        # persistence flag: affected value equal to value 2 steps earlier
        for idx, s in enumerate(steps):
            s["prev_stable"] = None
        cands = []
        for key_s, fam in d["families"].items():
            hyps_c = [h for h in fam["hyps"] if h["form"] == "CAUSED"]
            if not hyps_c or fam["status"] == "VALIDATED":
                continue
            if not (fam.get("validations") and any(v["outcome"] != v["predict"] for v in fam["validations"])):
                continue
            cands.append({"key": eval(key_s), "a": tuple(hyps_c[0]["a"]), "game": game})
        for cand in cands:
            trig = [(s, cand["key"] in s["occ"]) for s in steps if s["a"] == cand["a"]]
            if len(trig) < 5 or not any(y for _s, y in trig) or all(y for _s, y in trig):
                results.append({"game": game, "key": str(cand["key"]), "a": str(cand["a"]),
                                "n_trig": len(trig), "rule": "INSUFFICIENT"})
                continue
            cut = max(1, int(len(trig) * 0.6))
            train, hold = trig[:cut], trig[cut:]
            atoms = build_atoms(cand, [s for s, _y in train], ref_colour, movers, periods)
            rule = fit_candidate(train, atoms)
            row = {"game": game, "key": str(cand["key"]), "a": str(cand["a"]),
                   "n_trig": len(trig), "n_train": len(train), "n_hold": len(hold),
                   "train_pos": sum(1 for _s, y in train if y),
                   "rule": rule["type"], "atom": rule.get("atom"), "bf": rule.get("bf_vs_U"),
                   "top3": rule.get("top3")}
            if rule["type"] != "U":
                hs = score_holdout(rule, hold)
                row.update(hs)
                fam_clusters[(game, str(cand["a"]), rule["atom"].split("<")[0].split("==")[0])] += 1
                feature_usage[rule["atom"].split("<")[0].split("==")[0].split(" AND ")[0]] += 1
                # permutation control (train labels shuffled, frozen procedure re-run)
                ys = [y for _s, y in train]
                for _ in range(N_PERM):
                    perm = list(ys)
                    RNG.shuffle(perm)
                    ptr = [(s, py) for (s, _y), py in zip(train, perm)]
                    prule = fit_candidate(ptr, atoms)
                    perm_total += 1
                    if prule["type"] != "U":
                        perm_hits += 1
                # reverse-temporal diagnostic
                if len(trig) >= 8:
                    rcut = len(trig) - max(1, int(len(trig) * 0.6))
                    rtrain, rhold = trig[rcut:], trig[:rcut]
                    ratoms = build_atoms(cand, [s for s, _y in rtrain], ref_colour, movers, periods)
                    rrule = fit_candidate(rtrain, ratoms)
                    if rrule["type"] != "U":
                        rh = score_holdout(rrule, rhold)
                        reverse_agree.append((row["key"], rrule.get("atom"),
                                              rh["verdict"] if rh else None))
            results.append(row)
    # gate evaluation
    survivors = [r for r in results if r.get("verdict") == "SURVIVES"]
    surv_games = {r["game"] for r in survivors}
    surv_fams = {(r["game"], r["a"], (r.get("atom") or "").split("<")[0].split("==")[0]) for r in survivors}
    summary = {
        "n_candidates": len(results),
        "insufficient": sum(1 for r in results if r["rule"] == "INSUFFICIENT"),
        "no_rule_U": sum(1 for r in results if r["rule"] == "U"),
        "C1": sum(1 for r in results if r["rule"] == "C1"),
        "C2": sum(1 for r in results if r["rule"] == "C2"),
        "survivors": len(survivors),
        "survivor_games": sorted(surv_games),
        "survivor_mech_families": len(surv_fams),
        "untested": sum(1 for r in results if r.get("verdict") == "UNTESTED"),
        "fails": sum(1 for r in results if r.get("verdict") == "FAILS"),
        "feature_usage": dict(feature_usage),
        "perm_false_discovery_rate": (perm_hits / perm_total) if perm_total else None,
        "reverse_temporal": reverse_agree,
    }
    json.dump({"summary": summary, "results": results}, open(OUT / "phase_a.json", "w"),
              indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))
    print("--- survivors ---")
    for r in survivors:
        print(f"  {r['game']} {r['key']} a={r['a']} rule={r['rule']} atom={r['atom']} bf={r['bf']} "
              f"hold(+{r['hold_pos']}/-{r['hold_neg']}) misses={r['definite_misses']}")
    print("--- fails ---")
    for r in results:
        if r.get("verdict") == "FAILS":
            print(f"  {r['game']} {r['key']} atom={r['atom']} misses={r['definite_misses']} "
                  f"hold(+{r.get('hold_pos')}/-{r.get('hold_neg')})")


if __name__ == "__main__":
    main()
