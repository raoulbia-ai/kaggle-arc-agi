"""Check 4 / the evidence report for iteration 1, in the locked format.

First line: stop-rule pass/fail with the count of games where the trained arm's
WORST of 3 repeats (dev-selected epoch) beats the heuristic on BOTH test
playthroughs (2 and 3), F1 over all test transitions. Then one table row per
game with the numbers the commission lists, plus two subsets scored post hoc:
unseen-triple transitions (object-id triple) and heuristic-wrong transitions,
with the trained arm's per-object "ok" rate on heuristic-wrong objects.

Usage: python scripts/evidence_report.py [tag]
"""

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "src")

from arc_action_economy.obj_data import load_split, score
from arc_action_economy.objects import transactions
from arc_action_economy.residual import Heuristic, all_ok_answer, apply_answer, target

TAG = sys.argv[1] if len(sys.argv) > 1 else "it1"
GAMES = ["ar25", "m0r0", "sp80", "re86"]
# test-set specs: "2"/"3" = seeking playthroughs (stop rule); "2r"/"3r" = the memo's random-play windows (diagnostic A)
SEEDS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["2", "3"]
RULE_SEEDS = [s for s in SEEDS if not s.endswith("r")]
DEV_BALANCE = "residual" if TAG.startswith("it2") else None
MEMO_OLD_FLOOR = {"ar25": 0.749, "m0r0": 0.658, "sp80": 0.814, "re86": 0.595}   # memo, cross-playthrough bars
N_TRAIN, N_RUNS = 360, 12


def triples(items):
    out = []
    for pobjs, act, cobjs, *_ in items:
        t, tx, pa = set(), transactions(pobjs, cobjs), {o.oid for o in pobjs}
        if tx == "none":
            t.add(("-", act, "none"))
        else:
            for line in tx.split(" | "):
                oid = line.split(" ")[0]
                t.add((oid, act, "move" if "->" in line else "gone" if "gone" in line
                       else "appear" if oid not in pa else "shape"))
        out.append(t)
    return out


def verdicts(text):
    """{oid: verdict} from a residual answer/target (verdict part only)."""
    v = {}
    part = text.strip().partition(" + ")[0]
    if part and part != "none":
        for tok in part.split(" | "):
            bits = tok.strip().split(" ", 1)
            if len(bits) == 2:
                v[bits[0]] = bits[1]
    return v


def ok_rate_on_wrong(pred, truth):
    """Among proposed objects whose TRUE verdict is not 'ok', share the model called 'ok'."""
    tv, pv = verdicts(truth), verdicts(pred)
    wrong = [o for o, v in tv.items() if v != "ok"]
    if not wrong:
        return None
    return float(np.mean([pv.get(o) == "ok" for o in wrong]))


def wb(v):
    return f"{min(v):.3f}/{max(v):.3f}" if v else "   -   "


first, rows_out, passing, flags = [], [], 0, []
for g in GAMES:
    f = pathlib.Path(f"results/poc/objarms_{g}_s1_t{''.join(SEEDS)}_res_Qwen2.5-3B_{TAG}.json")
    if not f.exists():
        rows_out.append(f"{g}: no result file"); continue
    d = json.load(open(f))
    rows = d["rows"]
    # ---- data-side masks and per-row heuristic F1, aligned to the stored rows by truth string
    train, dev, _, _ = load_split(g, 1, dev_balance=DEV_BALANCE)
    heur = Heuristic(train)
    seen = set().union(*triples(train))
    masks, hF1 = {}, {}
    for ts in SEEDS:
        _, _, test, _ = load_split(g, 1, test_seed=int(ts.rstrip("r")), test_n=(400 if ts.endswith("r") else None),
                                   dev_balance=DEV_BALANCE)
        tt = triples(test)
        masks[ts] = {"unseen": [len(t - seen) > 0 for t in tt],
                     "wrong": [target(x[0], x[2], x[1], heur).strip() != all_ok_answer(x[0], x[1], heur).strip() for x in test]}
        hF1[ts] = [score(apply_answer(all_ok_answer(x[0], x[1], heur), x[0], x[1], heur), x)["f1"] for x in test]
        # alignment check: the harness stored the same targets in the same order
        stored = next(r for r in rows if r["arm"].startswith("C ") and str(r.get("test_seed")) == ts)
        tgt = [target(x[0], x[2], x[1], heur).strip()[:1000] for x in test]
        _st = [s["truth"] for s in stored["samples"]]
        assert _st == tgt[:len(_st)], f"{g} seed {ts}: row order mismatch"

    def per_row(arm_rows):
        return [r["f1"] for r in arm_rows]

    # ---- per seed: heuristic floor, in-context best, trained per repeat at its dev-best epoch
    out = {"game": g}
    for ts in SEEDS:
        H = np.mean(hF1[ts])
        b_recs = [r for r in rows if r["arm"].startswith("B ") and str(r.get("test_seed")) == ts]
        b_best = max(b_recs, key=lambda r: r["f1_all"]) if b_recs else None
        c_sel = []
        for rep in range(3):
            cand = [r for r in rows if r["arm"].startswith(f"C trained r{rep} e") and str(r.get("test_seed")) == ts]
            if not cand:
                continue
            best_ep = max(cand, key=lambda r: (r.get("dev_f1_all") or 0, -r["epoch"]))
            c_sel.append(best_ep)
        def sub(mask_name, recs):
            m = masks[ts][mask_name]
            idx = [i for i, v in enumerate(m) if v]
            if not idx:
                return None
            return [float(np.mean([r["samples"][i]["f1"] for i in idx if i < len(r["samples"])])) for r in recs]
        h_sub = {k: float(np.mean([hF1[ts][i] for i, v in enumerate(masks[ts][k]) if v])) if any(masks[ts][k]) else None for k in ("unseen", "wrong")}
        okr = [np.nanmean([x for x in (ok_rate_on_wrong(s["pred"], s["truth"]) for s in r["samples"]) if x is not None] or [np.nan]) for r in c_sel]
        out[ts] = {"H": H, "B": b_best["f1_all"] if b_best else None, "Bk": b_best.get("k") if b_best else None,
                   "C": [r["f1_all"] for r in c_sel],
                   "n_unseen": sum(masks[ts]["unseen"]), "n_wrong": sum(masks[ts]["wrong"]),
                   "H_unseen": h_sub["unseen"], "B_unseen": (sub("unseen", [b_best]) or [None])[0] if b_best else None, "C_unseen": sub("unseen", c_sel),
                   "H_wrong": h_sub["wrong"], "B_wrong": (sub("wrong", [b_best]) or [None])[0] if b_best else None, "C_wrong": sub("wrong", c_sel),
                   "ok_on_wrong": okr}
    beats = all(out[ts]["C"] and min(out[ts]["C"]) > out[ts]["H"] for ts in RULE_SEEDS)
    beats_r = all(out[ts]["C"] and min(out[ts]["C"]) > out[ts]["H"] for ts in SEEDS if ts.endswith("r")) if any(t.endswith("r") for t in SEEDS) else None
    passing += beats
    for ts in SEEDS:
        if beats and out[ts]["ok_on_wrong"] and max(out[ts]["ok_on_wrong"]) > 0.90:
            flags.append(f"{g} s{ts} ok-on-wrong {max(out[ts]['ok_on_wrong']):.2f} = collapse-under-a-new-name")
    o2, o3 = out[RULE_SEEDS[0]], out[RULE_SEEDS[1]]
    if beats_r is not None:
        r2, r3 = out.get("2r"), out.get("3r")
        rows_out.append(f"{g:5} RANDOM-PLAY | heuristic 2r {r2['H']:.3f} 3r {r3['H']:.3f} | in-context best 2r {r2['B']:.3f}@k{r2['Bk']} 3r {r3['B']:.3f}@k{r3['Bk']} "
                        f"| trained w/b 2r {wb(r2['C'])} 3r {wb(r3['C'])} | {'BEATS' if beats_r else 'no'}")
    rows_out.append(
        f"{g:5} | heuristic s2 {o2['H']:.3f} s3 {o3['H']:.3f} (memo {MEMO_OLD_FLOOR[g]:.3f}) "
        f"| in-context best s2 {o2['B'] if o2['B'] is None else f'{o2['B']:.3f}'}@k{o2['Bk']} s3 {o3['B'] if o3['B'] is None else f'{o3['B']:.3f}'}@k{o3['Bk']} "
        f"| trained w/b s2 {wb(o2['C'])} s3 {wb(o3['C'])} | {'BEATS' if beats else 'no'}\n"
        f"      unseen-triple (n s2 {o2['n_unseen']}, s3 {o3['n_unseen']}): heuristic {o2['H_unseen'] if o2['H_unseen'] is None else f'{o2['H_unseen']:.3f}'}/{o3['H_unseen'] if o3['H_unseen'] is None else f'{o3['H_unseen']:.3f}'} "
        f"in-context {o2['B_unseen'] if o2['B_unseen'] is None else f'{o2['B_unseen']:.3f}'}/{o3['B_unseen'] if o3['B_unseen'] is None else f'{o3['B_unseen']:.3f}'} "
        f"trained w/b {wb(o2['C_unseen'] or [])} / {wb(o3['C_unseen'] or [])}\n"
        f"      heuristic-wrong (n s2 {o2['n_wrong']}, s3 {o3['n_wrong']}): heuristic {o2['H_wrong'] if o2['H_wrong'] is None else f'{o2['H_wrong']:.3f}'}/{o3['H_wrong'] if o3['H_wrong'] is None else f'{o3['H_wrong']:.3f}'} "
        f"in-context {o2['B_wrong'] if o2['B_wrong'] is None else f'{o2['B_wrong']:.3f}'}/{o3['B_wrong'] if o3['B_wrong'] is None else f'{o3['B_wrong']:.3f}'} "
        f"trained w/b {wb(o2['C_wrong'] or [])} / {wb(o3['C_wrong'] or [])} | trained ok-rate on heuristic-wrong objects s2 {[round(x,2) for x in o2['ok_on_wrong']]} s3 {[round(x,2) for x in o3['ok_on_wrong']]}")

print(f"STOP RULE {'PASS' if passing >= 2 else 'FAIL'}: {passing}/4 games beat the heuristic (worst of 3, dev-selected, on both seeds 2 and 3)"
      + ("  | FLAG " + "; ".join(flags) if flags else ""))
print(f"training set {N_TRAIN} after dev removal | training runs executed {N_RUNS}\n")
print("\n".join(rows_out))
