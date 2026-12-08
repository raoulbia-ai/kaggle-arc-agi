"""Object-level tractability screen (evidence sprint, step 1).

For each certified game with a 400-step recording: how well does the current
object representation fit, under both connectivities, and is there HEADROOM
between the strongest model-free floor and the moves-only ceiling?

    headroom rule: strongest floor < 0.85 AND moves-only ceiling > 0.70

A game above the floor limit is a lookup table; one below the ceiling limit is a
perception failure. Neither can test whether a model learned anything.
The floors are reported under both connectivities and the STRONGEST is the bar
(F24: a weaker floor once produced a false pass).

Usage: python scripts/screen_objects.py [games...]
"""

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "src")

from arc_action_economy.encoding import cell_metrics, transition_delta
from arc_action_economy.obj_data import floors, load_transitions, split
from arc_action_economy.objects import apply, describe, render, transactions

CERT = json.loads(pathlib.Path("results/screen/certified_n120_seeds1-2-3.json").read_text())["certified"]
games = sys.argv[1:] or CERT


def moves_only_ceiling(items):
    """F1 if every MOVE were predicted exactly and all shape changes ignored."""
    out = []
    for pobjs, act, cobjs, ga, gb, bg in split(items)[1]:
        truth = transition_delta(ga, gb)
        if not truth:
            continue
        mo = " | ".join(l for l in transactions(pobjs, cobjs).split(" | ") if "->" in l) or "none"
        try:
            out.append(cell_metrics(transition_delta(ga, render(apply(mo, pobjs), ga.shape, bg)), truth)["f1"])
        except Exception:                                      # noqa: BLE001
            out.append(0.0)
    return float(np.mean(out)) if out else 0.0


print(f"{'game':6} {'conn':>4} {'objs':>5} {'lines':>6} {'ptok~':>6} {'atok~':>6} "
      f"{'floor(chg)':>10} {'floor(all)':>10} {'ceiling':>8}  verdict")
table = {}
for g in games:
    if not pathlib.Path(f"results/screen/probes_{g}_s1_n400.json").exists():
        print(f"{g:6} no 400-step recording"); continue
    best_floor, rows = 0.0, {}
    for conn8 in (False, True):
        items, _ = load_transitions(g, 1, conn8)
        fl = floors(items)
        ceiling = moves_only_ceiling(items)
        tx = [transactions(t[0], t[2]) for t in items]
        nobj = np.mean([len(t[0]) for t in items])
        lines = np.mean([0 if x == "none" else x.count(" | ") + 1 for x in tx])
        ptok = np.mean([len(describe(t[0])) / 3.5 + 8 for t in items])
        atok = np.mean([len(x) / 3.5 for x in tx])
        f_chg = max(fl["no_change"], fl["replay"], fl["mean_move"])
        f_all = max(fl["no_change_all"], fl["replay_all"], fl["mean_move_all"])
        rows[conn8] = dict(objs=nobj, lines=lines, ptok=ptok, atok=atok, floor_chg=f_chg,
                           floor_all=f_all, ceiling=ceiling, n_live=fl["n_live"])
        best_floor = max(best_floor, f_all)
    # pick the connectivity with the higher ceiling; the bar is the strongest floor of either
    pick = max(rows, key=lambda c: rows[c]["ceiling"])
    r = rows[pick]
    headroom = best_floor < 0.85 and r["ceiling"] > 0.70
    verdict = "HEADROOM" if headroom else ("lookup-table" if best_floor >= 0.85 else "perception-limited")
    for conn8 in (False, True):
        q = rows[conn8]
        mark = "*" if conn8 == pick else " "
        print(f"{g:6} {'8' if conn8 else '4':>3}{mark} {q['objs']:5.1f} {q['lines']:6.1f} {q['ptok']:6.0f} {q['atok']:6.0f} "
              f"{q['floor_chg']:10.3f} {q['floor_all']:10.3f} {q['ceiling']:8.3f}  "
              f"{verdict if conn8 == pick else ''}")
    table[g] = {"pick_conn8": pick, "strongest_floor_all": best_floor, **{f"c{int(c)*4+4}": v for c, v in rows.items()},
                "verdict": verdict}

pathlib.Path("results/screen/screen_objects.json").write_text(json.dumps(table, indent=1))
short = [g for g, v in table.items() if v["verdict"] == "HEADROOM"]
print(f"\nshortlist (headroom): {short}")
print("bar per game = strongest floor(all) across connectivities; * = connectivity with the higher ceiling")
