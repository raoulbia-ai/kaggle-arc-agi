"""One table from all object-level runs: per game and recipe, the floors, arm B,
arm C last-epoch and dev-selected (worst / best over repeats), cost, and the
G2s/G3 verdict under the pre-registered rule:

    worst C repeat beats the ALL floor AND beats the best B repeat.

Usage: python scripts/summarise_objarms.py [glob]
"""

import glob
import json
import sys

pattern = sys.argv[1] if len(sys.argv) > 1 else "results/poc/objarms_*.json"
print(f"{'game':12} {'recipe':9} {'floorALL':>8} {'B best':>7} {'C last w/b':>13} {'C dev w/b':>12} "
      f"{'s/game':>7} {'verdict'}")
for f in sorted(glob.glob(pattern)):
    d = json.load(open(f))
    fl = d["floors"]
    # bar = strongest floor across connectivities when the run recorded it (F24);
    # older runs only have their own representation's floor and are marked
    floor_all = d.get("bar_all") or max(fl.get("no_change_all", 0), fl.get("replay_all", 0), fl.get("mean_move_all", 0))
    bar_note = "" if d.get("bar_all") else "(own-repr floor)"
    rows = d["rows"]
    ks = sorted({r.get("k", 8) for r in rows if r["arm"].startswith("B ")}) or [8]
    kmax = ks[-1]
    b = [r["f1_all"] for r in rows if r["arm"].startswith("B ") and "f1_all" in r and r.get("k", 8) == kmax]
    last_ep = d["epochs"]
    c_last = [r["f1_all"] for r in rows if r["arm"].startswith("C ") and r.get("epoch") == last_ep
              and "best-on-dev" not in r["arm"]]
    c_dev = [r["f1_all"] for r in rows if "best-on-dev" in r["arm"]]
    cost = [r.get("projected_sec_per_game") for r in rows if r.get("projected_sec_per_game")]
    recipe = f.rsplit("_", 1)[-1].replace(".json", "")
    def wb(v):
        return f"{min(v):.3f}/{max(v):.3f}" if v else "-"
    pick = c_dev or c_last
    verdict = "-"
    if pick and b:
        verdict = "PASS" if min(pick) > floor_all and min(pick) > max(b) else "fail"
        if min(pick) > floor_all and min(pick) <= max(b):
            verdict = "beats floor, not B"
    tag = f"s{d['seed']}" + (f"->t{d['test_seed']}" if d.get("test_seed") else "")
    print(f"{d['game']:12} {recipe:9} {floor_all:8.3f} {max(b) if b else float('nan'):7.3f} "
          f"{wb(c_last):>13} {wb(c_dev):>12} {max(cost) if cost else float('nan'):7.0f} {verdict} {tag} B@k{kmax} {bar_note}")
print("\nw/b = worst/best over repeats. Verdict uses dev-selected C when present, else last epoch.")
