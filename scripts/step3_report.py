"""Step 3 breadth table (endgame plan #2 / gate G4): every certified game under the one
selection rule (it3: dev carved before train, balanced by correction type).
Worst-of-3 dev-selected F1(all) vs the heuristic floor, per test window.
Usage: python scripts/step3_report.py  -> prints table, writes results/poc/step3_summary.json
"""
import glob, json, pathlib, re
SPECS = ["2", "3", "2r", "3r"]
rows, summary = [], {}
for f in sorted(glob.glob("results/poc/objarms_*_s1_t232r3r_res_Qwen2.5-3B_it3.json")):
    g = re.search(r"objarms_([a-z0-9]+)_s1", f).group(1)
    d = json.load(open(f)); R = d["rows"]
    per = {}
    for ts in SPECS:
        fl = [r["heur_floor"] for r in R if str(r.get("test_seed")) == ts and r.get("heur_floor") is not None]
        if not fl: continue
        floor = fl[0]; picks = []
        for rep in range(3):
            eps = {}
            for r in R:
                if r["arm"].startswith(f"C trained r{rep} e") and str(r.get("test_seed")) == ts and r.get("dev_f1_all") is not None:
                    eps[int(r["arm"].split(" e")[1].split(" ")[0])] = (r["dev_f1_all"], r["f1_all"])
            if eps:
                best = max(eps, key=lambda e: (eps[e][0], -e)); picks.append(eps[best][1])
        if picks:
            per[ts] = {"heur": floor, "worst3": min(picks), "best3": max(picks), "beats": min(picks) > floor}
    summary[g] = per
print(f"{'game':6}" + "".join(f"{ts:>18}" for ts in SPECS) + "   seek  rand")
n_seek = n_rand = n = 0
for g, per in summary.items():
    if not per: continue
    n += 1
    seek = all(per.get(t, {}).get("beats") for t in ("2", "3")); rand = all(per.get(t, {}).get("beats") for t in ("2r", "3r"))
    n_seek += seek; n_rand += rand
    cells = "".join(f"{per[t]['worst3']:.3f}/{per[t]['heur']:.3f}{'*' if per[t]['beats'] else ' '}".rjust(18) if t in per else " " * 18 for t in SPECS)
    print(f"{g:6}{cells}   {'yes' if seek else 'no ':>4}  {'yes' if rand else 'no'}")
print(f"\n{n} games | beats heuristic on BOTH seeking windows: {n_seek}/{n} | on BOTH random-play windows: {n_rand}/{n}")
print("(cells: worst-of-3 dev-selected F1 / heuristic floor; * = beats)")
pathlib.Path("results/poc/step3_summary.json").write_text(json.dumps(summary, indent=1))
