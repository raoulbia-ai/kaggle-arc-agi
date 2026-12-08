"""Gate G6 (docs/plan, step 2d): does the with-model agent beat the no-model agent?

  python scripts/g6_verdict.py --cand play_v4 --ref play_nomodel [--budget 295]

PASS = candidate total score > reference total score
       AND >= 2 games improved (score strictly higher)
       AND every candidate game finished within the budget (a timeout counts as zero).
Reads results/play/<tag>.json written by play_eval.py.
"""
import argparse, json, pathlib

ap = argparse.ArgumentParser()
ap.add_argument("--cand", required=True)
ap.add_argument("--ref", default="play_nomodel")
ap.add_argument("--budget", type=float, default=295.0)
a = ap.parse_args()
cand = json.loads(pathlib.Path(f"results/play/{a.cand}.json").read_text())
ref = json.loads(pathlib.Path(f"results/play/{a.ref}.json").read_text())
games = sorted(set(cand) | set(ref))
print(f"{'game':6} {'ref':>7} {'cand':>7} {'d':>7} {'lv':>3} {'secs':>6}")
tot_c = tot_r = 0.0; improved = worse = 0; over = []
for g in games:
    c, r = cand.get(g, {}), ref.get(g, {})
    sc, sr = float(c.get("score") or 0), float(r.get("score") or 0)
    secs = float(c.get("seconds") or 0)
    if secs > a.budget:
        over.append(g); sc = 0.0                         # timeout counts as zero
    tot_c += sc; tot_r += sr
    improved += sc > sr + 1e-9; worse += sc < sr - 1e-9
    print(f"{g:6} {sr:7.3f} {sc:7.3f} {sc-sr:+7.3f} {c.get('levels', 0):3d} {secs:6.0f}{'  OVER' if g in over else ''}")
print(f"\ntotal  {tot_r:7.3f} {tot_c:7.3f} {tot_c-tot_r:+7.3f}   improved {improved}  worse {worse}  over-budget {len(over)} {over}")
ok = tot_c > tot_r and improved >= 2 and not over
print(f"G6 {'PASS' if ok else 'FAIL'}: cand>ref={tot_c > tot_r}, improved>=2={improved >= 2}, all within {a.budget:.0f}s={not over}")
