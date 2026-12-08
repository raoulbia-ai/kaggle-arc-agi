"""PREREG readout for one cell vs a control cell (both: benchmark.json + transcripts/<game>_p<k>.txt).
usage: analyze_cell.py CELL_DIR CONTROL_DIR [CONTROL_DIR ...]"""
import json, re, sys
from math import comb
from pathlib import Path
sys.path.insert(0, "/home/raoulbia/projects-misc/kaggle-arc-agi/analysis"); from death_wipe_replay import compute

def cell(dirs):
    m = compute(dirs); grs = [g for d in dirs for g in json.load(open(Path(d) / "benchmark.json"))["game_runs"]]
    tx = [p for d in dirs for p in (Path(d) / "transcripts").glob("*_p*.txt")]; txt = {p: p.read_text(errors="replace") for p in tx}
    scores = [float(g.get("final_score") or 0) for g in grs]
    m.update({"bundle": sum(scores) / len(scores) if scores else 0.0, "levels": sum(int(g.get("levels_completed") or 0) for g in grs),
              "runs_with_level": sum(1 for g in grs if int(g.get("levels_completed") or 0) > 0),
              "carried_runs": sum(1 for t in txt.values() if "Working world model carried" in t),
              "death_tx": sum(1 for t in txt.values() if "The game is over." in t),
              "ledger_death_tx": sum(1 for t in txt.values() if "The game is over." in t and "Episode ledger (harness-recorded" in t),
              "n_tx": len(tx)})
    return m

def main():
    c = cell(sys.argv[1:2]); k = cell(sys.argv[2:])
    p0 = k["repeats_beyond_horizon"] / k["deaths"] if k["deaths"] else 0.127
    pval = sum(comb(c["deaths"], j) * p0 ** j * (1 - p0) ** (c["deaths"] - j) for j in range(0, c["repeats_beyond_horizon"] + 1)) if c["deaths"] else 1.0
    rows = [("runs / transcripts", f"{c['runs']} / {c['n_tx']}", f"{k['runs']} / {k['n_tx']}"),
            ("bundle (public-25 mean score)", f"{c['bundle']:.3f}", f"{k['bundle']:.3f}"),
            ("levels completed (runs with >=1)", f"{c['levels']} ({c['runs_with_level']})", f"{k['levels']} ({k['runs_with_level']})"),
            ("deaths / identical-final-action repeats", f"{c['deaths']} / {c['repeats']}", f"{k['deaths']} / {k['repeats']}"),
            ("P1 repeats beyond 5-turn horizon (share of deaths)", f"{c['repeats_beyond_horizon']} ({c['beyond_share_of_deaths']:.1%}); expected at control rate {p0 * c['deaths']:.1f}; one-sided binomial p = {pval:.3f}", f"{k['repeats_beyond_horizon']} ({p0:.1%})"),
            ("P2 budget in wipe-exposed repeat loops", f"{c['budget_exposed_share']:.1%}", f"{k['budget_exposed_share']:.1%}"),
            ("P3 ledger rendered in death transcripts", f"{c['ledger_death_tx']}/{c['death_tx']}", f"{k['ledger_death_tx']}/{k['death_tx']}"),
            ("P4 runs with a carried (model-authored) block", f"{c['carried_runs']}/{c['n_tx']} ({c['carried_runs'] / max(c['n_tx'], 1):.0%})", f"{k['carried_runs']}/{k['n_tx']} ({k['carried_runs'] / max(k['n_tx'], 1):.0%})")]
    w = max(len(r[0]) for r in rows); print(f"{'metric':<{w}}  | cell | control"); print("-" * (w + 40))
    for r in rows: print(f"{r[0]:<{w}}  | {r[1]} | {r[2]}")

if __name__ == "__main__": main()
