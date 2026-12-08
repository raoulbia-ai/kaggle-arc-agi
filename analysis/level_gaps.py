"""Does a cell reach its 2nd+ levels faster? Per run: prompt index and wall-clock (from benchmark history, first action as
origin) of each level-up; report first-level times and the gaps between consecutive level-ups per cell.
usage: level_gaps.py LABEL=DIR ..."""
import json, re, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from postdeath_levels import run_events
from stall_inventory import parse_turns

def main():
    for arg in sys.argv[1:]:
        label, d = arg.split("=", 1); b = json.load(open(Path(d) / "benchmark.json")); first_t, gaps_t, gaps_p, firsts_p = [], [], [], []; per_game = {}
        for gr in b["game_runs"]:
            k = int(re.search(r"_p(\d+)\.html$", gr["solver_analysis_html"]).group(1)); tx = Path(d) / "transcripts" / f"{gr['game_id']}_p{k}.txt"
            if not tx.exists(): continue
            t = tx.read_text(errors="replace"); turns = parse_turns(t); ev = run_events(t)
            wc = [float(e["wallclock_seconds"]) for e in gr["history"]]; t0 = wc[0] if wc else 0.0
            step_of = {x["i"]: x["step"] for x in turns}
            def tsec(i):
                s = step_of.get(i); return (wc[min(max(s or 1, 1), len(wc)) - 1] - t0) / 60 if wc and s else None
            lv = [i for e, i in ev if e == "level"]; times = [tsec(i) for i in lv]
            if lv:
                firsts_p.append(lv[0]); first_t.append(times[0])
                gaps_p += [b_ - a for a, b_ in zip(lv, lv[1:])]; gaps_t += [b_ - a for a, b_ in zip(times, times[1:]) if a is not None and b_ is not None]
            per_game[gr["game_id"][:4]] = [round(x, 1) if x is not None else None for x in times]
        f = lambda xs: f"median {st.median(xs):.1f} (n={len(xs)})" if xs else "n/a"
        print(f"{label}: first level: {f(first_t)} min, {f(firsts_p)} prompts | gap to next level: {f(gaps_t)} min, {f(gaps_p)} prompts")
        print("   level-up times (min): " + ", ".join(f"{g}:{v}" for g, v in sorted(per_game.items()) if v))

if __name__ == "__main__": main()
