"""Where do a cell's levels come from? Per run: deaths, levels, levels completed AFTER the run's first death (where death-
knowledge retention could matter), and the median number of prompts between a death and the next level-up.
usage: postdeath_levels.py LABEL=DIR [LABEL=DIR ...]"""
import json, re, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from stall_inventory import parse_turns

def run_events(t):
    turns = parse_turns(t); first = next((x for x in turns if x["step"] is not None), None)
    if not first: return []
    maxlv = first["level"] or 0; prev = first["step"] or 0; ev = []
    for x in turns[1:]:
        step = x["step"] if x["step"] is not None else prev; fresh = step > prev; lvl = x["level"] or 0
        if lvl > maxlv: maxlv = lvl; ev.append(("level", x["i"]))
        elif fresh and x["event"] == "game_over": ev.append(("death", x["i"]))
        prev = step
    return ev

def main():
    cells = {}
    for arg in sys.argv[1:]:
        label, d = arg.split("=", 1); rows = {}
        b = json.load(open(Path(d) / "benchmark.json"))
        for gr in b["game_runs"]:
            k = int(re.search(r"_p(\d+)\.html$", gr["solver_analysis_html"]).group(1)); tx = Path(d) / "transcripts" / f"{gr['game_id']}_p{k}.txt"
            if not tx.exists(): continue
            ev = run_events(tx.read_text(errors="replace")); g = gr["game_id"][:4]
            deaths = [i for e, i in ev if e == "death"]; levels = [i for e, i in ev if e == "level"]
            post = [i for i in levels if deaths and i > deaths[0]]
            gaps = [min(i - dth for dth in deaths if dth < i) for i in post]
            rows[g] = {"deaths": len(deaths), "levels": len(levels), "post_death_levels": len(post), "gaps": gaps}
        cells[label] = rows
    games = sorted(set(g for r in cells.values() for g in r)); labels = list(cells)
    print("game   " + "  ".join(f"{l:>22}" for l in labels) + "     (deaths / levels / levels after 1st death)")
    for g in games: print(f"{g}   " + "  ".join(f"{cells[l].get(g, {}).get('deaths', '-'):>6} / {cells[l].get(g, {}).get('levels', '-'):>2} / {cells[l].get(g, {}).get('post_death_levels', '-'):>2}      " for l in labels))
    for l in labels:
        r = cells[l]; gaps = [x for v in r.values() for x in v["gaps"]]
        print(f"{l}: deaths {sum(v['deaths'] for v in r.values())}, levels {sum(v['levels'] for v in r.values())}, after-first-death levels {sum(v['post_death_levels'] for v in r.values())}, runs with a death {sum(1 for v in r.values() if v['deaths'])}, median prompts death->next level {st.median(gaps) if gaps else 'n/a'}")

if __name__ == "__main__": main()
