"""After a death, does the agent repeat the fatal action? Per cell: deaths, share of deaths whose fatal final action
(exact name / family) reappears in the next 1 or 3 executed sequences on the same level, deaths per run, and median
prompts between consecutive deaths. usage: perseveration.py LABEL=DIR ..."""
import json, re, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from stall_inventory import parse_turns
fam = lambda n: n.split("(", 1)[0]

def main():
    for arg in sys.argv[1:]:
        label, d = arg.split("=", 1); b = json.load(open(Path(d) / "benchmark.json"))
        deaths = 0; rep1 = rep3 = fam1 = fam3 = 0; runs_d = 0; gaps = []; d_per_run = []
        for gr in b["game_runs"]:
            k = int(re.search(r"_p(\d+)\.html$", gr["solver_analysis_html"]).group(1)); tx = Path(d) / "transcripts" / f"{gr['game_id']}_p{k}.txt"
            if not tx.exists(): continue
            turns = parse_turns(tx.read_text(errors="replace")); first = next((x for x in turns if x["step"] is not None), None)
            if not first: continue
            maxlv = first["level"] or 0; prev = first["step"] or 0; execs = []  # (turn idx, level, names)
            dl = []
            for i, x in enumerate(turns[1:], start=1):
                step = x["step"] if x["step"] is not None else prev; fresh = step > prev; lvl = x["level"] or 0
                if lvl > maxlv: maxlv = lvl
                if fresh and x["names"]:
                    execs.append((i, maxlv, x["names"]))
                    if x["event"] == "game_over": dl.append(len(execs) - 1)
                prev = step
            d_per_run.append(len(dl)); runs_d += bool(dl)
            for j, idx in enumerate(dl):
                deaths += 1; _, lv, names = execs[idx]; final = names[-1]
                nxt = [e for e in execs[idx + 1: idx + 4] if e[1] == lv]
                if nxt:
                    rep1 += final in nxt[0][2]; fam1 += fam(final) in {fam(n) for n in nxt[0][2]}
                    rep3 += any(final in e[2] for e in nxt); fam3 += any(fam(final) in {fam(n) for n in e[2]} for e in nxt)
                if j + 1 < len(dl): gaps.append(execs[dl[j + 1]][0] - execs[idx][0])
        n = max(deaths, 1)
        print(f"{label:8} deaths {deaths:3d} ({deaths/len(d_per_run):.2f}/run, {runs_d} runs) | fatal action repeated in next seq {rep1/n:.0%}, within 3 {rep3/n:.0%} | same family next {fam1/n:.0%}, within 3 {fam3/n:.0%} | prompts between deaths median {st.median(gaps) if gaps else 'n/a'}")

if __name__ == "__main__": main()
