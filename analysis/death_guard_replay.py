"""Offline replay of a DEATH-CONTEXT GUARD on the 100 control transcripts: if the harness had refused to re-execute, on the
same level, an action sequence whose final action (or final 3 actions) already ended in GAME_OVER, how many deaths would
have been intercepted, and how much budget would that have freed? Also how often the guard would fire on a NON-fatal
sequence (false positives: the same final action appears in a sequence that did not die) — the cost of blocking.
usage: death_guard_replay.py OUT_DIR ..."""
import json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from stall_inventory import parse_turns

def main():
    blocked1 = blocked3 = deaths = fp1 = fp3 = fresh_seqs = 0; freed = 0.0; per_game = defaultdict(lambda: [0, 0, 0])
    for d in sys.argv[1:]:
        b = json.load(open(Path(d) / "benchmark.json"))
        for gr in b["game_runs"]:
            k = int(re.search(r"_p(\d+)\.html$", gr["solver_analysis_html"]).group(1)); tx = Path(d) / "transcripts" / f"{gr['game_id']}_p{k}.txt"
            if not tx.exists(): continue
            turns = parse_turns(tx.read_text(errors="replace")); g = gr["game_id"][:4]
            wc = [float(e["wallclock_seconds"]) for e in gr["history"]]; t0 = wc[0] if wc else 0.0
            tstep = lambda s: (wc[min(max(s, 1), len(wc)) - 1] - t0) if wc and s else 0.0
            first = next((x for x in turns if x["step"] is not None), None)
            if not first: continue
            maxlv = first["level"] or 0; prev = first["step"] or 0; anchor_t = 0.0
            fatal1, fatal3 = set(), set(); recent = []
            for x in turns[1:]:
                step = x["step"] if x["step"] is not None else prev; fresh = step > prev
                lvl = x["level"] or 0
                if lvl > maxlv: maxlv = lvl; fatal1, fatal3 = set(), set(); recent = []; anchor_t = tstep(step)
                if fresh and x["names"]:
                    fresh_seqs += 1
                    seq = list(x["names"]); last1 = seq[-1]; last3 = tuple((recent + seq)[-3:])
                    died = x["event"] == "game_over"
                    if last1 in fatal1:
                        if died: blocked1 += 1; freed += tstep(step) - anchor_t; per_game[g][0] += 1
                        else: fp1 += 1; per_game[g][1] += 1
                    if last3 in fatal3:
                        if died: blocked3 += 1
                        else: fp3 += 1
                    if died:
                        deaths += 1; per_game[g][2] += 1; fatal1.add(last1); fatal3.add(last3); anchor_t = tstep(step); recent = []
                    else:
                        recent = (recent + seq)[-6:]
                prev = step
    print(f"deaths={deaths} | final-action guard would intercept {blocked1} ({blocked1/max(deaths,1):.0%}) freeing {freed/3600:.1f} h ({freed/(100*7920):.1%} of budget) | final-3 guard intercepts {blocked3}")
    print(f"false positives (guard fires on a sequence that did NOT die): final-action {fp1}, final-3 {fp3}, out of {fresh_seqs} executed sequences ({fp1/max(fresh_seqs,1):.1%} / {fp3/max(fresh_seqs,1):.1%})")
    print("per game [intercepted deaths, false positives, deaths]:", {g: v for g, v in sorted(per_game.items(), key=lambda kv: -kv[1][2])[:8]})

if __name__ == "__main__": main()
