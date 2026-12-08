"""Do deaths recur with the same action context? For every death after the first on a level (same run), compare the
final action (name / click cell) and the final 3 actions of the fatal sequence with all earlier deaths on that level.
Also: budget lost to REPEAT deaths only (2nd+ death on the same level) = the avoidable share.
usage: death_recurrence.py OUT_DIR [...]"""
import json, re, statistics as st, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from stall_inventory import parse_turns


def main():
    tot = rep = same_last = same_last3 = 0; rep_secs = 0.0; all_secs = 0.0; per_game = {}
    for d in sys.argv[1:]:
        b = json.load(open(Path(d) / "benchmark.json"))
        for gr in b["game_runs"]:
            k = int(re.search(r"_p(\d+)\.html$", gr["solver_analysis_html"]).group(1))
            tx = Path(d) / "transcripts" / f"{gr['game_id']}_p{k}.txt"
            if not tx.exists(): continue
            turns = parse_turns(tx.read_text(errors="replace"))
            wc = [float(e["wallclock_seconds"]) for e in gr["history"]]; t0 = wc[0] if wc else 0.0
            tstep = lambda s: (wc[min(max(s, 1), len(wc)) - 1] - t0) if wc and s else 0.0
            first = next((x for x in turns if x["step"] is not None), None)
            if not first: continue
            maxlv = first["level"] or 0; prev = first["step"] or 0; anchor_t = 0.0
            recent = []            # rolling list of executed action names (fresh sequences only)
            deaths_on_level = []   # (last, last3) signatures of earlier deaths on the current level
            g = gr["game_id"][:4]
            for x in turns[1:]:
                step = x["step"] if x["step"] is not None else prev; fresh = step > prev
                if fresh: recent.extend(x["names"])
                lvl = x["level"] or 0
                if lvl > maxlv:
                    maxlv = lvl; deaths_on_level = []; recent = []; anchor_t = tstep(step)
                elif x["event"] == "game_over" and fresh:
                    tot += 1; lost = tstep(step) - anchor_t; all_secs += lost; anchor_t = tstep(step)
                    sig1 = recent[-1] if recent else None; sig3 = tuple(recent[-3:])
                    pg = per_game.setdefault(g, {"deaths": 0, "repeat": 0, "same_last": 0, "same_last3": 0})
                    pg["deaths"] += 1
                    if deaths_on_level:
                        rep += 1; rep_secs += lost; pg["repeat"] += 1
                        if sig1 is not None and any(sig1 == s1 for s1, _ in deaths_on_level): same_last += 1; pg["same_last"] += 1
                        if sig3 and any(sig3 == s3 for _, s3 in deaths_on_level): same_last3 += 1; pg["same_last3"] += 1
                    deaths_on_level.append((sig1, sig3)); recent = []
                prev = step
    print(f"deaths={tot} | repeat deaths (2nd+ on the same level in the same run)={rep} ({rep/max(tot,1):.0%})")
    print(f"repeat deaths whose FINAL action matches an earlier death on that level: {same_last}/{rep} ({same_last/max(rep,1):.0%}); final 3 actions match: {same_last3}/{rep} ({same_last3/max(rep,1):.0%})")
    print(f"budget lost to all death attempts: {all_secs/3600:.1f} h | to REPEAT deaths only (avoidable share): {rep_secs/3600:.1f} h = {rep_secs/(100*7920):.1%} of the 220 h")
    print("per game:", {g: v for g, v in sorted(per_game.items(), key=lambda kv: -kv[1]['deaths'])[:9]})


if __name__ == "__main__":
    main()
