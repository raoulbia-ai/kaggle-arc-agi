"""Mechanism checks behind the two candidate original levers (death-loop memory; exploration coverage during stall).
(a) Death cost: steps and seconds from the previous level-up/death/start to each death = budget lost to a death loop.
(b) Novelty->progress: for each level-up, did the sequence that produced it use an action NAME never used before on that
    level (keyboard) or a never-clicked cell (mouse)?  Compare with the base rate of novel-action sequences overall.
(c) No-action turn cost: seconds per turn in the stall window x no-action turns.
usage: stall_mechanisms.py OUT_DIR [...]"""
import json, re, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from stall_inventory import parse_turns


def main():
    death_steps, death_secs, novel_at_up, novel_base, noact_secs, turn_secs = [], [], [], [], [], []
    per_game_death = {}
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
            maxlv = first["level"] or 0; prev = first["step"] or 0; anchor_step = prev; anchor_t = 0.0
            used_names = set(); used_cells = set()
            g = gr["game_id"][:4]
            n_turns = 0; n_noact = 0
            for x in turns[1:]:
                step = x["step"] if x["step"] is not None else prev; delta = max(0, step - prev)
                fresh = delta > 0
                lvl = x["level"] or 0; up = lvl > maxlv
                names = [nm for nm in x["names"]] if fresh else []
                kb = {nm.split("(")[0] for nm in names if not nm.startswith("MOUSE")}; cells = {nm for nm in names if nm.startswith("MOUSE")}
                novel = bool((kb - used_names) or (cells - used_cells))
                if fresh:
                    novel_base.append(novel)
                if up:
                    novel_at_up.append(novel); maxlv = lvl; anchor_step = step; anchor_t = tstep(step); used_names.clear(); used_cells.clear()
                elif x["event"] == "game_over" and fresh:
                    death_steps.append(step - anchor_step); death_secs.append(tstep(step) - anchor_t)
                    per_game_death.setdefault(g, []).append(step - anchor_step); anchor_step = step; anchor_t = tstep(step)
                used_names |= kb; used_cells |= cells
                n_turns += 1; n_noact += (not fresh)
                prev = step
            span = (wc[-1] - t0) if wc else 0.0
            if n_turns: turn_secs.append(span / n_turns); noact_secs.append(n_noact * span / n_turns)
    print(f"(a) deaths={len(death_steps)} | actions lost per death: median {st.median(death_steps):.0f}, mean {st.mean(death_steps):.0f} | seconds lost per death: median {st.median(death_secs):.0f}, mean {st.mean(death_secs):.0f} | total lost {sum(death_secs)/3600:.1f} h of {100*7920/3600:.0f} h ({sum(death_secs)/(100*7920):.1%})")
    print("    per game (deaths, median actions lost):", {g: (len(v), int(st.median(v))) for g, v in sorted(per_game_death.items(), key=lambda kv: -len(kv[1]))[:8]})
    print(f"(b) level-ups preceded by a NOVEL action (never used on that level): {sum(novel_at_up)}/{len(novel_at_up)} = {st.mean(novel_at_up):.0%} | base rate of novel-action sequences among all acting turns: {st.mean(novel_base):.0%}")
    print(f"(c) seconds per analyzer turn: median {st.median(turn_secs):.0f}s | no-action turns cost median {st.median(noact_secs)/60:.1f} min per run, total {sum(noact_secs)/3600:.1f} h of {100*7920/3600:.0f} h ({sum(noact_secs)/(100*7920):.1%})")


if __name__ == "__main__":
    main()
