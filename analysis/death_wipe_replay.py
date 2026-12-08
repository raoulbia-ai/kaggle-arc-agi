"""Does the harness's wipe of the carried world model on GAME_OVER (tool_agent._update_summarized_knowledge_from_step_summary)
expose the agent to repeat deaths? Per death: was a carried block present in the prompt BEFORE the fatal sequence (pre),
absent in the death report (post = the wipe, observable in the transcript), how many turns until it is re-populated; per
REPEAT death (same level, same final action as an earlier death in the run): turn gap since that earlier death, whether the
raw record is beyond the context horizon (~HORIZON turns at ~5.5k tokens/turn vs a 31,744-token budget), and whether the
carried model had been re-populated in between. usage: death_wipe_replay.py OUT_DIR ..."""
import json, re, statistics as st, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from stall_inventory import parse_turns, PROMPT
HORIZON = 5; CARRIED = "Working world model carried from earlier turns"

def compute(dirs):
    """Return the per-cell metrics (also used by ledger/ledger_runner.py for the pre-registered P1 gate)."""
    deaths = []; repeats = []; games = defaultdict(Counter); budget_exposed = 0.0; runs = 0
    for d in dirs:
        b = json.load(open(Path(d) / "benchmark.json"))
        for gr in b["game_runs"]:
            k = int(re.search(r"_p(\d+)\.html$", gr["solver_analysis_html"]).group(1)); tx = Path(d) / "transcripts" / f"{gr['game_id']}_p{k}.txt"
            if not tx.exists(): continue
            t = tx.read_text(errors="replace"); turns = parse_turns(t); bodies = [m.group(1) for m in PROMPT.finditer(t)]
            carried = [CARRIED in body for body in bodies]; g = gr["game_id"][:4]; runs += 1
            wc = [float(e["wallclock_seconds"]) for e in gr["history"]]; t0 = wc[0] if wc else 0.0
            tstep = lambda s: (wc[min(max(s, 1), len(wc)) - 1] - t0) if wc and s else 0.0
            first = next((x for x in turns if x["step"] is not None), None)
            if not first: continue
            maxlv = first["level"] or 0; prev = first["step"] or 0; last_death = {}  # (level, final) -> (turn idx, step)
            for i, x in enumerate(turns):
                if i == 0: continue
                step = x["step"] if x["step"] is not None else prev; fresh = step > prev; lvl = x["level"] or 0
                if lvl > maxlv: maxlv = lvl; last_death = {}
                if fresh and x["event"] == "game_over" and x["names"]:
                    final = x["names"][-1]; pre = carried[i - 1]; post = carried[i]
                    repop = next((j - i for j in range(i + 1, len(carried)) if carried[j]), None)
                    rec = {"g": g, "i": i, "pre": pre, "post": post, "repop": repop}; deaths.append(rec); games[g]["deaths"] += 1
                    if pre: games[g]["pre_carried"] += 1
                    key = (maxlv, final)
                    if key in last_death:
                        pi, pstep = last_death[key]; gap = i - pi; between = any(carried[pi + 1:i])
                        exposed = (gap > HORIZON) and not between
                        repeats.append({"g": g, "gap": gap, "beyond": gap > HORIZON, "repop_between": between, "exposed": exposed, "pre_first": deaths and any(r["i"] == pi and r["pre"] for r in deaths)})
                        games[g]["repeats"] += 1
                        if exposed: games[g]["exposed"] += 1; budget_exposed += tstep(step) - tstep(pstep)
                    last_death[key] = (i, step)
                prev = step
    n = len(deaths); m = len(repeats); beyond = sum(r["beyond"] for r in repeats)
    return {"runs": runs, "deaths": n, "repeats": m, "repeats_beyond_horizon": beyond, "beyond_share_of_deaths": beyond / n if n else 0.0,
            "budget_exposed_share": budget_exposed / (runs * 7920) if runs else 0.0, "_deaths": deaths, "_repeats": repeats, "_games": games}


def main():
    r = compute(sys.argv[1:]); deaths, repeats, games, runs = r["_deaths"], r["_repeats"], r["_games"], r["runs"]; budget_exposed = r["budget_exposed_share"] * runs * 7920
    n = len(deaths); pre = sum(r["pre"] for r in deaths); wiped = sum(1 for r in deaths if r["pre"] and not r["post"])
    lat = [r["repop"] for r in deaths if r["pre"] and r["repop"] is not None]; never = sum(1 for r in deaths if r["pre"] and r["repop"] is None)
    print(f"runs={runs} deaths={n}: carried model present before the fatal sequence in {pre} ({pre/max(n,1):.0%}); of those, absent in the death report (wipe observed) {wiped} ({wiped/max(pre,1):.0%})")
    print(f"re-population after a wiped death: median {st.median(lat) if lat else 'n/a'} turns (n={len(lat)}), never re-populated {never} ({never/max(pre,1):.0%})")
    m = len(repeats); beyond = sum(r["beyond"] for r in repeats); rb = sum(r["repop_between"] for r in repeats); ex = sum(r["exposed"] for r in repeats)
    print(f"repeat deaths (same level+final action) = {m} ({m/max(n,1):.0%} of deaths): gap > {HORIZON} turns (raw record evicted) {beyond} ({beyond/max(m,1):.0%}); carried model re-populated in between {rb}; WIPE-EXPOSED (evicted and no carried model) {ex} ({ex/max(m,1):.0%})")
    print(f"gap distribution (turns): {sorted(Counter(min(r['gap'], 20) for r in repeats).items())}")
    print(f"budget spent in wipe-exposed repeat loops: {budget_exposed/3600:.1f} h = {budget_exposed/(runs*7920):.1%} of {runs} runs' budget")
    print("per game:", {g: dict(c) for g, c in sorted(games.items(), key=lambda kv: -kv[1]['deaths'])[:8]})

if __name__ == "__main__": main()
