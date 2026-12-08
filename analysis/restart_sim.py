"""Restart-on-no-progress: if a run has no level by T minutes, restart the agent (fresh context, same game) and give the
remaining 132-T minutes to an independent attempt. Expected first-level completions per 25 games from the empirical
per-game first-level-time distributions of the given cells (benchmark.json only: actions_per_level -> history wallclock).
Gain = fresh-attempt successes; loss = first attempts that would have succeeded after T. usage: restart_sim.py DIR..."""
import json, sys
from collections import defaultdict
from pathlib import Path
BUDGET = 132.0

def first_level_minutes(gr):
    apl = gr.get("actions_per_level") or []; h = gr["history"]
    if not apl or int(gr.get("levels_completed") or 0) < 1 or not h: return None
    idx = int(apl[0]); idx = min(max(idx, 1), len(h)); return (h[idx - 1]["wallclock_seconds"] - h[0]["wallclock_seconds"]) / 60

def main():
    times = defaultdict(list); cells = 0
    for d in sys.argv[1:]:
        b = json.load(open(Path(d) / "benchmark.json")); cells += 1
        for gr in b["game_runs"]: times[gr["game_id"][:4]].append(first_level_minutes(gr))
    P = lambda g, t: sum(1 for x in times[g] if x is not None and x <= t) / len(times[g])
    base = sum(P(g, BUDGET) for g in times)
    print(f"cells={cells} games={len(times)} | baseline expected first-level completions per 25 games: {base:.2f} (empirical per-cell: {[sum(1 for g in times for x in [times[g][i]] if x is not None) for i in range(cells)]})")
    print("late first levels (> 60 min):", sum(1 for g in times for x in times[g] if x is not None and x > 60), "of", sum(1 for g in times for x in times[g] if x is not None))
    for T in (30, 40, 50, 60, 75, 90):
        one = sum(P(g, T) + (1 - P(g, T)) * P(g, BUDGET - T - 1) for g in times)
        two = sum(P(g, T) + (1 - P(g, T)) * (P(g, T) + (1 - P(g, T)) * P(g, max(BUDGET - 2 * T - 2, 0))) for g in times)
        gain = sum((1 - P(g, T)) * P(g, BUDGET - T - 1) for g in times); loss = sum(P(g, BUDGET) - P(g, T) for g in times)
        print(f"restart at T={T:>2} min: expected {one:.2f} (1 restart) / {two:.2f} (up to 2)  | gain {gain:.2f}  loss {loss:.2f}  | net vs baseline {one - base:+.2f} / {two - base:+.2f}")
    never = [g for g in times if P(g, BUDGET) == 0]; print("games with no first level in any cell:", never)
    print("per-game P(first level within budget) and times:", {g: (round(P(g, BUDGET), 2), [round(x) if x is not None else None for x in times[g]]) for g in sorted(times)})

if __name__ == "__main__": main()
