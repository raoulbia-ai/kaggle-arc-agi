"""PRD v2 gate G2 / R2.3: certify games across three playthroughs.

`screen_prediction.py` judges one playthrough. This applies the rule that costs
nothing and has already saved this project twice:

    **the WORST playthrough must pass, not the average.**

F12 measured single-playthrough swings of +/-0.4 on the same game, and F10 was a
finding written from one 40-point fit that flipped sign when more data arrived.
A game that qualifies on two playthroughs and fails on the third is a game whose
usefulness depends on which recording you happened to look at.

Reports, per game: the worst verdict, the worst headroom (how much room a model
has above the do-nothing floor), and the best score a lookup-table baseline
reaches on ANY playthrough -- because a game only has to be a lookup table once
to be worthless.

Usage: python scripts/certify_games.py [steps] [seeds_csv]
"""

import json
import pathlib
import sys

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 120
SEEDS = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 3]

runs = {}
for s in SEEDS:
    p = pathlib.Path(f"results/screen/predict_screen_s{s}_n{STEPS}.json")
    if not p.exists():
        sys.exit(f"missing {p} - run scripts/screen_prediction.py {STEPS} {s} first")
    runs[s] = json.loads(p.read_text())

games = sorted(set.intersection(*(set(r) for r in runs.values())))
missing = sorted(set.union(*(set(r) for r in runs.values())) - set(games))
if missing:
    print(f"!! not present in every playthrough, excluded: {missing}\n")

RANK = {"USABLE": 3, "low headroom": 2,
        "TRIVIAL (lookup table)": 1, "DEAD (almost nothing ever changes)": 0}

print(f"certifying {len(games)} games over playthroughs {SEEDS} @ {STEPS} steps")
print(f"rule: worst playthrough decides\n")
print(f"{'game':>6} {'headroom: worst':>16} {'best':>7} {'spread':>7} "
      f"{'lookup max':>11}  worst verdict")

certified, rejected = [], []
rows = {}
for g in games:
    hs = [runs[s][g]["headroom"] for s in SEEDS]
    rep = [runs[s][g]["repeat_f1"] for s in SEEDS]
    verds = [runs[s][g]["verdict"] for s in SEEDS]
    worst = min(verds, key=lambda v: RANK[v])
    rows[g] = {"headroom_worst": min(hs), "headroom_best": max(hs),
               "headroom_spread": max(hs) - min(hs), "repeat_f1_max": max(rep),
               "verdicts": dict(zip(map(str, SEEDS), verds)), "worst_verdict": worst}
    flag = "" if worst == "USABLE" else "   <-- rejected"
    print(f"{g:>6} {min(hs):>16.3f} {max(hs):>7.3f} {max(hs)-min(hs):>7.3f} "
          f"{max(rep):>11.3f}  {worst}{flag}")
    (certified if worst == "USABLE" else rejected).append(g)

print(f"\nCERTIFIED ({len(certified)}): {certified}")
print(f"rejected  ({len(rejected)}): {rejected}")

# a game that passes on one playthrough but not another is the exact failure
# mode this gate exists to catch - name them explicitly
unstable = [g for g in games
            if len(set(rows[g]["verdicts"].values())) > 1]
print(f"\nverdict disagreed across playthroughs for {len(unstable)}: {unstable}")
print("(these would have been miscertified by a single-playthrough screen)")

out = pathlib.Path(f"results/screen/certified_n{STEPS}_seeds{'-'.join(map(str, SEEDS))}.json")
out.write_text(json.dumps({"steps": STEPS, "seeds": SEEDS, "rule": "worst playthrough decides",
                           "certified": certified, "rejected": rejected,
                           "unstable_verdict": unstable, "games": rows}, indent=1))
print(f"\nwritten to {out}")
