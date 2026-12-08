"""Record 4,000-step explore-v1 playthroughs (seeds 1,2,3) for the certified
games that do not yet have them (step 3 breadth, endgame plan #2). CPU-only."""
import pathlib
import sys
sys.path.insert(0, "src")
from arc_agi import Arcade, OperationMode
from arc_action_economy.explore import record

GAMES = ["bp35", "cd82", "cn04", "dc22", "g50t", "ka59", "ls20",
         "s5i5", "sc25", "sk48", "tr87", "tu93", "wa30"]
arc = Arcade(operation_mode=OperationMode.OFFLINE)
for g in GAMES:
    for s in (1, 2, 3):
        p = pathlib.Path(f"results/screen/probes_{g}_s{s}_n4000.json")
        if p.exists():
            print(f"skip {p}", flush=True)
            continue
        print(f"recording {g} s{s} ...", flush=True)
        record(arc, g, s, steps=4000)
print("RECORDINGS DONE", flush=True)
