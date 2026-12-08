"""Check 3 of 4: one full residual example per game -- the heuristic's proposal
goes IN with the frame, only the correction comes OUT. Also prints the
round-trip guarantee (correction applied to proposal == true transaction) and
the all-"ok" floor, which by construction equals the heuristic.

Usage: python scripts/show_residual_example.py [--conn8] [--seed 1] [--test-seed 2]
"""

import sys

import numpy as np

sys.path.insert(0, "src")

from arc_action_economy.encoding import transition_delta
from arc_action_economy.obj_data import load_split, score
from arc_action_economy.objects import transactions
from arc_action_economy.residual import RESIDUAL_VERSION, Heuristic, all_ok_answer, apply_answer, prompt, target

CONN8 = "--conn8" in sys.argv
SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 1
TEST_SEED = int(sys.argv[sys.argv.index("--test-seed") + 1]) if "--test-seed" in sys.argv else 2
GAMES = ["ar25", "m0r0", "sp80", "re86"]

ok_all = True
for g in GAMES:
    train, dev, test, src = load_split(g, SEED, CONN8, test_seed=TEST_SEED)
    h = Heuristic(train)
    # pick the first test transition where the correction is NOT all-ok, so the example shows work
    ex = next((t for t in test if target(t[0], t[2], t[1], h).strip() != all_ok_answer(t[0], t[1], h).strip()), test[0])
    pobjs, act, cobjs, ga, gb, bg = ex
    p, a = prompt(pobjs, act, h), target(pobjs, cobjs, act, h)
    back = apply_answer(a, pobjs, act, h)
    rt = score(back, ex)["f1"]
    fails = sum(1 for t in train + dev + test
                if transition_delta(t[3], t[4]) and score(apply_answer(target(t[0], t[2], t[1], h), t[0], t[1], h), t)["f1"] < 0.999)
    floor = float(np.mean([score(apply_answer(all_ok_answer(t[0], t[1], h), t[0], t[1], h), t)["f1"] for t in test]))
    ok = fails == 0
    ok_all &= ok
    print(f"=== {g} ({RESIDUAL_VERSION}, {src.name}) | train {len(train)} dev {len(dev)} test {len(test)} | "
          f"round-trip failures {fails} | heuristic floor (all-ok) on test {floor:.3f}  {'OK' if ok else 'FAIL'}")
    print("INPUT:")
    for line in p.split("\n"):
        print("   " + (line if len(line) < 160 else line[:157] + "..."))
    print("OUTPUT (target):")
    print("   " + a.strip())
    print(f"   -> applied to the proposal = {back[:120]}{'...' if len(back) > 120 else ''}  (F1 vs truth {rt:.3f})\n")
print(f"CHECK residual: {'PASS' if ok_all else 'FAIL'} (every target round-trips to the true transaction)")
sys.exit(0 if ok_all else 1)
