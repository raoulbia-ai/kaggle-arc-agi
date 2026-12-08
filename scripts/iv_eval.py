"""IV-1 runner (docs/iv/design-spec.md, docs/iv/prereg.md).

  --selftest        primitive checks (twins, attribution, replay verification)
  --mocks           learner integration gates on the four mock environments
  --game G          real game, one IV-1 run (budget = prereg 4000 unless overridden)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, "src")

OUT = pathlib.Path("results/iv")


def mock_gates():
    """Learner-level integration checks (design-spec section 8).  All must pass before
    any real-game action (prereg order of operations)."""
    from arc_intervene.mocks import MockOneWayIV, F60Dilemma, CondToggle, NonDetMock
    from arc_intervene.loop import run_game

    ok = True

    def chk(name, cond):
        nonlocal ok
        print(f"[{'PASS' if cond else 'FAIL'}] {name}", flush=True)
        ok = ok and cond

    def quiet(*a):
        pass

    # 1. one-way counter: systematic experimentation alone must win the game
    r1 = run_game(None, 2000, log=quiet, env=MockOneWayIV())
    chk(f"OneWay: WIN via twins (levels={r1['levels']}, actions={r1['actions']})",
        r1["levels"] == 2)

    # 2. F60 dilemma: only the controlled mover is credited; the same-colour autonomous
    #    drifter must produce NO validated operator (v1's unfixable case)
    r2 = run_game(None, 4000, log=quiet, env=F60Dilemma())
    a1_move = [v for v in r2["validated"]
               if v["sig"] == ["a", 1] and "moved" in v["event"] and v["event"].startswith("4 ")]
    chk(f"Dilemma: ACTION1 colour-4 move validated "
        f"(validated={[ (v['sig'], v['event']) for v in r2['validated'] ]})", bool(a1_move))
    chk("Dilemma: nothing validated for any other action (drifter never credited)",
        all(v["sig"] == ["a", 1] for v in r2["validated"]))

    # 3. conditional toggle: the scope learner must adopt a key-gated door rule
    #    (colour-5 door event under ACTION1, condition referencing colour 9) AND win by play
    r3 = run_game(None, 20000, log=quiet, env=CondToggle())
    door_rules = [v for v in r3["validated"]
                  if v["sig"] == ["a", 1] and v["event"].startswith("5 ")
                  and v["rule"].get("kind") == "cond"]
    key_cond = [v for v in door_rules if "9" in str(v["rule"].get("sep"))]
    chk(f"CondToggle: door event conditional on a colour-9 feature "
        f"(door_rules={[(v['event'], v['rule'].get('sep')) for v in door_rules]})",
        bool(key_cond))
    chk(f"CondToggle: game won by play (levels={r3['levels']})", r3["levels"] == 20)
    chk("CondToggle: permutation control ran on the adopted rule (p < 0.05 recorded)",
        bool(key_cond) and all(v.get("perm_p") is not None and v["perm_p"] < 0.05
                               for v in key_cond))

    # 3b. IV-2 gate: adjacency AND phase gated interaction verb; agent must validate the
    #     relational rule (distance atom + phase colour) and WIN via exploit chaining
    from arc_intervene.mocks import AdjPhase
    r5 = run_game(None, 40000, log=quiet, env=AdjPhase())
    a5 = [v for v in r5["validated"] if v["sig"] == ["a", 5]
          and v["rule"].get("kind") == "cond"]
    rel = [v for v in a5 if any(str(a[0]).startswith("d1_") for a in v["rule"]["sep"])]
    chk(f"AdjPhase: ACTION5 validated with a relational (d1_*) condition "
        f"(a5 rules={[v['rule'].get('sep') for v in a5]})", bool(rel))
    chk(f"AdjPhase: game won via exploit chaining (levels={r5['levels']})",
        r5["levels"] == 2)

    # 3c. IV-3 gate: phase-gated Sokoban (heldout#2's shape). Must validate a
    #     positive-REWARD push rule with a relational condition and WIN via greedy chains
    from arc_intervene.mocks import PushPhase
    r6 = run_game(None, 70000, log=quiet, env=PushPhase())
    rew = [v for v in r6["validated"]
           if v["event"].startswith("REWARD +") and v["rule"].get("kind") in ("cond", "sound")
           and any(str(a[0]).startswith("d2_") or str(a[0]).startswith("n")
                   for a in v["rule"]["sep"])]
    chk(f"PushPhase: positive-REWARD push rule with relational condition "
        f"(rew rules={[(v['sig'], v['rule'].get('sep')) for v in rew][:3]})", bool(rew))
    chk(f"PushPhase: solved via reward-greedy chaining (levels={r6['levels']})",
        r6["levels"] >= 1)

    # 3d. IV-4 gate: TwoLatch (V3 mechanics as dev) - must WIN via option composition
    from arc_intervene.mocks import TwoLatch
    r7 = run_game(None, 48000, log=quiet, env=TwoLatch())
    comp2 = [c for c in r7.get("compositions", []) if c["depth"] >= 2]
    chk(f"TwoLatch: composition of >=2 options in one trajectory "
        f"(depths={[c['depth'] for c in r7.get('compositions', [])][:8]})", bool(comp2))
    chk(f"TwoLatch: WON via composition (levels={r7['levels']})", r7["levels"] >= 1)

    # 4. nondeterminism: the run must abort with divergence recorded, adopting nothing
    r4 = run_game(None, 2000, log=quiet, env=NonDetMock())
    chk(f"NonDet: excluded via ReplayDivergence (diverged={bool(r4['diverged'])}, "
        f"validated={r4['validated_n']})",
        r4["diverged"] is not None and r4["validated_n"] == 0)

    print(f"\nmock gates: {'ALL PASS' if ok else 'FAILURES PRESENT'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mocks", action="store_true")
    ap.add_argument("--game")
    ap.add_argument("--budget", type=int, default=4000)
    ap.add_argument("--tag", default="iv")
    a = ap.parse_args()
    if a.selftest:
        from arc_intervene.mocks import selftest
        sys.exit(0 if selftest() else 1)
    if a.mocks:
        sys.exit(0 if mock_gates() else 1)
    if a.game:
        from arc_intervene.loop import run_game
        OUT.mkdir(parents=True, exist_ok=True)
        res = run_game(a.game, a.budget, out=OUT / f"{a.game}_{a.tag}.json")
        print(json.dumps({k: res[k] for k in
                          ("actions", "levels", "deaths", "diverged",
                           "validated_n", "conditional_n")}, indent=1))
        print(f"validated: {[v['sig'] for v in res['validated']]}")
        return
    ap.print_help()


if __name__ == "__main__":
    main()
