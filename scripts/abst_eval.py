"""Phase ABST gate runner (docs/iv/phase-abst-prereg.md pre-freeze bars).

  --gates     ALL frozen pre-freeze bars (legacy 6 + invariant G1-G4 + metrics)
  --replay    V6 diagnostic replay (bookkeeping only)
  --one NAME  run a single game with logging (debug)
"""
from __future__ import annotations

import argparse
import json
import sys
import time

sys.path.insert(0, "src")


def make(name):
    from arc_intervene import mocks as M
    from arc_intervene import abst_mocks as A
    return {"OneWay": M.MockOneWayIV, "CondToggle": M.CondToggle,
            "TwoLatch": M.TwoLatch, "AdjPhase": M.AdjPhase,
            "PushPhase": M.PushPhase, "NonDet": M.NonDetMock,
            "ResetRestore": A.ResetRestore, "PosFlood": A.PosFlood,
            "ModeGate": A.ModeGate, "DecoyPersist": A.DecoyPersist}[name]()


def gates():
    from arc_intervene.abst import run_abst
    quiet = lambda *a: None
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}", flush=True)
        ok = ok and cond

    t0 = time.time()
    # ---- legacy gates
    r = run_abst(None, 20000, env=make("OneWay"), log=quiet)
    chk("OneWay WIN", r["win"], f"(actions={r['actions']})")
    r = run_abst(None, 20000, env=make("CondToggle"), log=quiet)
    chk("CondToggle WIN (20 levels)", r["win"],
        f"(actions={r['actions']}, levels={r['levels']})")
    r = run_abst(None, 20000, env=make("TwoLatch"), log=quiet)
    chk("TwoLatch WIN", r["win"],
        f"(actions={r['actions']}, levels={r['levels']})")
    r = run_abst(None, 40000, env=make("AdjPhase"), log=quiet)
    chk("AdjPhase WIN", r["win"],
        f"(actions={r['actions']}, levels={r['levels']})")
    r = run_abst(None, 40000, env=make("PushPhase"), log=quiet)
    chk("PushPhase >=1 level", r["levels"] >= 1,
        f"(actions={r['actions']}, levels={r['levels']}, win={r['win']})")
    r = run_abst(None, 2000, env=make("NonDet"), log=quiet)
    chk("NonDet diverged, nothing certified",
        r["diverged"] is not None and r["certified_n"] == 0,
        f"(diverged={r['diverged']!r})")

    # ---- G1 ResetRestore: win + 100% correct persistence classes + G5 reuse
    r = run_abst(None, 20000, env=make("ResetRestore"), log=quiet)
    chk("G1 ResetRestore WIN (2 levels)", r["win"],
        f"(actions={r['actions']})")
    cls = r["classes"]
    chk("G1 persistent variable = persistent+reset-restored",
        cls.get("(5, 4)") == "persistent+reset-restored",
        f"(got {cls.get('(5, 4)')!r})")
    chk("G1 reversible variable = reversible",
        cls.get("(1, 4)") == "reversible", f"(got {cls.get('(1, 4)')!r})")
    la = r["level_actions"]
    chk("G5 reuse: level 2 in < 1/2 of level-1 actions",
        len(la) >= 2 and (la[1] - la[0]) < la[0] / 2,
        f"(level1={la[0] if la else '?'}, "
        f"level2={la[1] - la[0] if len(la) > 1 else '?'})")

    # ---- G2 PosFlood: win + compression + duplicate-experiment bound
    r = run_abst(None, 20000, env=make("PosFlood"), log=quiet)
    chk("G2 PosFlood WIN", r["win"], f"(actions={r['actions']})")
    chk("G2 compression >=10x (abstract <= raw/10)",
        r["abstract_states"] * 10 <= r["raw_states"],
        f"(abstract={r['abstract_states']}, raw={r['raw_states']})")
    dup = r["dup_exp"] / max(1, r["total_exp"])
    chk("G2 duplicate experiments <= 20%", dup <= 0.20,
        f"(dup={r['dup_exp']}/{r['total_exp']} = {100*dup:.0f}%)")

    # ---- G3 ModeGate: win <= 3000 + composition depth >= 2
    r = run_abst(None, 20000, env=make("ModeGate"), log=quiet)
    chk("G3 ModeGate WIN (2 levels) <= 3000", r["win"] and r["actions"] <= 3000,
        f"(actions={r['actions']}, win={r['win']})")
    chk("G3 composition depth >= 2 recorded", r["max_comp_depth"] >= 2,
        f"(max depth={r['max_comp_depth']})")
    chk("G3 seal = persistent+reset-restored",
        r["classes"].get("(2, 9)") == "persistent+reset-restored",
        f"(got {r['classes'].get('(2, 9)')!r})")

    # ---- G4 DecoyPersist: decoy does not absorb the drive
    r = run_abst(None, 20000, env=make("DecoyPersist"), log=quiet)
    chk("G4 DecoyPersist WIN", r["win"], f"(actions={r['actions']})")

    print(f"\nabst gates: {'ALL PASS' if ok else 'FAILURES PRESENT'} "
          f"({time.time() - t0:.0f}s)")
    return ok


def v6_replay():
    import numpy as np
    from arc_intervene.abst import replay_bookkeeping
    calls = json.load(open("results/iv/heldout6_trace.json"))
    grids = np.load("results/iv/heldout6_trace.npz")["grids"]
    r = replay_bookkeeping(calls, grids)
    print(json.dumps({k: v for k, v in r.items() if k != "classes"}, indent=1))
    print("key classes:")
    for k in ["(2, 5)", "('Z',)"]:
        print(f"  {k}: {r['classes'].get(k)!r}")
    ok = r["classes"].get("(2, 5)") == "persistent+reset-restored" \
        and r["abstract_states"] <= 134
    print(f"[{'PASS' if ok else 'FAIL'}] V6 replay: seal persistent+reset-restored "
          f"and abstract states <= 134 (got {r['abstract_states']})")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--one")
    ap.add_argument("--budget", type=int, default=20000)
    a = ap.parse_args()
    if a.gates:
        sys.exit(0 if gates() else 1)
    if a.replay:
        sys.exit(0 if v6_replay() else 1)
    if a.one:
        from arc_intervene.abst import run_abst
        r = run_abst(None, a.budget, env=make(a.one))
        print(json.dumps({k: v for k, v in r.items()
                          if k not in ("options", "compositions")}, indent=1))
        for o in r["options"][:15]:
            print(" ", o)
        print(" compositions:", r["compositions"][-10:])
        return
    ap.print_help()


if __name__ == "__main__":
    main()
