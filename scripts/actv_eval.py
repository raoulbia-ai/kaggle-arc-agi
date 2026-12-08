"""Phase ACTV gate runner (docs/iv/phase-actv-prereg.md bars B1-B9).

  --gates     B1-B7 (new synthetics) + B8 (full ABST regression, new agent)
  --replay    B9: bounded V7 diagnostic replay (bookkeeping only)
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
    from arc_intervene import actv_mocks as V
    return {"OneWay": M.MockOneWayIV, "CondToggle": M.CondToggle,
            "TwoLatch": M.TwoLatch, "AdjPhase": M.AdjPhase,
            "PushPhase": M.PushPhase, "NonDet": M.NonDetMock,
            "ResetRestore": A.ResetRestore, "PosFlood": A.PosFlood,
            "ModeGate": A.ModeGate, "DecoyPersist": A.DecoyPersist,
            "RareCondToggle": V.RareCondToggle, "RareCondClock": V.RareCondClock,
            "RareCondClockShort": V.RareCondClockShort, "FalseCorr": V.FalseCorr,
            "CondPassage": V.CondPassage, "DecoyRare": V.DecoyRare}[name]()


def _delib(r, frag):
    """Deliberate trials for the option whose key repr contains frag."""
    return sum(v for k, v in r["deliberate"].items() if frag in k)


def gates():
    from arc_intervene.actv import run_actv
    quiet = lambda *a: None
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}", flush=True)
        ok = ok and cond

    t0 = time.time()
    # ---- B1 T1a
    r = run_actv(None, 20000, env=make("RareCondToggle"), log=quiet)
    d = _delib(r, "(5, 5), 8, 9")
    chk("B1 T1a WIN", r["win"], f"(actions={r['actions']})")
    chk("B1 gated option certified, <=10 deliberate trials",
        any("(5, 5), 8, 9" in o["outcome"] and o["certified"]
            for o in r["options"]) and d <= 10, f"(deliberate={d})")
    chk("B1 composition depth >= 2", r["max_comp_depth"] >= 2,
        f"(depth={r['max_comp_depth']})")
    chk("B7 T1a reexec < 20%", r["reexec_frac"] < 0.20,
        f"(reexec={r['reexec_frac']})")

    # ---- B2 T1b
    r = run_actv(None, 20000, env=make("RareCondClock"), log=quiet)
    d = _delib(r, "(5, 5), 8, 9")
    chk("B2 T1b WIN", r["win"], f"(actions={r['actions']})")
    chk("B2 clock-gated option certified, <=10 deliberate",
        any("(5, 5), 8, 9" in o["outcome"] and o["certified"]
            for o in r["options"]) and d <= 10, f"(deliberate={d})")
    chk("B7 T1b reexec < 20%", r["reexec_frac"] < 0.20,
        f"(reexec={r['reexec_frac']})")

    # ---- B3 T2
    r = run_actv(None, 20000, env=make("FalseCorr"), log=quiet)
    dev = [o for o in r["options"] if "(5, 5), 8, 9" in o["outcome"]]
    false_req = any("(1, 5)" in k for o in dev for k in o["req"])
    false_ec = any("(1, 5)" in v for v in r["entry_conds"].values())
    chk("B3 T2 WIN", r["win"], f"(actions={r['actions']})")
    chk("B3 no false enabling context adopted",
        not false_req and not false_ec,
        f"(req keys={[list(o['req']) for o in dev]})")

    # ---- B4 T3
    r = run_actv(None, 20000, env=make("CondPassage"), log=quiet)
    chk("B4 T3 WIN", r["win"], f"(actions={r['actions']})")
    chk("B4 entry condition adopted for the passage value",
        any("10" == k or k == "10" for k in r["entry_conds"]),
        f"(entry_conds={r['entry_conds']})")
    chk("B7 T3 reexec < 20%", r["reexec_frac"] < 0.20,
        f"(reexec={r['reexec_frac']})")

    # ---- B5 T4
    r = run_actv(None, 20000, env=make("RareCondClockShort"), log=quiet)
    d = _delib(r, "(5, 5), 8, 9")
    chk("B5 T4 WIN (certification across episodes)", r["win"],
        f"(actions={r['actions']}, deaths={r['deaths']})")
    chk("B5 <=10 deliberate trials total", d <= 10, f"(deliberate={d})")
    chk("B7 T4 reexec < 20%", r["reexec_frac"] < 0.20,
        f"(reexec={r['reexec_frac']})")

    # ---- B6 T6
    r = run_actv(None, 20000, env=make("DecoyRare"), log=quiet)
    dd = _delib(r, "(6, 2), 11, 12")
    chk("B6 T6 WIN", r["win"], f"(actions={r['actions']})")
    chk("B6 decoy deliberate trials <= 6", dd <= 6, f"(decoy delib={dd})")

    # ---- B8 full ABST regression with the NEW agent
    r = run_actv(None, 20000, env=make("OneWay"), log=quiet)
    chk("B8 OneWay WIN", r["win"], f"({r['actions']})")
    r = run_actv(None, 20000, env=make("CondToggle"), log=quiet)
    chk("B8 CondToggle WIN", r["win"], f"({r['actions']}, lv={r['levels']})")
    r = run_actv(None, 20000, env=make("TwoLatch"), log=quiet)
    chk("B8 TwoLatch WIN", r["win"], f"({r['actions']})")
    r = run_actv(None, 40000, env=make("AdjPhase"), log=quiet)
    chk("B8 AdjPhase WIN", r["win"], f"({r['actions']})")
    r = run_actv(None, 40000, env=make("PushPhase"), log=quiet)
    chk("B8 PushPhase >=1 level", r["levels"] >= 1,
        f"({r['actions']}, lv={r['levels']})")
    r = run_actv(None, 2000, env=make("NonDet"), log=quiet)
    chk("B8 NonDet diverged", r["diverged"] is not None and
        r["certified_n"] == 0, "")
    r = run_actv(None, 20000, env=make("ResetRestore"), log=quiet)
    chk("B8 G1 WIN + classes", r["win"]
        and r["classes"].get("(5, 4)") == "persistent+reset-restored"
        and r["classes"].get("(1, 4)") == "reversible", f"({r['actions']})")
    la = r["level_actions"]
    chk("B8 G5 reuse", len(la) >= 2 and (la[1] - la[0]) < la[0] / 2,
        f"(l1={la[0] if la else '?'}, l2={la[1]-la[0] if len(la)>1 else '?'})")
    r = run_actv(None, 20000, env=make("PosFlood"), log=quiet)
    dup = r["dup_exp"] / max(1, r["total_exp"])
    chk("B8 G2 WIN + compression + dup<=20%",
        r["win"] and r["abstract_states"] * 10 <= r["raw_states"] and dup <= .2,
        f"({r['actions']}, abs={r['abstract_states']}, raw={r['raw_states']}, "
        f"dup={100*dup:.0f}%)")
    r = run_actv(None, 20000, env=make("ModeGate"), log=quiet)
    chk("B8 G3 WIN <=3000 + composition + seal class",
        r["win"] and r["actions"] <= 3000 and r["max_comp_depth"] >= 2
        and r["classes"].get("(2, 9)") == "persistent+reset-restored",
        f"({r['actions']}, depth={r['max_comp_depth']})")
    r = run_actv(None, 20000, env=make("DecoyPersist"), log=quiet)
    chk("B8 G4 WIN", r["win"], f"({r['actions']})")

    print(f"\nactv gates: {'ALL PASS' if ok else 'FAILURES PRESENT'} "
          f"({time.time() - t0:.0f}s)")
    return ok


def v7_replay():
    import numpy as np
    from arc_intervene.actv import replay_bookkeeping
    calls = json.load(open("results/iv/heldout7_trace.json"))
    grids = np.load("results/iv/heldout7_trace.npz")["grids"]
    r = replay_bookkeeping(calls, grids)
    print(json.dumps({k: v for k, v in r.items() if k != "classes"}, indent=1))
    seal = any("(2, 8), 8, 9" in k and "(1, 1)" in h and ", 2)" in h
               for _v, k, h in r["cand_rows"])
    seal_rank = next((i for i, (_v, k, _h) in enumerate(r["cand_rows"])
                      if "(2, 8), 8, 9" in k), 99)
    gate10 = "(1, 1)" in r["entry_conds"].get("10", "") and \
        ", 2)" in r["entry_conds"].get("10", "")
    ok = seal and seal_rank <= 1 and gate10
    print(f"[{'PASS' if ok else 'FAIL'}] B9: seal candidate with hypo (1,1)=2 "
          f"(found={seal}, rank={seal_rank}); gate-10 cond (1,1)=2 "
          f"(adopted={gate10})")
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
        sys.exit(0 if v7_replay() else 1)
    if a.one:
        from arc_intervene.actv import run_actv
        r = run_actv(None, a.budget, env=make(a.one))
        print(json.dumps({k: v for k, v in r.items()
                          if k not in ("options", "compositions")}, indent=1))
        for o in r["options"][:14]:
            print(" ", o)
        print(" compositions:", r["compositions"][-8:])
        return
    ap.print_help()


if __name__ == "__main__":
    main()
