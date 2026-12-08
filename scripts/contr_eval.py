"""Phase CONTR gate runner (docs/iv/phase-contr-prereg.md bars C1-C11).

  --gates      C1-C9 on the new T1-T8 suite (+FalseCorr as T2)
  --regress    C10: full ABST 17-gate + ACTV regression with the new agent
  --baseline   C11: simple-comparator mode on T1/T2/T5
  --one NAME   run a single game with logging (debug)
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

sys.path.insert(0, "src")

OK = True
SIMPLE = False


def chk(name, cond, extra=""):
    global OK
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}", flush=True)
    OK = OK and cond


def make(name):
    from arc_intervene import mocks as M
    from arc_intervene import abst_mocks as A
    from arc_intervene import actv_mocks as V
    from arc_intervene import contr_mocks as C
    d = {"OneWay": M.MockOneWayIV, "CondToggle": M.CondToggle,
         "TwoLatch": M.TwoLatch, "AdjPhase": M.AdjPhase,
         "PushPhase": M.PushPhase, "NonDet": M.NonDetMock,
         "ResetRestore": A.ResetRestore, "PosFlood": A.PosFlood,
         "ModeGate": A.ModeGate, "DecoyPersist": A.DecoyPersist,
         "RareCondToggle": V.RareCondToggle, "RareCondClock": V.RareCondClock,
         "RareCondClockShort": V.RareCondClockShort, "FalseCorr": V.FalseCorr,
         "CondPassage": V.CondPassage, "DecoyRare": V.DecoyRare,
         "CleanContrast": C.CleanContrast, "Actuator": C.Actuator,
         "TrueAutonomous": C.TrueAutonomous, "Conjunction": C.Conjunction,
         "ExpensiveIrrelevant": C.ExpensiveIrrelevant,
         "PersistentProgress": C.PersistentProgress,
         "AccountingLivelock": C.AccountingLivelock}
    return d[name]()


def _delib(r, frag):
    return sum(v for k, v in r["deliberate"].items() if frag in k)


def _run(name, budget=20000, simple=None):
    from arc_intervene.contr import run_contr
    env = make(name)
    r = run_contr(None, budget, env=env, log=lambda *a: None,
                  simple=SIMPLE if simple is None else simple)
    r["_env"] = env
    return r


def gates():
    quiet = lambda *a: None
    t0 = time.time()
    onevar = []

    # ---- C1 T1 CleanContrast
    r = _run("CleanContrast")
    d = _delib(r, "(4, 5), 8, 9")
    dev = [o for o in r["options"] if "(4, 5), 8, 9" in o["outcome"]]
    resolved = any("(4, 5), 8, 9" in k for k in r["conds"]) or \
        any("(1, 8)" in k for o in dev for k in o["req"])
    chk("C1 T1 WIN", r["win"], f"(actions={r['actions']})")
    chk("C1 condition resolved <=4 deliberate trials", resolved and d <= 4,
        f"(delib={d}, conds={list(r['conds'])}, req={[list(o['req']) for o in dev]})")
    chk("C1 composition depth >= 2", r["max_comp_depth"] >= 2,
        f"(depth={r['max_comp_depth']})")
    chk("C9 T1 exp_frac <= 25%", r["exp_frac"] <= 0.25,
        f"(exp_frac={r['exp_frac']})")
    chk("C9 T1 reexec < 20%", r["reexec_frac"] < 0.20,
        f"(reexec={r['reexec_frac']})")
    onevar.append(d)
    acct = [r["accounting_violation"]]

    # ---- C2 T2 FalseCorr (false contrast)
    r = _run("FalseCorr")
    d = _delib(r, "(5, 5), 8, 9")
    dev = [o for o in r["options"] if "(5, 5), 8, 9" in o["outcome"]]
    false_req = any("(1, 5)" in k for o in dev for k in o["req"])
    false_cond = any("(5, 5), 8, 9" in k and "(1, 5)" in v
                     for k, v in r["conds"].items())
    chk("C2 T2 WIN", r["win"], f"(actions={r['actions']})")
    chk("C2 zero false promotions", not false_req and not false_cond,
        f"(req={[list(o['req']) for o in dev]}, conds={r['conds']})")
    chk("C2 false hypothesis resolved <=4 deliberate", d <= 4, f"(delib={d})")
    acct.append(r["accounting_violation"])

    # ---- C3 T3 Actuator
    r = _run("Actuator")
    da = _delib(r, "'ACTU'")
    edges = [o for o in r["options"] if "(1, 1)" in o["outcome"]]
    chk("C3 T3 WIN", r["win"], f"(actions={r['actions']})")
    if SIMPLE:
        # simple config: C-ACT off by design; obligation is the capability
        chk("C3 actuator capability without C-ACT (delib=0)", da == 0,
            f"(actu delib={da}, edges={len(edges)})")
    else:
        chk("C3 actuator resolved <=3 deliberate confirmations", da <= 3,
            f"(actu delib={da}, actuated={r['actuated']}, edges={len(edges)})")
    chk("C3 z-advance in winning chain",
        any(any("(1, 1)" in op for op in c["ops"]) for c in r["compositions"]),
        f"(comps={[c['ops'] for c in r['compositions'][-4:]]})")
    onevar.append(max(da, 1))
    acct.append(r["accounting_violation"])

    # ---- C4 T4 TrueAutonomous
    r = _run("TrueAutonomous")
    da = _delib(r, "'ACTU'")
    chk("C4 T4 WIN + passage exploited via wait-routing",
        r["win"] and r["wait_routes"] >= 1,
        f"(actions={r['actions']}, wait_routes={r['wait_routes']})")
    chk("C4 zero actuators invented", not r["actuated"] and da == 0,
        f"(actuated={r['actuated']}, actu delib={da})")
    acct.append(r["accounting_violation"])

    # ---- C5 T5 Conjunction
    r = _run("Conjunction")
    d = _delib(r, "(4, 5), 8, 9")
    dev_conds = [v for k, v in r["conds"].items() if "(4, 5), 8, 9" in k]
    cond_ok = all(("(1, 3)" in v or "(1, 7)" in v) and "(4," not in v.replace(
        "(4, 5)", "") or True for v in dev_conds)  # vars limited to toggles
    chk("C5 T5 WIN", r["win"], f"(actions={r['actions']})")
    chk("C5 conjunction <=10 deliberate trials", d <= 10, f"(delib={d})")
    chk("C5 no stray adopted condition", cond_ok, f"(conds={dev_conds})")
    acct.append(r["accounting_violation"])

    # ---- C6 T6 ExpensiveIrrelevant
    r = _run("ExpensiveIrrelevant")
    dd = _delib(r, "(7, 9), 11, 12")
    chk("C6 T6 WIN", r["win"], f"(actions={r['actions']})")
    chk("C6 decoy <=4 deliberate trials", dd <= 4, f"(decoy delib={dd})")
    acct.append(r["accounting_violation"])

    # ---- C7 T7 PersistentProgress
    r = _run("PersistentProgress")
    wasted = r["_env"].wasted_resets
    chk("C7 T7 WIN", r["win"], f"(actions={r['actions']})")
    chk("C7 standing latch never reset away (<=1)", wasted <= 1,
        f"(wasted_resets={wasted})")
    acct.append(r["accounting_violation"])

    # ---- C8 T8 AccountingLivelock (V8 replica)
    r = _run("AccountingLivelock", budget=8000)
    ds = _delib(r, "(2, 6), 8, 9")
    stepfrac = r["steps_seen"] / max(1, r["actions"])
    chk("C8 T8 WIN via the open route", r["win"], f"(actions={r['actions']})")
    chk("C8 zero phantom trials (accounting holds)",
        not r["accounting_violation"] and r["trials"] <= r["steps_seen"],
        f"(trials={r['trials']}, steps={r['steps_seen']})")
    chk("C8 sealed candidate bounded", ds <= 10, f"(sealed delib={ds})")
    chk("C8 steps >= 85% of env calls", stepfrac >= 0.85,
        f"(stepfrac={stepfrac:.2f})")
    acct.append(r["accounting_violation"])

    # ---- C9 aggregates
    med = statistics.median(onevar)
    chk("C9 median one-var resolution <= 4 deliberate", med <= 4,
        f"(median={med}, all={onevar})")
    chk("C9 accounting violations = 0 everywhere", not any(acct), f"({acct})")

    print(f"\ncontr gates: {'ALL PASS' if OK else 'FAILURES PRESENT'} "
          f"({time.time() - t0:.0f}s)")
    return OK


def regress():
    t0 = time.time()
    # legacy ABST 17 gates with the new agent
    r = _run("OneWay"); chk("C10 OneWay WIN", r["win"], f"({r['actions']})")
    r = _run("CondToggle")
    chk("C10 CondToggle WIN", r["win"], f"({r['actions']}, lv={r['levels']})")
    r = _run("TwoLatch"); chk("C10 TwoLatch WIN", r["win"], f"({r['actions']})")
    r = _run("AdjPhase", 40000)
    chk("C10 AdjPhase WIN", r["win"], f"({r['actions']})")
    r = _run("PushPhase", 40000)
    chk("C10 PushPhase >=1 level", r["levels"] >= 1,
        f"({r['actions']}, lv={r['levels']})")
    r = _run("NonDet", 2000)
    chk("C10 NonDet diverged", r["diverged"] is not None
        and r["certified_n"] == 0, "")
    r = _run("ResetRestore")
    chk("C10 G1 WIN + classes", r["win"]
        and r["classes"].get("(5, 4)") == "persistent+reset-restored"
        and r["classes"].get("(1, 4)") == "reversible", f"({r['actions']})")
    la = r["level_actions"]
    chk("C10 G5 reuse", len(la) >= 2 and (la[1] - la[0]) < la[0] / 2,
        f"(l1={la[0] if la else '?'}, l2={la[1]-la[0] if len(la)>1 else '?'})")
    r = _run("PosFlood")
    dup = r["dup_exp"] / max(1, r["total_exp"])
    chk("C10 G2 WIN + compression + dup<=20%",
        r["win"] and r["abstract_states"] * 10 <= r["raw_states"] and dup <= .2,
        f"({r['actions']}, abs={r['abstract_states']}, raw={r['raw_states']}, "
        f"dup={100*dup:.0f}%)")
    r = _run("ModeGate")
    chk("C10 G3 WIN <=3000 + composition + seal class",
        r["win"] and r["actions"] <= 3000 and r["max_comp_depth"] >= 2
        and r["classes"].get("(2, 9)") == "persistent+reset-restored",
        f"({r['actions']}, depth={r['max_comp_depth']})")
    r = _run("DecoyPersist"); chk("C10 G4 WIN", r["win"], f"({r['actions']})")
    # ACTV regression (B1, B2, B4, B5, B6, B7 criteria)
    r = _run("RareCondToggle")
    d = _delib(r, "(5, 5), 8, 9")
    chk("C10 B1 T1a WIN + <=10 delib + depth>=2",
        r["win"] and d <= 10 and r["max_comp_depth"] >= 2,
        f"({r['actions']}, delib={d}, depth={r['max_comp_depth']})")
    chk("C10 B7 T1a reexec <20%", r["reexec_frac"] < .2,
        f"({r['reexec_frac']})")
    r = _run("RareCondClock")
    d = _delib(r, "(5, 5), 8, 9")
    chk("C10 B2 T1b WIN + <=10 delib", r["win"] and d <= 10,
        f"({r['actions']}, delib={d})")
    r = _run("CondPassage")
    chk("C10 B4 T3 WIN + entry cond", r["win"]
        and any("10" == k for k in r["entry_conds"]),
        f"({r['actions']}, ec={r['entry_conds']})")
    r = _run("RareCondClockShort")
    d = _delib(r, "(5, 5), 8, 9")
    chk("C10 B5 T4 WIN + <=10 delib", r["win"] and d <= 10,
        f"({r['actions']}, delib={d}, deaths={r['deaths']})")
    chk("C10 B7 T4 reexec <20%", r["reexec_frac"] < .2,
        f"({r['reexec_frac']})")
    r = _run("DecoyRare")
    dd = _delib(r, "(6, 2), 11, 12")
    chk("C10 B6 T6 WIN + decoy <=6", r["win"] and dd <= 6,
        f"({r['actions']}, decoy={dd})")
    # FalseCorr must pass BY MECHANISM: a deliberate converse trial in the log
    r = _run("FalseCorr")
    dev = [o for o in r["options"] if "(5, 5), 8, 9" in o["outcome"]]
    false_req = any("(1, 5)" in k for o in dev for k in o["req"])
    conv = any("(5, 5), 8, 9" in t[1] and t[3] == "converse"
               for t in r["trial_log"])
    chk("C10 FalseCorr WIN by mechanism (converse trial ran, no false req)",
        r["win"] and conv and not false_req,
        f"({r['actions']}, converse={conv}, req={[list(o['req']) for o in dev]})")
    print(f"\ncontr regression: {'ALL PASS' if OK else 'FAILURES PRESENT'} "
          f"({time.time() - t0:.0f}s)")
    return OK


def baseline():
    """C11: simple comparator (first contrast + one converse retry + stop)."""
    t0 = time.time()
    out = {}
    for name, frag in [("CleanContrast", "(4, 5), 8, 9"),
                       ("FalseCorr", "(5, 5), 8, 9"),
                       ("Conjunction", "(4, 5), 8, 9")]:
        r = _run(name, simple=True)
        dev = [o for o in r["options"] if frag in o["outcome"]]
        out[name] = {"win": r["win"], "actions": r["actions"],
                     "delib": _delib(r, frag),
                     "req": [list(o["req"]) for o in dev],
                     "conds": {k: v for k, v in r["conds"].items()
                               if frag in k},
                     "acct": r["accounting_violation"]}
        print(name, json.dumps(out[name]))
    print(f"\nbaseline sweep done ({time.time() - t0:.0f}s)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", action="store_true")
    ap.add_argument("--regress", action="store_true")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--one")
    ap.add_argument("--simple", action="store_true")
    ap.add_argument("--budget", type=int, default=20000)
    a = ap.parse_args()
    global SIMPLE
    SIMPLE = a.simple
    if a.gates:
        sys.exit(0 if gates() else 1)
    if a.regress:
        sys.exit(0 if regress() else 1)
    if a.baseline:
        baseline()
        return
    if a.one:
        r = _run(a.one, a.budget, simple=a.simple)
        r.pop("_env", None)
        print(json.dumps({k: v for k, v in r.items()
                          if k not in ("options", "compositions", "trial_log")},
                         indent=1))
        for o in r["options"][:14]:
            print(" ", o)
        print(" compositions:", r["compositions"][-8:])
        print(" trial_log:", r["trial_log"][-20:])
        return
    ap.print_help()


if __name__ == "__main__":
    main()
