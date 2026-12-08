"""Hybrid A/B runner (docs/iv/hybrid-prereg.md): CONS vs CONS+gpt-oss.

  python scripts/hybrid_eval.py --arm cons|hybrid --task ChainLevel2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")

OUT = pathlib.Path("results/goal_probe/hybrid")
BUDGETS = {"ChainLevel2": 8000, "DecoyForest": 2000,
           "CondPassage": 400, "RemoteToggle": 400}


def make(task):
    from arc_intervene import actv_mocks as V
    from arc_intervene import cons_mocks as U
    from arc_intervene import hybrid_mocks as H
    return {"CondPassage": V.CondPassage, "RemoteToggle": U.RemoteToggle,
            "ChainLevel2": H.ChainLevel2, "DecoyForest": H.DecoyForest}[task]()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["cons", "hybrid"], required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--budget", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    budget = a.budget or BUDGETS[a.task]
    env = make(a.task)
    from arc_intervene.cons import run_cons, MockIVEnv, Done
    if a.arm == "cons":
        r = run_cons(None, budget, env=env, log=lambda *x: None)
        r["arm"] = "cons"
    else:
        from hybrid_controller import HybridAgent
        e = MockIVEnv(env, budget)
        ag = HybridAgent(e, log=lambda *x: print(*x, flush=True))
        win = False
        try:
            ag.run()
        except Done as d:
            win = str(d) == "WIN"
        r = {"arm": "hybrid", "win": win, "levels": e.levels,
             "actions": e.actions, "steps_seen": ag.steps_seen,
             "resets": ag.resets_n, "judge_calls": ag.calls,
             "ledger": ag.ledger,
             "screened": ag.screened, "conds": {repr(k): repr(v)
                                                for k, v in ag.conds.items()},
             "entry_conds": {repr(v): repr(ag.entry_cond(v))
                             for v in list(ag.entry_obs)
                             if ag.entry_cond(v) is not None},
             "deliberate": {repr(k): v
                            for k, v in ag.deliberate.most_common(10)},
             "accounting_violation": ag.accounting_violation}
    out = OUT / f"{a.arm}_{a.task}.json"
    out.write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps({k: r.get(k) for k in
                      ("arm", "win", "levels", "actions", "judge_calls")},
                     indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
