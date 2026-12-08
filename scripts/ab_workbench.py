"""A/B runner (docs/iv/ab-workbench-prereg.md): frozen F60 scientist baseline
(arm A) vs executable-evidence workbench (arm B) on the frozen task set.

  python scripts/ab_workbench.py --arm A --task RemoteToggle [--calls 30]
  python scripts/ab_workbench.py --arm B --task dc22
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")

OUT = pathlib.Path("results/goal_probe/ab_workbench")
BUDGETS = {"CondPassage": 400, "RemoteToggle": 400, "ChainLevel": 400,
           "dc22": 700}


class MockForExecutor:
    """MF-mock -> scientist_harness Executor interface (GameAction steps)."""

    def __init__(self, game):
        self.g = game

    def reset(self):
        return self.g.reset()

    def step(self, act, data=None):
        aid = int(getattr(act, "value", act))
        return self.g.step(aid)


def make_mock(task):
    from arc_intervene import actv_mocks as V
    from arc_intervene import cons_mocks as U
    return {"CondPassage": V.CondPassage, "RemoteToggle": U.RemoteToggle,
            "ChainLevel": U.ChainLevel}[task]()


def run_A(task, calls, budget):
    from scientist_harness import Executor, run_llm_arm
    out = OUT / f"A_{task}.json"
    if task == "dc22":
        ex = Executor("dc22", budget, print)
    else:
        ex = Executor(task, budget, print, env=MockForExecutor(make_mock(task)))
    run_llm_arm(ex, calls, out)
    return out


def run_B(task, calls, budget):
    import workbench_agent as W
    out = OUT / f"B_{task}.json"
    W.run(task, calls, budget, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "B"], required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--calls", type=int, default=30)
    ap.add_argument("--budget", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    budget = a.budget or BUDGETS[a.task]
    out = (run_A if a.arm == "A" else run_B)(a.task, a.calls, budget)
    print("done:", out)
    try:
        d = json.loads(pathlib.Path(out).read_text())
        print(json.dumps({k: d.get(k) for k in
                          ("win", "levels", "actions", "calls", "wall_s")},
                         indent=1))
    except Exception:
        pass


if __name__ == "__main__":
    main()
