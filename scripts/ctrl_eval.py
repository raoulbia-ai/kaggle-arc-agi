"""Phase CTRL gate runner (docs/iv/phase-ctrl-prereg.md).

  --mocks     implementation-correctness gates on the mock suite (must all pass
              before any blind action); efficiency printed as sanity, not gated
  --one NAME  run a single mock with logging (debug)
"""
from __future__ import annotations

import argparse
import sys
import time

sys.path.insert(0, "src")

MOCKS = ["OneWay", "CondToggle", "TwoLatch", "AdjPhase", "PushPhase", "NonDet"]


def make(name):
    from arc_intervene import mocks as M
    return {"OneWay": M.MockOneWayIV, "CondToggle": M.CondToggle,
            "TwoLatch": M.TwoLatch, "AdjPhase": M.AdjPhase,
            "PushPhase": M.PushPhase, "NonDet": M.NonDetMock}[name]()


def gates():
    from arc_intervene.ctrl import run_ctrl
    quiet = lambda *a: None
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}", flush=True)
        ok = ok and cond

    t0 = time.time()
    r = run_ctrl(None, 20000, env=make("OneWay"), log=quiet)
    chk("OneWay WIN", r["win"], f"(actions={r['actions']})")

    r = run_ctrl(None, 20000, env=make("CondToggle"), log=quiet)
    chk("CondToggle WIN (20 levels)", r["win"],
        f"(actions={r['actions']}, levels={r['levels']})")

    r = run_ctrl(None, 20000, env=make("TwoLatch"), log=quiet)
    chk("TwoLatch WIN (2 levels)", r["win"],
        f"(actions={r['actions']}, levels={r['levels']}, "
        f"certified={r['certified_n']})")

    r = run_ctrl(None, 40000, env=make("AdjPhase"), log=quiet)
    chk("AdjPhase WIN (2 levels)", r["win"],
        f"(actions={r['actions']}, levels={r['levels']})")

    r = run_ctrl(None, 40000, env=make("PushPhase"), log=quiet)
    chk("PushPhase >=1 level", r["levels"] >= 1,
        f"(actions={r['actions']}, levels={r['levels']}, win={r['win']})")

    r = run_ctrl(None, 2000, env=make("NonDet"), log=quiet)
    chk("NonDet divergence detected, nothing certified",
        r["diverged"] is not None and r["certified_n"] == 0,
        f"(diverged={r['diverged']!r})")

    print(f"\nctrl gates: {'ALL PASS' if ok else 'FAILURES PRESENT'} "
          f"({time.time() - t0:.0f}s)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mocks", action="store_true")
    ap.add_argument("--one")
    ap.add_argument("--budget", type=int, default=20000)
    a = ap.parse_args()
    if a.mocks:
        sys.exit(0 if gates() else 1)
    if a.one:
        from arc_intervene.ctrl import run_ctrl
        r = run_ctrl(None, a.budget, env=make(a.one))
        import json
        print(json.dumps({k: v for k, v in r.items() if k != "options"}, indent=1))
        for o in r["options"][:20]:
            print(" ", o)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
