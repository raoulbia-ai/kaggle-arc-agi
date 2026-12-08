"""PRD v3 gate G1: perception and rendering are exactly invertible, and so are
transactions, on EVERY recorded frame -- ARC games and toy games alike.

    render(perceive(b)) == b                      R1.1
    apply(transactions(a, b'), a) renders to b    R1.1 (the model's output path)
    tracked ids survive pure moves               R1.2 (measured, not assumed)

Also reports what the model will actually see: objects per frame, prompt length
in tokens, and how often a transition is a pure move vs a shape change -- since
"everything is a shape change" would mean the transaction format buys nothing.

Usage: python scripts/verify_objects.py [glob]
"""

import glob
import json
import sys

import numpy as np

sys.path.insert(0, "src")

from arc_action_economy.encoding import BORDER, crop
from arc_action_economy.objects import (
    OBJFMT_VERSION, apply, background, describe, perceive, render, track, transactions,
)

pattern = sys.argv[1] if len(sys.argv) > 1 else "results/screen/probes_*_s[123]_n400.json"
CONN8 = "--conn8" in sys.argv
files = sorted(glob.glob(pattern))
print(f"{'objfmt2 (8-conn)' if CONN8 else OBJFMT_VERSION}: checking {len(files)} recordings\n")
print(f"{'recording':34} {'frames':>6} {'rt':>4} {'tx':>4} {'ids':>5} {'objs':>6} {'moves':>6} {'shape':>6} {'none':>5}  verdict")

bad_total, stats = 0, {}
for f in files:
    pts = json.loads(open(f).read())["points"]
    grids = [crop(np.asarray(p["grid"]), BORDER) for p in pts]
    rt_fail = tx_fail = id_fail = 0
    kinds = {"move": 0, "shape": 0, "none": 0}
    n_obj, n_tok_est = [], []
    prev = None
    for i, g in enumerate(grids):
        bg = background(g)
        objs = perceive(g, bg, CONN8)
        if not np.array_equal(render(objs, g.shape, bg), g):
            rt_fail += 1
        if prev is not None and prev[1].shape == g.shape:
            pobjs, pg = prev[0], prev[1]
            cur = track(pobjs, objs)
            tx = transactions(pobjs, cur)
            try:
                back = render(apply(tx, pobjs), g.shape, bg)
                if not np.array_equal(back, g):
                    tx_fail += 1
            except Exception:                                   # noqa: BLE001
                tx_fail += 1
            if tx == "none":
                kinds["none"] += 1
            elif "=" in tx or "gone" in tx:
                kinds["shape"] += 1
            else:
                kinds["move"] += 1
            # R1.2: a pure move must keep its id -- count objects whose cells
            # shifted by one vector but whose id changed
            for o in cur:
                same = [p for p in pobjs if p.oid == o.oid]
                if same and same[0].shape == o.shape and same[0].colour == o.colour:
                    continue
                if any(p.shape == o.shape and p.colour == o.colour and p.oid != o.oid
                       and p.oid not in {c.oid for c in cur} for p in pobjs):
                    id_fail += 1
            objs = cur
        prev = (objs, g)
        n_obj.append(len(objs))
        n_tok_est.append(len(describe(objs)) / 3.5)            # rough, measured later with a tokenizer
    name = f.split("/")[-1].replace("probes_", "").replace(".json", "")
    ok = rt_fail == 0 and tx_fail == 0
    bad_total += (not ok)
    n = len(grids)
    print(f"{name:34} {n:6d} {rt_fail:4d} {tx_fail:4d} {id_fail:5d} {np.mean(n_obj):6.1f} "
          f"{kinds['move']:6d} {kinds['shape']:6d} {kinds['none']:5d}  {'OK' if ok else 'FAIL'}")
    stats[name] = {"frames": n, "roundtrip_fail": rt_fail, "tx_fail": tx_fail, "id_drift": id_fail,
                   "mean_objects": float(np.mean(n_obj)), **kinds,
                   "est_prompt_tokens": float(np.mean(n_tok_est))}

json.dump(stats, open("results/screen/verify_objects.json", "w"), indent=1)
print(f"\n{'OK - G1 (object level): exact on every frame' if not bad_total else f'FAIL on {bad_total} recordings'}")
print("columns: rt = render(perceive) mismatches, tx = transaction round-trip mismatches, ids = id drift on pure moves")
sys.exit(1 if bad_total else 0)
