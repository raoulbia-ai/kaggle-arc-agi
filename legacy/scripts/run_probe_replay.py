"""Paired probes by record-then-replay.

Phase A records a seeded episode (no model). Phase B replays it against each
rung in turn — identical frames, identical questions, identical outcomes to
score against, one model resident at a time.

Usage: OPERATION_MODE=OFFLINE uv run python scripts/run_probe_replay.py <game> <steps> <K> <seed> <rung[,rung...]>
"""
import json, os, pathlib, sys
sys.path.insert(0, "src")

from arc_agi import Arcade, OperationMode
from openai import OpenAI

from arc_action_economy.metrics import direction_metrics
from arc_action_economy.probe_record import record_episode, replay_rung

game  = sys.argv[1] if len(sys.argv) > 1 else "ls20"
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 24
k     = int(sys.argv[3]) if len(sys.argv) > 3 else 3
seed  = int(sys.argv[4]) if len(sys.argv) > 4 else 0
rungs = (sys.argv[5].split(",") if len(sys.argv) > 5 else ["r1", "r3"])

PORTS = {"r1": 8001, "r2": 8002, "r3": 8003, "r4": 8004, "r5": 8005}
out = pathlib.Path("results"); out.mkdir(exist_ok=True)

# Phase A — record once, reuse for every rung (and cache it on disk).
rec_path = out / f"probes_{game}_s{seed}_n{steps}.json"
if rec_path.exists():
    record = json.loads(rec_path.read_text()); print(f"reusing recording {rec_path.name}")
else:
    arc = Arcade(operation_mode=OperationMode.OFFLINE)
    record = record_episode(arc, game, steps=steps, seed=seed)
    rec_path.write_text(json.dumps(record))
    print(f"recorded {len(record['points'])} probe points (no model used)")

base = sum(p["actual_changed"] for p in record["points"]) / len(record["points"])
print(f"base rate (board actually changed): {base:.3f}\n")

print(f"{'rung':6} {'n':>4} {'acc':>6} {'trivial':>8} {'lift':>7} {'bal':>6} {'mcc':>7} {'disp':>6} {'s/pt':>6}")
for rung in rungs:
    if not PORTS.get(rung):
        print(f"{rung}: unknown"); continue
    client = OpenAI(base_url=f"http://127.0.0.1:{PORTS[rung]}/v1", api_key="none")
    try:
        client.models.list()
    except Exception:
        print(f"{rung:6} server not up on :{PORTS[rung]} — skipped"); continue
    res = replay_rung(record, client, rung, k=k)
    (out / f"replay_{game}_{rung}_k{k}_s{seed}.json").write_text(json.dumps(res, indent=1))
    pairs = [(r["predicted_changed"], r["actual_changed"]) for r in res["rows"]
             if r["direction_correct"] is not None]
    m = direction_metrics(pairs)
    disp = [r["mean_disagreement"] for r in res["rows"] if r["mean_disagreement"] is not None]
    if not m.get("n"):
        print(f"{rung:6} no parseable predictions"); continue
    print(f"{rung:6} {m['n']:>4} {m['accuracy']:>6.3f} {m['trivial_baseline']:>8.3f} "
          f"{m['lift']:>+7.3f} {str(m['balanced_accuracy']):>6} {m['mcc']:>+7.3f} "
          f"{sum(disp)/len(disp):>6.3f} {res['wall_seconds']/max(res['n_points'],1):>6.1f}")
