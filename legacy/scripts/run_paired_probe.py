"""Run a paired-probe episode: all rungs answer the same questions.

Usage:
  OPERATION_MODE=OFFLINE uv run python scripts/run_paired_probe.py <game> <steps> <K> <seed> <model1,model2,...>
Writes results/paired_<game>_k<K>_s<seed>.json and prints the ladder table.
"""

import json
import pathlib
import sys

sys.path.insert(0, "src")

from arc_agi import Arcade, OperationMode

from arc_action_economy.metrics import direction_metrics
from arc_action_economy.ollama_native import OllamaNativeClient
from arc_action_economy.paired_probe import run_paired_probe
from openai import OpenAI

game = sys.argv[1] if len(sys.argv) > 1 else "ls20"
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 24
k = int(sys.argv[3]) if len(sys.argv) > 3 else 3
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
rungs = (sys.argv[5].split(",") if len(sys.argv) > 5
         else ["r1", "r2", "r3"])

# Each vLLM rung is its own server on its own port, so paired probes need a
# client per rung rather than one shared client (PRD 5.1d).
import os as _os
LADDER_PORTS = {"r1": 8001, "r2": 8002, "r3": 8003, "r4": 8004, "r5": 8005}


class _MultiRungClient:
    """Routes each request to the server that hosts that rung."""

    def __init__(self, ports):
        self._clients = {
            name: OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="none")
            for name, port in ports.items()
        }
        self.chat = self

    @property
    def completions(self):
        return self

    def create(self, model, **kw):
        return self._clients[model].chat.completions.create(model=model, **kw)


if _os.getenv("TRANSPORT", "vllm") == "vllm":
    client = _MultiRungClient({r: LADDER_PORTS[r] for r in rungs if r in LADDER_PORTS})
else:
    client = OllamaNativeClient(think=False)
arc = Arcade(operation_mode=OperationMode.OFFLINE)

record = run_paired_probe(arc, game, client, rungs, steps=steps, k=k, seed=seed)

out = pathlib.Path("results")
out.mkdir(exist_ok=True)
(out / f"paired_{game}_k{k}_s{seed}.json").write_text(json.dumps(record, indent=1))

print(f"\n=== paired probe: {game} seed={seed} K={k} steps={record['steps']} "
      f"wall={record['wall_seconds']}s ===")
print("(identical trajectory and identical questions for every rung)\n")
for model in rungs:
    pairs = [
        (t["rungs"][model]["predicted_changed"], t["actual_changed"])
        for t in record["trace"]
        if t["rungs"][model]["predicted_changed"] is not None
    ]
    m = direction_metrics(pairs)
    disp = [t["rungs"][model]["mean_disagreement"] for t in record["trace"]
            if t["rungs"][model]["mean_disagreement"] is not None]
    secs = [t["rungs"][model]["seconds"] for t in record["trace"]]
    if not m.get("n"):
        print(f"  {model:16s} no parseable predictions")
        continue
    print(f"  {model:16s} n={m['n']:3d} acc={m['accuracy']:.3f} "
          f"trivial={m['trivial_baseline']:.3f} lift={m['lift']:+.3f} "
          f"bal_acc={m['balanced_accuracy']} mcc={m['mcc']:+.3f} | "
          f"mean_dispersion={sum(disp)/len(disp):.3f} | {sum(secs)/len(secs):.1f}s/step")
