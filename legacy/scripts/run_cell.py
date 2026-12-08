"""Run one experiment cell and write its record to results/.

Usage: OPERATION_MODE=OFFLINE uv run python scripts/run_cell.py <game> <policy> [steps] [model] [K] [seed]
"""

import json
import pathlib
import sys

sys.path.insert(0, "src")

from arc_agi import Arcade, OperationMode
from openai import OpenAI

from arc_action_economy.ollama_native import OllamaNativeClient

from arc_action_economy.experiment import run_cell

game = sys.argv[1]
policy = sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
model = sys.argv[4] if len(sys.argv) > 4 else "gemma3:12b"
k = int(sys.argv[5]) if len(sys.argv) > 5 else 3
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0

import os as _os
_t = _os.getenv("TRANSPORT", "native")
if _t == "vllm":
    client = OpenAI(base_url=_os.getenv("VLLM_URL", "http://127.0.0.1:8000/v1"), api_key="none")
elif _t == "native":
    client = OllamaNativeClient(think=False)
else:
    client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")
arc = Arcade(operation_mode=OperationMode.OFFLINE)

record = run_cell(arc, game, policy, model, client, steps=steps, k=k, seed=seed)

out = pathlib.Path("results")
out.mkdir(exist_ok=True)
name = f"{game}_{policy}_{model.replace(':', '-').replace('/', '-')}_k{k}_s{seed}.json"
(out / name).write_text(json.dumps(record, indent=1))

n = len(record["trace"])
scored = [t for t in record["trace"] if t["direction_correct"] is not None]
probe = [t for t in scored if t.get("probe_step")]
acc = sum(t["direction_correct"] for t in scored) / len(scored) if scored else None
probe_acc = sum(t["direction_correct"] for t in probe) / len(probe) if probe else None
print(f"cell {name}: steps={n} levels={record['levels_completed']} "
      f"acc_all={acc if acc is None else round(acc, 3)} "
      f"acc_probe={probe_acc if probe_acc is None else round(probe_acc, 3)} (n={len(probe)}) "
      f"wall={record['wall_seconds']}s")
