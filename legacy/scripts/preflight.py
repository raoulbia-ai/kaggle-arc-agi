"""Pre-flight cost calibration — REQUIRED before launching any sweep.

Three misdiagnoses (F5, F6) came from estimating sweep cost with proxy calls
(single frame, short prompt, cold model). This measures the real thing: N
actual decisions from a live episode, with the real prompt, real candidate
set and real K sampling, on a warm model — then projects the sweep.

Usage: OPERATION_MODE=OFFLINE uv run python scripts/preflight.py <model> [game] [decisions] [K]
"""

import sys
import time

sys.path.insert(0, "src")

from arc_agi import Arcade, OperationMode

from arc_action_economy.experiment import run_cell
from arc_action_economy.ollama_native import OllamaNativeClient
from openai import OpenAI

model = sys.argv[1] if len(sys.argv) > 1 else "gemma3:12b"
game = sys.argv[2] if len(sys.argv) > 2 else "ls20"
decisions = int(sys.argv[3]) if len(sys.argv) > 3 else 6
k = int(sys.argv[4]) if len(sys.argv) > 4 else 3

import os as _os
if _os.getenv("TRANSPORT") == "vllm":
    client = OpenAI(base_url=_os.getenv("VLLM_URL", "http://127.0.0.1:8000/v1"), api_key="none")
else:
    client = OllamaNativeClient(think=False)
arc = Arcade(operation_mode=OperationMode.OFFLINE)

# Warm the model first — a cold load is ~60-90 s for a 27B and would be
# charged to the first decision (this is exactly the F5 error).
t_warm = time.monotonic()
client.chat.completions.create(
    model=model, messages=[{"role": "user", "content": "ok"}], max_tokens=4
)
warm_s = time.monotonic() - t_warm

rec = run_cell(arc, game, "infogain", model, client, steps=decisions, k=k, seed=99)
per = [t["seconds"] for t in rec["trace"]]
mean = sum(per) / len(per)

# Parse failures silently deflate measured disagreement — surface them.
fails = sum(t.get("scores") is None for t in rec["trace"])

print(f"\n=== pre-flight: {model} on {game}, K={k} ===")
print(f"warm-up call:        {warm_s:.1f}s (cold-load cost, excluded below)")
print(f"decisions measured:  {len(per)}")
print(f"per-decision:        mean {mean:.1f}s  min {min(per):.1f}  max {max(per):.1f}")
# NOT mean/k: K samples come back from ONE batched request (vLLM n=K), so
# dividing by K invents a per-call number that was never measured and makes
# a batched run look like a serial one. Report the real call count instead.
calls = [t.get("calls") for t in rec["trace"] if t.get("calls")]
if calls:
    print(f"LLM calls/decision:  {sum(calls)/len(calls):.1f} "
          f"({'batched' if sum(calls)/len(calls) < k else 'SERIAL - batching fell back'})")
print(f"decisions w/o scores:{fails}")
print(f"\nprojections at this rate:")
print(f"  32-step cell:      {mean * 32 / 60:.0f} min")
print(f"  6 cells (2 pol x 3 seeds): {mean * 32 * 6 / 3600:.1f} h")
print(f"  full sweep (5 rungs x 2 pol x 5 games x 3 seeds, 32 steps): "
      f"{mean * 32 * 150 / 3600:.0f} h  <- assumes this rate for every rung")
print("\nNOTE: run this with nothing else using the GPU. Concurrent calls to a"
      "\nsecond model force evictions and inflate every number here.")
