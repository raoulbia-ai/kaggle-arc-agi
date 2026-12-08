"""Smoke test the K-sample disagreement selector on a fresh game.

Usage: OPERATION_MODE=OFFLINE uv run python scripts/run_selector_test.py [game] [steps] [model] [K]
Logs per-step disagreement scores and the chosen action.
"""

import sys

sys.path.insert(0, "src")

import numpy as np
from arc_agi import Arcade, OperationMode
from arcengine.enums import GameAction
from openai import OpenAI

from arc_action_economy.baseline_agent import ACTION_TO_SEMANTIC, SEMANTIC_TO_ACTION
from arc_action_economy.selector import DisagreementSelector

GAME = sys.argv[1] if len(sys.argv) > 1 else "ls20"
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
MODEL = sys.argv[3] if len(sys.argv) > 3 else "gemma3:12b"
K = int(sys.argv[4]) if len(sys.argv) > 4 else 3

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")
arc = Arcade(operation_mode=OperationMode.OFFLINE)
env = arc.make(GAME)
frame = env.reset()

selector = DisagreementSelector(client, MODEL, k=K)

for step in range(STEPS):
    grid = np.asarray(frame.frame[-1])
    candidates = []
    for a in frame.available_actions:
        ga = a if isinstance(a, GameAction) else GameAction.from_id(int(a))
        if ga == GameAction.RESET:
            continue
        name = ACTION_TO_SEMANTIC[ga]
        if name == "click":
            # sample a few coordinates on non-background cells
            vals, counts = np.unique(grid, return_counts=True)
            bg = vals[counts.argmax()]
            ys, xs = np.nonzero(grid != bg)
            rng = np.random.default_rng(step)
            for i in rng.choice(len(xs), size=min(3, len(xs)), replace=False) if len(xs) else []:
                candidates.append({"name": "click", "x": int(xs[i]), "y": int(ys[i])})
        else:
            candidates.append({"name": name})

    spec, info = selector.select(grid, candidates)
    print(f"step={step} chosen={info['chosen']} seconds={info['seconds']} scores={info['scores']}")

    action = SEMANTIC_TO_ACTION[spec["name"]]
    data = {"x": spec["x"], "y": spec["y"]} if spec["name"] == "click" else None
    frame = env.step(action, data=data)
    if "NOT_FINISHED" not in str(frame.state):
        break

total_s = sum(s["seconds"] for s in selector.stats)
total_calls = sum(s["calls"] for s in selector.stats)
print(f"\n{len(selector.stats)} decisions, {total_calls} LLM calls, {total_s:.0f}s total "
      f"({total_s / max(len(selector.stats), 1):.1f}s per decision)")
