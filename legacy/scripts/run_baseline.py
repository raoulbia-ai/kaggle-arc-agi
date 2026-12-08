"""Run the Reki-style baseline on one game, fully offline, via ollama.

Usage: OPERATION_MODE=OFFLINE uv run python scripts/run_baseline.py [game] [max_actions] [model]
"""

import sys

sys.path.insert(0, "src")

from arc_agi import Arcade, OperationMode
from arcengine.enums import GameAction
from openai import OpenAI

from arc_action_economy.ollama_native import OllamaNativeClient

from arc_action_economy.baseline_agent import RekiStyleAgent

GAME = sys.argv[1] if len(sys.argv) > 1 else "ls20"
MAX_ACTIONS = int(sys.argv[2]) if len(sys.argv) > 2 else 60
MODEL = sys.argv[3] if len(sys.argv) > 3 else "gemma4:26b"
MAX_ACTION_TOKENS = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
PROBE = len(sys.argv) > 5 and sys.argv[5] == "probe"

import os as _os
if _os.getenv("TRANSPORT", "native") == "native":
    client = OllamaNativeClient(think=False)
else:
    client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")
arc = Arcade(operation_mode=OperationMode.OFFLINE)

scorecard_id = arc.open_scorecard(tags=["baseline-smoke"])
env = arc.make(GAME, scorecard_id=scorecard_id, save_recording=True)
frame = env.reset()

agent = RekiStyleAgent(
    client, MODEL,
    trace_path="recordings/baseline_trace.jsonl",
    max_action_tokens=MAX_ACTION_TOKENS,
    probe=PROBE,
)
print(f"game={frame.game_id} model={MODEL} max_actions={MAX_ACTIONS}")

for step in range(MAX_ACTIONS):
    action, data = agent.choose(frame)
    frame = env.step(action, data=data)
    state = str(frame.state)
    if step % 10 == 0 or "NOT_FINISHED" not in state:
        print(f"step={step} action={action.name} state={state} "
              f"levels={frame.levels_completed}/{frame.win_levels} budget={agent.budget.as_dict()}")
    if "NOT_FINISHED" not in state:
        if "GAME_OVER" in state:
            frame = env.reset()
            continue
        break

print(f"\nFINAL levels={frame.levels_completed}/{frame.win_levels}")
print(f"budget={agent.budget.as_dict()}")
if PROBE:
    print(f"probe={agent.probe_summary()}")
card = arc.close_scorecard(scorecard_id)
import json as _json
d = _json.loads(str(card)) if not isinstance(card, dict) else card
print(f"score={d.get('score')}")
