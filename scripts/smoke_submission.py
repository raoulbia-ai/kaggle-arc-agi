"""Offline smoke test of the v1 Kaggle submission (endgame plan #4).

Simulates the Kaggle rerun locally: HF fully offline, model + package loaded
ONLY from submission/dataset/ (the staged private dataset), the agent imported
exactly as the framework does (agents.agent.Agent shim), driven on one game.
Pass: the PlayAgent path is used (no v0 fallback), the game runs to the budget,
and a score is produced.

Usage: python scripts/smoke_submission.py [game] [budget_s]
"""
import os
import pathlib
import sys
import time
import types

ROOT = pathlib.Path(__file__).resolve().parent.parent
DS = ROOT / "submission" / "dataset" / "arc-action-economy-assets"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["ARC_AE_PKG"] = str(DS / "pkg")
os.environ["ARC_MODEL_PATH"] = str(DS / "qwen2.5-3b")
os.environ["ARC_BUDGET_S"] = sys.argv[2] if len(sys.argv) > 2 else "150"

import torch
torch.cuda.set_per_process_memory_fraction(0.45)   # never raise: shared with ollama

# the framework shim, exactly as baseline_agent_adapter does it
_agents = types.ModuleType("agents")
_agent_mod = types.ModuleType("agents.agent")


class Agent:
    def __init__(self, *args, **kwargs):
        self.game_id = kwargs.get("game_id", args[1] if len(args) > 1 else None)


_agent_mod.Agent = Agent
_agents.agent = _agent_mod
sys.modules["agents"] = _agents
sys.modules["agents.agent"] = _agent_mod
sys.path.insert(0, str(ROOT / "submission"))        # my_agent + my_agent_v0
# NOTE: deliberately NOT adding src/ -- the package must come from the dataset copy

from my_agent import MyAgent  # noqa: E402
from arc_agi import Arcade, OperationMode  # noqa: E402

game = sys.argv[1] if len(sys.argv) > 1 else "re86"
arc = Arcade(operation_mode=OperationMode.OFFLINE)
card_id = arc.open_scorecard(tags=["smoke-v1"])
env = arc.make(game, scorecard_id=card_id)
frame = env.reset()
frames = [frame]
agent = MyAgent(None, game_id=game)
assert agent.fallback is None, "FAIL: fell back to v0 at init -- PlayAgent did not load"
import arc_action_economy
assert str(DS) in arc_action_economy.__file__, f"FAIL: package from {arc_action_economy.__file__}, not the dataset"
print(f"[smoke] package from dataset OK; model dir {os.environ['ARC_MODEL_PATH']}")
t0 = time.monotonic()
n = 0
budget = float(os.environ["ARC_BUDGET_S"])
while n < 1000 and time.monotonic() - t0 < budget and "WIN" not in str(frame.state):
    action = agent.choose_action(frames, frame)
    ad = getattr(action, "action_data", None)
    data = {"x": int(ad.x), "y": int(ad.y)} if action.is_complex() and ad and getattr(ad, "x", None) is not None else None
    frame = env.step(action, data=data)
    frames.append(frame)
    n += 1
secs = time.monotonic() - t0
card = arc.close_scorecard(card_id)
d = card.model_dump() if hasattr(card, "model_dump") else card
runs = [r for e in d.get("environments", []) if game in str(e.get("id")) for r in e.get("runs", [])]
score = runs[-1].get("score") if runs else None
fb = "v0-FALLBACK" if agent.fallback is not None else "playagent"
print(f"SMOKE {'PASS' if agent.fallback is None and score is not None else 'FAIL'}: "
      f"{game} levels {frame.levels_completed} actions {n} score {score} secs {secs:.0f} path {fb}")
