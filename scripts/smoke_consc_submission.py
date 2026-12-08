"""Packaged-path smoke of the v12 CONS-C submission.

Simulates the Kaggle rerun locally: the package is STAGED to a temp dir
exactly as the notebook writes it (pkg/arc_intervene/...), imported ONLY
from there via ARC_AE_PKG, the wrapper imported as the framework does
(agents.agent shim), and driven against a real OFFLINE game with the
pull-per-action loop.  Pass: CONS-C path used (no v0 fallback), actions
flow, clicks appear on a click game, no crash.

Usage: python scripts/smoke_consc_submission.py [game] [max_actions]
"""
import importlib
import pathlib
import shutil
import sys
import tempfile
import types

ROOT = pathlib.Path(__file__).resolve().parent.parent

# stage EXACTLY the modules the notebook ships
stage = pathlib.Path(tempfile.mkdtemp(prefix="consc_stage_"))
pkg = stage / "pkg" / "arc_intervene"
pkg.mkdir(parents=True)
for mod in ("__init__.py", "twins.py", "consc.py", "kaggle_adapter.py"):
    shutil.copy(ROOT / "src" / "arc_intervene" / mod, pkg / mod)
(stage / "my_agent_v0.py").write_text(
    (ROOT / "submission" / "my_agent_v0.py").read_text())
(stage / "my_agent.py").write_text(
    (ROOT / "submission" / "my_agent_consc.py").read_text())

import os
os.environ["ARC_AE_PKG"] = str(stage / "pkg")
sys.path.insert(0, str(stage))

# framework shim
_agents = types.ModuleType("agents")
_agent_mod = types.ModuleType("agents.agent")


class Agent:
    def __init__(self, *args, **kwargs):
        self.game_id = kwargs.get("game_id",
                                  args[1] if len(args) > 1 else None)


_agent_mod.Agent = Agent
_agents.agent = _agent_mod
sys.modules["agents"] = _agents
sys.modules["agents.agent"] = _agent_mod

my_agent = importlib.import_module("my_agent")

game = sys.argv[1] if len(sys.argv) > 1 else "r11l"
max_actions = int(sys.argv[2]) if len(sys.argv) > 2 else 600

from arc_agi import Arcade, OperationMode
from arcengine import GameAction, GameState

arc = Arcade(operation_mode=OperationMode.OFFLINE)
card = arc.open_scorecard(tags=["consc-v12-smoke"])
env = arc.make(game, scorecard_id=card)

agent = my_agent.MyAgent(None, game_id=game)
assert agent.fallback is None, "v0 fallback engaged - package import failed"
fr = env.reset()
frames = [fr]
clicks = moves = resets = 0
for i in range(max_actions):
    act = agent.choose_action(frames, fr)
    if act is GameAction.RESET:
        fr = env.reset()
        resets += 1
    else:
        if act is GameAction.ACTION6:
            clicks += 1
        else:
            moves += 1
        fr = env.step(act)
    frames.append(fr)
    if agent.is_done(frames, fr):
        print("WIN")
        break
print(f"smoke {game}: {i+1} framework calls, moves={moves} clicks={clicks} "
      f"resets={resets}, levels={fr.levels_completed}, state={fr.state}, "
      f"driver alive={not agent.driver.worker_dead if agent.driver else False}")
assert agent.driver is not None, "driver degraded to random fallback"
assert moves + clicks > 0, "no real actions executed"
print("SMOKE PASS (packaged import path, pull-per-action loop)")
