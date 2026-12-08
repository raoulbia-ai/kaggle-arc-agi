"""Packaged-path smoke of the v13 LNX submission (local; LLM via ollama's OpenAI endpoint).

Stages the exact modules the notebook ships, imports ONLY from the stage, drives an
OFFLINE game through the wrapper with the LLM ACTIVE, and asserts >=1 successful consult.
Usage: python scripts/smoke_lnx_submission.py [game] [max_actions]
"""
import importlib
import os
import pathlib
import shutil
import sys
import tempfile
import time
import types

ROOT = pathlib.Path(__file__).resolve().parent.parent

os.environ.setdefault("ARC_LNX_MODE", "llm")
os.environ.setdefault("ARC_LNX5_SEL", "llm")
os.environ.setdefault("ARC_LNX5_CADENCE", "1")
os.environ.setdefault("ARC_LNX_API", "openai")
os.environ.setdefault("ARC_LNX_URL", "http://localhost:11434/v1")
os.environ.setdefault("ARC_LNX_MODEL", "gpt-oss:120b")
os.environ.setdefault("ARC_LNX_MAX", "8")
os.environ["OPERATION_MODE"] = "OFFLINE"

stage = pathlib.Path(tempfile.mkdtemp(prefix="lnx_stage_"))
pkg = stage / "pkg" / "arc_action_economy"
pkg.mkdir(parents=True)
for mod in ("__init__.py", "nav_agent.py", "click_control.py", "program_control.py",
            "goal_agent.py", "lnx_agent.py", "lnx5_agent.py"):
    shutil.copy(ROOT / "src" / "arc_action_economy" / mod, pkg / mod)
(stage / "my_agent_v0.py").write_text((ROOT / "submission" / "my_agent_v0.py").read_text())
(stage / "my_agent.py").write_text((ROOT / "submission" / "my_agent_lnx.py").read_text())

os.environ["ARC_AE_PKG"] = str(stage / "pkg")
sys.path.insert(0, str(stage))

_agents = types.ModuleType("agents")
_am = types.ModuleType("agents.agent")


class Agent:
    def __init__(self, *args, **kwargs):
        self.game_id = kwargs.get("game_id", args[1] if len(args) > 1 else None)


_am.Agent = Agent
_agents.agent = _am
sys.modules["agents"] = _agents
sys.modules["agents.agent"] = _am

my_agent = importlib.import_module("my_agent")
game = sys.argv[1] if len(sys.argv) > 1 else "r11l"
max_actions = int(sys.argv[2]) if len(sys.argv) > 2 else 400

from arc_agi import Arcade, OperationMode   # noqa: E402
from arcengine import GameAction            # noqa: E402

arc = Arcade(operation_mode=OperationMode.OFFLINE)
env = arc.make(game, scorecard_id=arc.open_scorecard(tags=["v13-smoke"]))
ag = my_agent.MyAgent(None, game_id=game)
assert ag.fallback is None, "v0 fallback engaged - package import failed"
fr = env.reset()
frames = [fr]
t0 = time.time()
for i in range(max_actions):
    if "WIN" in str(fr.state):
        break
    act = ag.choose_action(frames, fr)
    fr = env.reset() if act is GameAction.RESET else env.step(act)
    frames.append(fr)
inner = ag.inner
log = getattr(inner, "lnx_log", [])
n_ok = sum(1 for r in log if "error" not in r)
print(f"SMOKE {game}: {i + 1} actions in {time.time() - t0:.0f}s, "
      f"levels={fr.levels_completed}, consults={len(log)} ok={n_ok}")
for r in log[:4]:
    print("  @", r["step"], "->", r.get("directive"),
          "|", str(r.get("interpretation", r.get("error", "")))[:90])
assert n_ok > 0, "NO successful LLM consult"
print("SMOKE PASS (packaged path, ACTIVE LLM via OpenAI API)")
