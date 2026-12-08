"""Adapter: run the existing submission MyAgent v0 (the 0.09 hash-seeded clicker)
under play_eval's minimal protocol, without the starter kit's `agents` package."""
import sys
import types

# the submission imports `from agents.agent import Agent`; provide a stand-in
_agents = types.ModuleType("agents")
_agent_mod = types.ModuleType("agents.agent")


class Agent:  # minimal base matching the starter kit's constructor signature
    def __init__(self, *args, **kwargs):
        self.game_id = kwargs.get("game_id", args[1] if len(args) > 1 else None)


_agent_mod.Agent = Agent
_agents.agent = _agent_mod
sys.modules.setdefault("agents", _agents)
sys.modules.setdefault("agents.agent", _agent_mod)

from my_agent_v0 import MyAgent  # noqa: E402
from arcengine import GameAction  # noqa: E402


class BaselineAgent:
    def reset(self, game_id):
        self.inner = MyAgent(None, game_id=game_id)

    def is_done(self, frames, latest):
        return bool(self.inner.is_done(frames, latest))

    def choose_action(self, frames, latest):
        act = self.inner.choose_action(frames, latest)
        ad = getattr(act, "action_data", None)
        if act.is_complex() and ad is not None and getattr(ad, "x", None) is not None:
            return act, {"x": int(ad.x), "y": int(ad.y)}
        return act, None
