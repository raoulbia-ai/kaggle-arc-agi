"""arc-action-economy submission agent v13: LNX5 with an ACTIVE Ec-gated LLM.

The playing stack is the SAME source used by local evaluation
(arc_action_economy.lnx5_agent.LNX5Agent): v11 explore-first phenotype +
certified option layer + F62/F64/F68/F70 execution fixes + level-macro
memory + composite click->interact sweeps.  The Ec-gated LLM selector
(gpt-oss-120b served by a local vLLM OpenAI endpoint, ARC_LNX_API=openai)
is consulted at level-ups / new certifications / deep stalls and its menu
decision executes through the deterministic layer.

LLM failures are non-fatal by design (a failed consult logs and the
deterministic layer continues), but the served model is a live, causally
capable part of the submitted agent.  Degrades to the v0 clicker only if
the package itself cannot be imported.
"""

import os
import sys
from typing import Any

from arcengine import FrameData, GameAction, GameState

from agents.agent import Agent

_PKG = os.getenv("ARC_AE_PKG")
if _PKG and _PKG not in sys.path:
    sys.path.insert(0, _PKG)
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


class MyAgent(Agent):
    MAX_ACTIONS = 200_000

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.inner = None
        self.fallback = None
        self.errors = 0
        try:
            from arc_action_economy.lnx5_agent import LNX5Agent
            self.inner = LNX5Agent(seed=0)
            self.inner.reset(self.game_id)
            print(f"[my_agent] {self.game_id}: LNX5 v13 (Ec-gated LLM selector, "
                  f"api={os.getenv('ARC_LNX_API')})", flush=True)
        except Exception as e:                                   # noqa: BLE001
            print(f"[my_agent] LNX5 unavailable ({type(e).__name__}: {e}); v0 fallback",
                  flush=True)
            from my_agent_v0 import MyAgent as V0
            self.fallback = V0(*args, **kwargs)

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        if self.fallback is not None:
            return self.fallback.is_done(frames, latest_frame)
        return latest_frame.state is GameState.WIN

    def choose_action(self, frames: list[FrameData],
                      latest_frame: FrameData) -> GameAction:
        if self.fallback is not None:
            return self.fallback.choose_action(frames, latest_frame)
        if latest_frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            return GameAction.RESET
        if self.inner is None:                                   # degraded: random but playing
            import random
            avail = list(latest_frame.available_actions) or [GameAction.RESET.value]
            act = GameAction.from_id(random.choice(
                [int(getattr(a, "value", a)) for a in avail]))
            if act is GameAction.ACTION6:
                act.set_data({"x": random.randrange(64), "y": random.randrange(64)})
            return act
        try:
            action, data = self.inner.choose_action(frames, latest_frame)
            self.errors = 0
            if data:
                action.set_data(data)
            return action
        except Exception as e:                                   # noqa: BLE001
            self.errors += 1
            print(f"[my_agent] {self.game_id}: step error {type(e).__name__}: {e} "
                  f"({self.errors})", flush=True)
            if self.errors >= 5:
                print(f"[my_agent] {self.game_id}: too many errors; random fallback",
                      flush=True)
                self.inner = None
            return GameAction.RESET
