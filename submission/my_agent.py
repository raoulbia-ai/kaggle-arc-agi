"""arc-action-economy submission agent v6: the explicit GoalAgent + F54/F55 exploration manager.

No model, no GPU, no training, no network: the agent learns each game's objects, controls,
goals and dynamics online from the frames alone (non-oracle, generic vocabulary).  CPU-only;
dependencies are numpy + arcengine (the competition wheel).

The playing stack is the SAME source used by local evaluation (scripts/play_eval.py):
arc_action_economy.goal_agent.GoalAgent, imported from the package dir named by ARC_AE_PKG
(the notebook writes it into /kaggle/working/pkg).  This wrapper only adapts the Kaggle
Agent interface: RESET on NOT_PLAYED/GAME_OVER (locally the harness resets the env), click
data attached via GameAction.set_data, WIN ends the game.

Degrades gracefully: if the package cannot be imported, falls back to the v0 model-free
clicker so a submission always plays; repeated step errors also fall back.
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
    # v6: effectively uncapped (wall-clock bounded, like the v0 scaffold whose MAX_ACTIONS was inf).
    # F53/F54 showed the accidental 1000-action self-cap suppressed v9 vs the uncapped random baseline;
    # nothing in the agent reads this constant, so per-action behaviour is identical at any cap.
    MAX_ACTIONS = 200_000

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.inner = None
        self.fallback = None
        self.errors = 0
        try:
            from arc_action_economy.goal_agent import GoalAgent
            self.inner = GoalAgent(seed=0)
            self.inner.reset(self.game_id)
            print(f"[my_agent] {self.game_id}: GoalAgent v5 (explicit, CPU-only)", flush=True)
        except Exception as e:                                   # noqa: BLE001
            print(f"[my_agent] GoalAgent unavailable ({type(e).__name__}: {e}); v0 fallback", flush=True)
            from my_agent_v0 import MyAgent as V0
            self.fallback = V0(*args, **kwargs)

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        if self.fallback is not None:
            return self.fallback.is_done(frames, latest_frame)
        return latest_frame.state is GameState.WIN

    def choose_action(self, frames: list[FrameData], latest_frame: FrameData) -> GameAction:
        if self.fallback is not None:
            return self.fallback.choose_action(frames, latest_frame)
        if latest_frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            return GameAction.RESET                              # locally the harness resets here too
        if self.inner is None:                                   # degraded: random but always playing
            import random
            avail = list(latest_frame.available_actions) or [GameAction.RESET.value]
            act = GameAction.from_id(random.choice([int(getattr(a, "value", a)) for a in avail]))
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
                print(f"[my_agent] {self.game_id}: too many errors; random fallback", flush=True)
                self.inner = None
            return GameAction.RESET
