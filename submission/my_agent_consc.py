"""arc-action-economy submission agent v12: CONS-C (deterministic scientist).

First external measurement of the IV/CONS line.  No model, no GPU, no
network: occupancy-masked control variables, retained null evidence,
consistency-screened contrast hypotheses, converse-first trials, remote
actuator attribution, conditional (incl. set-valued) reachability with
wait-routing, standing-progress frontier crossing, and the CLICK channel as
parameterised interactions - all generic, learned online per game.

The playing stack is the SAME source as local evaluation
(arc_intervene.consc.ConsCAgent), driven through a queue-based inversion
adapter (arc_intervene.kaggle_adapter) because the framework pulls one
action per call.  Degrades to the v0 clicker if the package import fails;
repeated adapter timeouts degrade to random-but-playing.
"""

import os
import random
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
        self.driver = None
        self.fallback = None
        self.errors = 0
        try:
            from arc_intervene.kaggle_adapter import ConsCKaggle
            self.driver = ConsCKaggle(self.game_id, log=lambda *a: None)
            print(f"[my_agent] {self.game_id}: CONS-C v12 (deterministic "
                  f"scientist, CPU-only)", flush=True)
        except Exception as e:                                   # noqa: BLE001
            print(f"[my_agent] CONS-C unavailable ({type(e).__name__}: {e}); "
                  f"v0 fallback", flush=True)
            from my_agent_v0 import MyAgent as V0
            self.fallback = V0(*args, **kwargs)

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        if self.fallback is not None:
            return self.fallback.is_done(frames, latest_frame)
        return latest_frame.state is GameState.WIN

    def _random_action(self, latest_frame: FrameData) -> GameAction:
        avail = list(latest_frame.available_actions) or [GameAction.RESET.value]
        act = GameAction.from_id(
            random.choice([int(getattr(a, "value", a)) for a in avail]))
        if act is GameAction.ACTION6:
            act.set_data({"x": random.randrange(64), "y": random.randrange(64)})
        return act

    def choose_action(self, frames: list[FrameData],
                      latest_frame: FrameData) -> GameAction:
        if self.fallback is not None:
            return self.fallback.choose_action(frames, latest_frame)
        if self.driver is None:
            return self._random_action(latest_frame)
        try:
            req = self.driver.next_request(latest_frame)
        except Exception as e:                                   # noqa: BLE001
            print(f"[my_agent] {self.game_id}: adapter error "
                  f"{type(e).__name__}: {e}", flush=True)
            req = None
        if req is None:
            self.errors += 1
            if self.errors >= 3:
                print(f"[my_agent] {self.game_id}: worker unresponsive; "
                      f"random fallback", flush=True)
                self.driver = None
            return GameAction.RESET
        self.errors = 0
        kind, payload = req
        if kind == "reset":
            return GameAction.RESET
        if kind == "click":
            y, x = payload
            act = GameAction.ACTION6
            act.set_data({"x": int(x), "y": int(y)})
            return act
        return GameAction.from_id(int(payload))
