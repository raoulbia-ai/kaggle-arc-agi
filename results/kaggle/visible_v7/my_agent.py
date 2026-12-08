"""arc-action-economy submission agent v2 (endgame plan #4).

v2 root-cause fix: the competition Swarm runs ALL games as concurrent threads
in one process (agents/swarm.py). v1 let every thread load and train a 3B
model on one GPU at once -- the likely cause of the 0.00 rerun. Now a
process-wide semaphore grants ARC_MODEL_SLOTS (default 1) model slots; agents
that do not get a slot play heuristic-only (locally: mean 0.235, 5 levels --
the same as v1 WITH the model, so this costs nothing today).

Wraps the playing agent from the local experiments (explore -> fit heuristic ->
LoRA-train the residual model into the weights -> one-step lookahead) as a
starter-kit Agent. All heavy assets come from an attached private dataset:

  ARC_AE_PKG        dir that CONTAINS the arc_action_economy package
  ARC_MODEL_PATH    local dir with the Qwen2.5-3B snapshot
  ARC_BUDGET_S      per-game wall-clock budget (default 295)

Degrades gracefully (R6.3): if the package or model cannot be loaded, falls
back to the v0 model-free clicker so a submission always plays.
"""

import os
import sys
import threading
from typing import Any

from arcengine import FrameData, GameAction, GameState

from agents.agent import Agent

_PKG = os.getenv("ARC_AE_PKG")
if _PKG and _PKG not in sys.path:
    sys.path.insert(0, _PKG)
# the fallback module sits next to this file (agents/templates/ on Kaggle), which is
# not on sys.path; v1's fallback import failed for exactly this reason
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# one model slot per process: the Swarm runs every game as a thread in THIS process
_MODEL_SLOTS = threading.Semaphore(int(os.getenv("ARC_MODEL_SLOTS", "1")))

# v3: load the base model ONCE, at import, before any game thread exists. In the T4
# visible rerun the slot holder only reached training at t=1385 s: 24 heuristic
# threads plus a slow load from /kaggle/input starved it past its own 295 s budget.
# v4: start barrier. In the T4 visible rerun the slot holder reached training at t=348 s
# (budget 295) because 24 heuristic threads starved it of the GIL. Heuristic games now wait
# until the slot game has trained (or BARRIER_S elapse); actions, not seconds, are scored.
_MODEL_READY = threading.Event()
_BARRIER_S = float(os.getenv("ARC_BARRIER_S", "240"))
_IMPORT_T0 = __import__("time").monotonic()
_PRELOADED = None
try:
    from arc_action_economy.agent_play import PlayAgent as _PA
    _PRELOADED = _PA.load_base(os.getenv("ARC_MODEL_PATH", "Qwen/Qwen2.5-3B"))
except Exception as _e:                                          # noqa: BLE001
    print(f"[my_agent] base model preload failed ({type(_e).__name__}: {_e}); games play heuristic-only")
    _MODEL_READY.set()                                           # nothing to wait for


class MyAgent(Agent):
    MAX_ACTIONS = 1000

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.inner = None
        self.fallback = None
        self.errors = 0
        self._has_slot = _MODEL_SLOTS.acquire(blocking=False)
        try:
            from arc_action_economy.agent_play import PlayAgent
            self.inner = PlayAgent(
                budget_s=float(os.getenv("ARC_BUDGET_S", "295")),
                model_name=os.getenv("ARC_MODEL_PATH", "Qwen/Qwen2.5-3B"),
                no_model=(not self._has_slot) or _PRELOADED is None,
                preloaded=_PRELOADED if self._has_slot else None,
            )
            self.inner.reset(self.game_id)
            print(f"[my_agent] {self.game_id}: model slot {'YES' if self._has_slot else 'no -> heuristic-only'}")
        except Exception as e:                                   # noqa: BLE001
            print(f"[my_agent] PlayAgent unavailable ({type(e).__name__}: {e}); v0 fallback")
            from my_agent_v0 import MyAgent as V0
            self.fallback = V0(*args, **kwargs)

    def _release_slot(self):
        if getattr(self, "_has_slot", False):
            self._has_slot = False
            _MODEL_SLOTS.release()

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        if self.fallback is not None:
            return self.fallback.is_done(frames, latest_frame)
        done = latest_frame.state is GameState.WIN
        if done or (self.inner is not None and self.inner._elapsed() > self.inner.budget):
            self._release_slot()                    # hand the model to another game
        return done

    def choose_action(self, frames: list[FrameData], latest_frame: FrameData) -> GameAction:
        if self.fallback is not None:
            return self.fallback.choose_action(frames, latest_frame)
        if latest_frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            # the engine wants an explicit RESET; don't record it as a transition
            self.inner.prev_spec = None
            return GameAction.RESET
        if not self._has_slot and not _MODEL_READY.is_set():
            import time as _t
            left = _BARRIER_S - (_t.monotonic() - _IMPORT_T0)
            if left > 0:
                _MODEL_READY.wait(timeout=left)              # give the slot game the CPU
                self.inner.t0 = _t.monotonic()               # its play budget starts now
            _MODEL_READY.set()
        try:
            action, _data = self.inner.choose_action(frames, latest_frame)  # set_data already applied
            if self._has_slot and not _MODEL_READY.is_set() and self.inner.phase == "play":
                _MODEL_READY.set()                           # trained (or gave up): release the others
                print(f"[my_agent] {self.game_id}: barrier released at t={self.inner._elapsed():.0f}s, model={'yes' if self.inner.model is not None else 'no'}", flush=True)
            return action
        except Exception as e:                                   # noqa: BLE001
            # a bad step must not end the run; retry the model path a few times
            # (transient errors deserve retries -- deterministic ones repeat and
            # hit the cap), then degrade to v0 for the rest of this game
            self.errors += 1
            print(f"[my_agent] PlayAgent step failed ({type(e).__name__}: {e}); error {self.errors}/3")
            if self.errors < 3:
                self.inner.prev_spec = None          # drop the broken transition
                return GameAction.RESET if latest_frame.state is GameState.GAME_OVER else GameAction.ACTION1
            from my_agent_v0 import MyAgent as V0
            self.fallback = V0(None, game_id=self.game_id)
            return self.fallback.choose_action(frames, latest_frame)
