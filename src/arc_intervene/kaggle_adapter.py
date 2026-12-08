"""Kaggle inversion adapter for CONS-C (docs/journal.md 2026-09-04).

The competition framework PULLS one action per `choose_action(frames, latest)`
call; ConsCAgent PUSHES actions through env.act() in its own loop.  This
adapter runs the agent in a worker thread against a queue-backed env shim
that mirrors the twins.IVEnv surface the agent consumes.

CPU-only, numpy-only; no model, no network, no game-specific constants.
"""
from __future__ import annotations

import queue
import threading

import numpy as np

from .twins import Done


class _QueueEnv:
    """twins.IVEnv-surface shim: act()/reset() emit the requested action and
    block until the framework delivers the resulting frame."""

    def __init__(self, budget=200_000):
        self.aq = queue.Queue()      # worker -> framework: requested actions
        self.fq = queue.Queue()      # framework -> worker: resulting frames
        self.budget = budget
        self.actions = 0
        self.levels = 0
        self.deaths = 0
        self.last_reward = None
        self.fr = None
        self.closed = False

    # -- worker side -------------------------------------------------------
    def _exchange(self, req):
        if self.closed:
            raise Done("CLOSED")
        self.aq.put(req)
        fr = self.fq.get()
        if fr is None:
            self.closed = True
            raise Done("CLOSED")
        self.fr = fr
        self.actions += 1
        if self.actions > self.budget:
            raise Done("BUDGET")
        return fr

    def grid(self):
        return np.asarray(self.fr.frame[-1], dtype=np.uint8)

    def state(self):
        return str(self.fr.state)

    def legal_ids(self):
        return sorted(int(getattr(a, "value", a))
                      for a in self.fr.available_actions)

    def reset(self):
        self._exchange(("reset", None))
        self.levels = self.fr.levels_completed
        return self.grid()

    def act(self, sig, click_cell=None):
        if sig[0] == "c":
            self._exchange(("click", tuple(click_cell)))
        else:
            self._exchange(("aid", int(sig[1])))
        self.last_reward = getattr(self.fr, "reward", None)
        note = ""
        if self.fr.levels_completed > self.levels:
            self.levels = self.fr.levels_completed
            note = "LEVELUP"
        st = str(self.fr.state)
        if "WIN" in st:
            raise Done("WIN")
        if "GAME_OVER" in st:
            self.deaths += 1
            note = "DEATH"
        return self.grid(), note


class ConsCKaggle:
    """Per-game driver: worker thread runs ConsCAgent.run(); the framework
    pulls requested actions.  Falls back to RESET requests on worker death
    or slow computation (never blocks the rerun)."""

    def __init__(self, game_id, log=lambda *a: None, budget=200_000):
        from .consc import ConsCAgent
        self.env = _QueueEnv(budget)
        self.log = log
        self.game_id = game_id
        self.worker_dead = False

        def _work():
            try:
                ag = ConsCAgent(self.env, log=log, simple=True)
                ag.run()
            except Done:
                pass
            except Exception as e:                       # noqa: BLE001
                log(f"[consc] worker error {type(e).__name__}: {e}")
            finally:
                self.worker_dead = True

        self.thread = threading.Thread(target=_work, daemon=True)
        self.started = False
        self.pending = None          # first request arrives before first frame

    def next_request(self, latest_frame, timeout=25.0):
        """Deliver the latest frame to the worker; return the next requested
        action as ('reset'|'aid'|'click', payload) or None on failure."""
        if not self.started:
            self.started = True
            self.thread.start()
            # the worker's first call is reset(); it emits before needing a frame
        else:
            self.env.fq.put(latest_frame)
        try:
            req = self.env.aq.get(timeout=timeout)
        except queue.Empty:
            return None
        return req

    def close(self):
        self.env.fq.put(None)
