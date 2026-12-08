"""Record-then-replay paired probes (supersedes the resident-ladder design).

Why this exists
---------------
Paired probing requires every rung to answer THE SAME question about THE SAME
frame — it does NOT require the rungs to be in memory at the same time. Phase A
records a seeded-random episode (no model involved at all), capturing the frame,
candidate set and observed outcome at each probe point. Phase B replays those
recorded probe points against one rung at a time.

Identical inputs, identical outcomes to score against, one model resident at a
time. Simultaneous residency would only save wall-clock, never correctness —
and on a shared GPU it fails outright, because vLLM measures
`--gpu-memory-utilization` against TOTAL device memory including other
processes: a third server computed "Available KV cache memory: -6.18 GiB".
"""

from __future__ import annotations

import json
import random
import time

import numpy as np

from .actions import SEMANTIC_TO_ACTION, _changed_pixels, enumerate_candidates


def record_episode(arc, game: str, steps: int = 24, seed: int = 0) -> dict:
    """Phase A — drive a seeded-random episode, capture probe points. No model."""
    rng = random.Random(seed)
    env = arc.make(game)
    frame = env.reset()
    points = []

    for step in range(steps):
        grid = np.asarray(frame.frame[-1])
        cands = enumerate_candidates(grid, frame, rng)
        spec = rng.choice(cands)

        action = SEMANTIC_TO_ACTION[spec["name"]]
        data = {"x": spec["x"], "y": spec["y"]} if spec["name"] == "click" else None
        prev_levels = frame.levels_completed
        frame = env.step(action, data=data)
        changed = _changed_pixels(grid, np.asarray(frame.frame[-1]))

        points.append({
            "step": step,
            "grid": grid.tolist(),
            "candidates": cands,
            "executed": spec,
            "actual_changed": bool(changed > 0),
            "changed_pixels": int(changed),
            "levels_delta": frame.levels_completed - prev_levels,
        })

        state = str(frame.state)
        if "NOT_FINISHED" not in state:
            if "GAME_OVER" in state:
                frame = env.reset()
                continue
            break

    return {
        "type": "probe_record",
        "game": game,
        "seed": seed,
        "points": points,
        "levels_completed": frame.levels_completed,
    }
