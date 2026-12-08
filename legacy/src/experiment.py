"""Two-factor experiment cell: (model, game, policy, seed) → episode record.

Both policies run the SAME K-sample prediction measurement at every step —
the fidelity trace (accuracy per interaction) is measured identically.
The only difference is action choice:
  - "infogain":  argmax disagreement across the K samples (selector)
  - "heuristic": uniform random over candidates
This isolates the exploration-policy factor (PRD §5.1b).
"""

from __future__ import annotations

import json
import random
import time

import numpy as np
from arcengine.enums import GameAction

from .baseline_agent import ACTION_TO_SEMANTIC, SEMANTIC_TO_ACTION, _changed_pixels
from .selector import DisagreementSelector


def enumerate_candidates(grid, frame, rng, n_clicks: int = 3) -> list[dict]:
    candidates = []
    for a in frame.available_actions:
        ga = a if isinstance(a, GameAction) else GameAction.from_id(int(a))
        if ga == GameAction.RESET:
            continue
        name = ACTION_TO_SEMANTIC[ga]
        if name == "click":
            vals, counts = np.unique(grid, return_counts=True)
            bg = vals[counts.argmax()]
            ys, xs = np.nonzero(grid != bg)
            if len(xs):
                idx = rng.sample(range(len(xs)), min(n_clicks, len(xs)))
                for i in idx:
                    candidates.append({"name": "click", "x": int(xs[i]), "y": int(ys[i])})
        else:
            candidates.append({"name": name})
    return candidates or [{"name": "up"}]


def run_cell(
    arc,
    game: str,
    policy: str,
    model: str,
    client,
    steps: int = 30,
    k: int = 3,
    seed: int = 0,
    probe_every: int = 4,
) -> dict:
    """Every `probe_every`-th step is a PROBE step: both arms execute an
    identically-seeded random candidate, and only probe steps feed the
    fidelity trace (F1 fix — removes selection bias from policy choice).
    Caveat: states still diverge across arms after the first differing
    action; probe steps de-bias the *action* selection, not the visited-state
    distribution."""
    assert policy in ("infogain", "heuristic")
    rng = random.Random(seed)
    probe_rng = random.Random(10_000 + seed)  # identical across arms
    env = arc.make(game)
    frame = env.reset()
    # Must honour the SAME switches as the replay path, or pre-flight measures
    # a configuration that never runs - which is the one thing pre-flight
    # exists to prevent. (It reported 39.7 s/decision for a REGIONS=0 run
    # because it silently used regions=True.)
    import os as _os
    selector = DisagreementSelector(client, model, k=k,
                                    regions=_os.getenv("REGIONS", "1") != "0")

    trace = []
    t_start = time.monotonic()
    for step in range(steps):
        grid = np.asarray(frame.frame[-1])
        candidates = enumerate_candidates(grid, frame, rng)

        # Identical measurement in both arms: K samples over all candidates.
        chosen_by_selector, info = selector.select(grid, candidates)
        is_probe_step = probe_every > 0 and step % probe_every == probe_every - 1
        if is_probe_step:
            spec = probe_rng.choice(candidates)
        elif policy == "infogain":
            spec = chosen_by_selector
        else:
            spec = rng.choice(candidates)

        action = SEMANTIC_TO_ACTION[spec["name"]]
        data = {"x": spec["x"], "y": spec["y"]} if spec["name"] == "click" else None
        prev_grid, prev_levels = grid, frame.levels_completed
        frame = env.step(action, data=data)
        new_grid = np.asarray(frame.frame[-1])
        changed = _changed_pixels(prev_grid, new_grid)

        # Score the executed action's prediction: majority vote over its K samples.
        spec_key = json.dumps(spec)
        sample = info["samples"].get(spec_key, {"will_change": [], "regions": []})
        votes = sample["will_change"]
        majority_pred = (sum(votes) > len(votes) / 2) if votes else None
        actual_changed = changed > 0
        trace.append(
            {
                "step": step,
                "probe_step": is_probe_step,
                "policy_choice": spec,
                "selector_choice": chosen_by_selector,
                "scores": info["scores"],
                "chosen_disagreement": info["scores"].get(spec_key),
                "predicted_changed": majority_pred,
                "actual_changed": actual_changed,
                "direction_correct": (majority_pred == actual_changed)
                if majority_pred is not None
                else None,
                "observed_changed_pixels": int(changed),
                "levels_delta": frame.levels_completed - prev_levels,
                "seconds": info["seconds"],
                "prompt_tokens": info.get("prompt_tokens"),
                "completion_tokens": info.get("completion_tokens"),
                "parse_failures": info.get("parse_failures"),
            }
        )
        state = str(frame.state)
        if "NOT_FINISHED" not in state:
            if "GAME_OVER" in state:
                frame = env.reset()
                continue
            break

    return {
        "game": game,
        "policy": policy,
        "model": model,
        "k": k,
        "seed": seed,
        "steps": len(trace),
        "levels_completed": frame.levels_completed,
        "win_levels": frame.win_levels,
        "wall_seconds": round(time.monotonic() - t_start, 1),
        "trace": trace,
    }
