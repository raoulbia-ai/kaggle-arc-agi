"""Paired-probe runs: every rung answers the same question about the same
frame (PRD §5.1d).

A single episode is driven by a fixed seeded policy, so the state trajectory
is identical for every model. At each probe step all rungs predict the same
candidate set on the same frame, and all are scored against the same observed
outcome. This removes the cross-rung state-distribution confound (R12) and
collapses the fidelity half of the sweep from one episode-set per rung to one
episode-set total.

Requires every rung resident simultaneously — the reason the measurement
needs 128 GB unified memory rather than merely a lot of GPU-hours.
"""

from __future__ import annotations

import json
import random
import time

import numpy as np

from .experiment import enumerate_candidates
from .baseline_agent import SEMANTIC_TO_ACTION, _changed_pixels
from .selector import CandidatePrediction, PREDICT_PROMPT, extract_json_predictions
from .rendering import grid_to_png_b64


def _query_rung(client, model: str, grid, candidates: dict[str, dict], k: int,
                temperature: float, max_tokens: int = 500) -> dict[str, CandidatePrediction]:
    cand_lines = "\n".join(f"  {cid}: {json.dumps(spec)}" for cid, spec in candidates.items())
    content = [
        {"type": "text", "text": PREDICT_PROMPT.format(
            memory="", transitions="[]", candidates=cand_lines)},
        {"type": "image_url", "image_url": {
            "url": f"data:image/png;base64,{grid_to_png_b64(grid)}"}},
    ]
    samples = {cid: CandidatePrediction([], []) for cid in candidates}
    for _ in range(k):
        resp = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": content}],
            max_tokens=max_tokens, temperature=temperature,
        )
        obj = extract_json_predictions(resp.choices[0].message.content or "")
        if not obj:
            continue
        for cid in candidates:
            pred = obj.get(cid)
            if isinstance(pred, dict):
                samples[cid].will_change.append(bool(pred.get("board_will_change")))
                region = pred.get("change_region")
                samples[cid].regions.append(
                    [int(v) for v in region]
                    if isinstance(region, (list, tuple)) and len(region) == 4 else None
                )
    return samples


def run_paired_probe(
    arc,
    game: str,
    client,
    rungs: list[str],
    steps: int = 24,
    k: int = 3,
    seed: int = 0,
    temperature: float = 0.9,
) -> dict:
    """Drive one seeded-random episode; every rung predicts every step."""
    rng = random.Random(seed)
    env = arc.make(game)
    frame = env.reset()

    trace = []
    t0 = time.monotonic()
    for step in range(steps):
        grid = np.asarray(frame.frame[-1])
        cand_list = enumerate_candidates(grid, frame, rng)
        candidates = {f"a{i}": spec for i, spec in enumerate(cand_list)}

        # All rungs, same frame, same candidates, same question.
        rung_samples = {}
        for model in rungs:
            t_rung = time.monotonic()
            rung_samples[model] = (
                _query_rung(client, model, grid, candidates, k, temperature),
                round(time.monotonic() - t_rung, 1),
            )

        # Execute the seeded action — identical trajectory for every rung.
        spec = rng.choice(cand_list)
        action = SEMANTIC_TO_ACTION[spec["name"]]
        data = {"x": spec["x"], "y": spec["y"]} if spec["name"] == "click" else None
        prev_grid, prev_levels = grid, frame.levels_completed
        frame = env.step(action, data=data)
        changed = _changed_pixels(prev_grid, np.asarray(frame.frame[-1]))
        actual_changed = changed > 0

        executed_cid = next((c for c, s in candidates.items() if s == spec), None)
        entry = {
            "step": step,
            "executed": spec,
            "actual_changed": actual_changed,
            "changed_pixels": int(changed),
            "levels_delta": frame.levels_completed - prev_levels,
            "rungs": {},
        }
        for model, (samples, secs) in rung_samples.items():
            cp = samples.get(executed_cid) if executed_cid else None
            votes = cp.will_change if cp else []
            majority = (sum(votes) > len(votes) / 2) if votes else None
            entry["rungs"][model] = {
                "predicted_changed": majority,
                "direction_correct": (majority == actual_changed) if majority is not None else None,
                "executed_disagreement": round(cp.disagreement(), 3) if cp else None,
                "mean_disagreement": round(
                    float(np.mean([s.disagreement() for s in samples.values()])), 3
                ) if samples else None,
                "seconds": secs,
            }
        trace.append(entry)

        state = str(frame.state)
        if "NOT_FINISHED" not in state:
            if "GAME_OVER" in state:
                frame = env.reset()
                continue
            break

    return {
        "type": "paired_probe",
        "game": game,
        "rungs": rungs,
        "k": k,
        "seed": seed,
        "temperature": temperature,
        "steps": len(trace),
        "levels_completed": frame.levels_completed,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "trace": trace,
    }
