"""Phase B of the retired disagreement probe, split out of probe_record.py.

Moved under PRD v2 R5.1. `record_episode` stayed behind because it is
model-free and still produces every training set; this half drove the
disagreement selector, which is the idea that was retired.
"""

from __future__ import annotations

import json
import time

import numpy as np


def replay_rung(record: dict, client, model: str, k: int = 3,
                temperature: float = 0.9) -> dict:
    """Phase B — ask one rung every recorded probe question; score vs outcomes."""
    from .selector import DisagreementSelector

    import os as _os
    sel = DisagreementSelector(client, model, k=k, temperature=temperature,
                               regions=_os.getenv("REGIONS", "1") != "0")
    rows, t0 = [], time.monotonic()

    for pt in record["points"]:
        grid = np.asarray(pt["grid"])
        _, info = sel.select(grid, pt["candidates"])
        key = json.dumps(pt["executed"])
        sample = info["samples"].get(key, {"will_change": []})
        votes = sample["will_change"]
        majority = (sum(votes) > len(votes) / 2) if votes else None
        rows.append({
            "step": pt["step"],
            "predicted_changed": majority,
            "actual_changed": pt["actual_changed"],
            "direction_correct": (majority == pt["actual_changed"]) if majority is not None else None,
            "executed_disagreement": info["scores"].get(key),
            "mean_disagreement": round(
                sum(info["scores"].values()) / max(len(info["scores"]), 1), 3),
            "parse_failures": info.get("parse_failures"),
            # Batched n=K sampling is the reason this project runs vLLM at all:
            # one request returns K samples sharing a single weight read, ~3x
            # faster than K serial calls. The selector silently falls back to
            # serial if a backend ignores `n`, so record it: 1 = batched,
            # K = fell back. Without this the only way to tell is log forensics.
            "calls": info.get("calls"),
            "samples_used": len(votes),
            "prompt_tokens": info.get("prompt_tokens"),
            "completion_tokens": info.get("completion_tokens"),
            "seconds": info["seconds"],
        })

    return {
        "model": model, "k": k, "game": record["game"], "seed": record["seed"],
        "n_points": len(rows),
        "wall_seconds": round(time.monotonic() - t0, 1),
        "rows": rows,
    }
