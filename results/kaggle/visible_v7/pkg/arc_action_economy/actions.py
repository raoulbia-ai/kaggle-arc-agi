"""Action vocabulary and candidate enumeration for the game engine.

Extracted from `baseline_agent.py` and `experiment.py` when those moved to
`legacy/` (PRD v2 R5.1). They went with the retired disagreement idea, but these
few pieces belong to the *recorder* -- `probe_record.record_episode`, which is
model-free and still the source of every training set we have (R5.2). Keeping
them here means the live pipeline imports nothing from `legacy/` (R5.5).

Unchanged from the originals, deliberately: this was a move, not a rewrite.
"""

from __future__ import annotations

import numpy as np
from arcengine.enums import GameAction

SEMANTIC_TO_ACTION = {
    "up": GameAction.ACTION1,
    "down": GameAction.ACTION2,
    "left": GameAction.ACTION3,
    "right": GameAction.ACTION4,
    "spacebar": GameAction.ACTION5,
    "click": GameAction.ACTION6,
    "extra": GameAction.ACTION7,
    "reset": GameAction.RESET,
}
ACTION_TO_SEMANTIC = {v: k for k, v in SEMANTIC_TO_ACTION.items()}


def _changed_pixels(a: list[list[int]], b: list[list[int]], border: int = 3) -> int:
    """Count differing cells, ignoring `border` rings.

    NOTE the default border here is 3, while the delta target uses
    `encoding.BORDER` = 2 (chosen by measurement in F15). They are not the same
    knob: this only annotates recordings with a rough "did much change" count and
    never feeds a reported metric. Left as it was so old recordings stay
    reproducible -- but do not reuse this as the border policy for anything
    scored. That policy lives in `encoding.transition_delta`, in one place.
    """
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape:
        return int(x.size)
    if min(x.shape) > 2 * border:
        x, y = x[border:-border, border:-border], y[border:-border, border:-border]
    return int((x != y).sum())


def enumerate_candidates(grid, frame, rng, n_clicks: int = 3) -> list[dict]:
    """The actions worth trying from this frame, with a few sampled click targets."""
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
