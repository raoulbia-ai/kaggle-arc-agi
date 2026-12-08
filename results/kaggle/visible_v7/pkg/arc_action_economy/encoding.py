"""Compact text encoding of ARC-AGI-3 frames and transitions.

The whole test-time-training design rests on this file. Measured on the recorded
episodes (2026-08-19): grids are 64x64 with 5-6 colours, and only 1.2-3.3% of
cells change per step.

    raw grid as text        4096 tokens
    run-length encoded       150-575 tokens
    delta (changed cells)      8-370 tokens

So the world model is trained to predict the DELTA, not the frame: ~10x cheaper
state, ~40x cheaper target. A training example is (state, action) -> delta at
roughly 250-950 tokens, which is what makes weight-based learning affordable
here at all.

Every function here must be exactly invertible. `scripts/verify_encoding.py`
asserts round-trip identity over every recorded frame before any training runs.

ENCODING_VERSION is recorded in every result row. Two false findings in this
project (F13, F14) came from an instrument setting silently changing what a
metric meant; the encoding is the most load-bearing setting there is.
"""

from __future__ import annotations

import numpy as np

ENCODING_VERSION = "rle1b2"

# Rings 0 and 1 of every frame carry a status display (a bar or counter) that
# updates independently of the game board. Measured over 119 transitions per
# game: on tn36 91% of transitions change ONLY border cells, vc33 98%, r11l 87%.
# Left in, a world model would spend its capacity learning a counter and score
# well for it, while the board it is supposed to model sat still.
#
# Trimming 2 removes the artifact; trimming 3 changes no screening verdict and
# only discards real board (ls20 headroom 0.901 -> 0.790), so 2 it is. The
# untrimmed target looks better than it is: 21 of 25 games appear usable, 17 of
# 25 actually are.
BORDER = 2


def crop(grid, border: int = BORDER):
    """Drop the status-display rings so only the playable board is modelled."""
    g = np.asarray(grid)
    if border <= 0:
        return g
    if min(g.shape) <= 2 * border:
        return g
    return g[border:-border, border:-border]


def encode_grid(grid) -> str:
    """Row-major run-length encoding: '<h>x<w>:v*n v*n ...' (n omitted when 1).

    Shape is carried in the header so decoding needs no external context — a
    prediction that has to be decoded standalone must be self-describing.
    """
    g = np.asarray(grid)
    if g.ndim != 2:
        raise ValueError(f"expected 2-D grid, got shape {g.shape}")
    flat = g.reshape(-1)
    if flat.size == 0:
        return f"{g.shape[0]}x{g.shape[1]}:"

    parts: list[str] = []
    val = int(flat[0])
    run = 1
    for cur in flat[1:]:
        cur = int(cur)
        if cur == val:
            run += 1
        else:
            parts.append(f"{val}*{run}" if run > 1 else f"{val}")
            val, run = cur, 1
    parts.append(f"{val}*{run}" if run > 1 else f"{val}")
    return f"{g.shape[0]}x{g.shape[1]}:" + " ".join(parts)


def decode_grid(text: str) -> np.ndarray:
    """Inverse of encode_grid. Raises on any malformed or wrong-length input.

    Strictness is deliberate: a model prediction that decodes to the wrong
    number of cells is a failed prediction, not something to pad and score.
    """
    head, _, body = text.partition(":")
    hs, _, ws = head.strip().partition("x")
    h, w = int(hs), int(ws)

    out = np.empty(h * w, dtype=np.int16)
    i = 0
    for tok in body.split():
        v, star, n = tok.partition("*")
        val = int(v)
        run = int(n) if star else 1
        if run < 1:
            raise ValueError(f"non-positive run in token {tok!r}")
        if i + run > h * w:
            raise ValueError(f"run overflows grid: {i + run} > {h * w}")
        out[i : i + run] = val
        i += run
    if i != h * w:
        raise ValueError(f"short encoding: filled {i} of {h * w} cells")
    return out.reshape(h, w)


def encode_delta(before, after) -> str:
    """Changed cells as 'x,y,v' triples in row-major order; '' means no change.

    x is the column and y is the row, matching the action co-ordinates the game
    uses for clicks, so the model sees one co-ordinate convention rather than
    two.
    """
    a, b = np.asarray(before), np.asarray(after)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    ys, xs = np.nonzero(a != b)
    return " ".join(f"{int(x)},{int(y)},{int(b[y, x])}" for y, x in zip(ys, xs))


def decode_delta(text: str) -> list[tuple[int, int, int]]:
    """Inverse of encode_delta -> [(x, y, value), ...]."""
    out: list[tuple[int, int, int]] = []
    for tok in text.split():
        x, y, v = tok.split(",")
        out.append((int(x), int(y), int(v)))
    return out


def decode_delta_prefix(text: str) -> tuple[list[tuple[int, int, int]], bool]:
    """Decode as many leading cells as parse, and say whether any were dropped.

    A model that runs into its token budget mid-list emits a final item like
    '3,4' or '3,4,'. `decode_delta` rejects the whole answer, so a reply that was
    otherwise well-formed scores identically to noise -- observed on a run where
    97% of answers were discarded this way. This lets us report how much of that
    is budget rather than nonsense, WITHOUT changing what `f1` means: the strict
    parse stays the headline, this is a second number beside it.
    """
    cells: list[tuple[int, int, int]] = []
    toks = text.split()
    for i, tok in enumerate(toks):
        try:
            x, y, v = tok.split(",")
            cells.append((int(x), int(y), int(v)))
        except ValueError:
            # only a trailing fragment is treated as truncation; a malformed
            # item in the middle means the answer really is malformed
            return (cells, True) if i == len(toks) - 1 else ([], False)
    return cells, False


def apply_delta(before, delta: str | list[tuple[int, int, int]]) -> np.ndarray:
    """Apply a delta to a frame, returning a new frame."""
    out = np.array(before, dtype=np.int16, copy=True)
    cells = decode_delta(delta) if isinstance(delta, str) else delta
    h, w = out.shape
    for x, y, v in cells:
        if not (0 <= y < h and 0 <= x < w):
            raise ValueError(f"cell ({x},{y}) outside {w}x{h} grid")
        out[y, x] = v
    return out


def transition_delta(before, after, border: int = BORDER) -> str:
    """Delta over the playable board only — the canonical training target.

    Prefer this over calling encode_delta directly: it is the one place the
    border policy is applied, so an experiment cannot silently disagree with the
    screen about what counts as a change.
    """
    return encode_delta(crop(before, border), crop(after, border))


def encode_action(action: dict) -> str:
    """Actions as 'name' or 'name@x,y' — stable ordering, no JSON punctuation."""
    name = action.get("name", "?")
    if "x" in action and "y" in action:
        return f"{name}@{int(action['x'])},{int(action['y'])}"
    return str(name)


def cell_metrics(pred_delta: str, true_delta: str) -> dict:
    """Precision/recall/F1 over changed cells, plus exact-match.

    Scored on (x, y, value) triples, so moving a cell to the WRONG colour counts
    as both a false positive and a false negative — predicting 'something
    changes here' is not credited unless the predicted value is right.

    This is deliberately dense. The previous probe scored a single boolean
    ('did anything change?') which turned out to be degenerate on 19 of 25 games
    (F10/F11/F12); cell-level counts cannot collapse that way, because a frame
    with 50 changed cells carries 50 units of signal rather than one.
    """
    try:
        p = set(decode_delta(pred_delta))
    except (ValueError, IndexError):
        p = None  # unparseable prediction is a failure, not a zero-size delta
    t = set(decode_delta(true_delta))

    # second opinion on a rejected answer: was it cut off, or is it nonsense?
    # additive only -- `f1` below is untouched so older results stay comparable
    salv, truncated = decode_delta_prefix(pred_delta)
    sp = set(salv)
    s_tp, s_fp, s_fn = len(sp & t), len(sp - t), len(t - sp)
    s_prec = s_tp / (s_tp + s_fp) if (s_tp + s_fp) else (1.0 if not t else 0.0)
    s_rec = s_tp / (s_tp + s_fn) if (s_tp + s_fn) else 1.0
    f1_salvaged = (2 * s_prec * s_rec / (s_prec + s_rec)) if (s_prec + s_rec) else 0.0

    if p is None:
        return {"parse_ok": False, "exact": False, "tp": 0, "fp": 0,
                "fn": len(t), "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "n_true": len(t), "truncated": truncated,
                "f1_salvaged": round(f1_salvaged, 4)}

    tp = len(p & t)
    fp = len(p - t)
    fn = len(t - p)
    precision = tp / (tp + fp) if (tp + fp) else (1.0 if not t else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"parse_ok": True, "exact": p == t, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "n_true": len(t), "truncated": False,
            "f1_salvaged": round(f1, 4)}
