"""Shared data preparation for the PRD v2 proof-of-concept experiments.

Every number these experiments report depends on three choices: how a transition
becomes a (prompt, answer) pair, where the train/test boundary falls, and how the
model-free floors are computed. `docs/experiment-protocol.md` 3d requires any
setting that affects a metric to be applied in exactly one place, so both
`scripts/poc_ttt.py` and `scripts/poc_epochs.py` import them from here rather
than keeping their own copy.

The split is temporal and never shuffled: neighbouring frames are near-identical,
so shuffling would put the same board on both sides and inflate everything.
"""

import json
import pathlib

import numpy as np

from .encoding import BORDER, cell_metrics, crop, encode_action, encode_grid, transition_delta

N_TEST = 40


def load_pairs(game: str, seed: int):
    """Return (pairs, source_path) for one recorded playthrough.

    A pair is (prompt, answer): the board and the button pressed, against the
    list of cells that changed as a result.
    """
    src = pathlib.Path(f"results/screen/probes_{game}_s{seed}_n400.json")
    if not src.exists():
        src = pathlib.Path(f"results/screen/probes_{game}_s{seed}_n120.json")
    pts = json.loads(src.read_text())["points"]

    pairs = []
    for a, b in zip(pts, pts[1:]):
        ga, gb = np.asarray(a["grid"]), np.asarray(b["grid"])
        if ga.shape != gb.shape:
            continue
        pairs.append((f"S: {encode_grid(crop(ga, BORDER))}\n"
                      f"A: {encode_action(a['executed'])}\nD:",
                      " " + transition_delta(ga, gb)))
    return pairs, src


def split(pairs, n_test: int = N_TEST):
    """Early game trains, latest `n_test` transitions are held out. Never shuffled."""
    return pairs[:-n_test], pairs[-n_test:]


def floors(pairs, n_test: int = N_TEST):
    """The two model-free baselines, scored the same way the model will be.

    Restricted to test cases where something actually changed — a model that
    always answers "nothing happened" otherwise scores exactly the do-nothing
    floor while having learned nothing (protocol 3a).

    Returns (empty_f1, repeat_f1, live_idx, truths).
    """
    _, test = split(pairs, n_test)
    truths = [t.strip() for _, t in test]
    live_idx = [i for i, t in enumerate(truths) if t != ""]

    empty_f1 = (float(np.mean([cell_metrics("", truths[i])["f1"] for i in live_idx]))
                if live_idx else 0.0)

    memo, repl = {}, []
    for i, (p, t) in enumerate(pairs):
        act = p.split("A: ")[1].split("\n")[0]
        if i >= len(pairs) - n_test:
            repl.append(memo.get(act, ""))
        memo[act] = t.strip()
    repeat_f1 = (float(np.mean([cell_metrics(repl[i], truths[i])["f1"] for i in live_idx]))
                 if live_idx else 0.0)

    return empty_f1, repeat_f1, live_idx, truths
