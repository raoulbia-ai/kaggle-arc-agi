"""Object-level (prompt, answer) pairs, split, floors and scoring bridge (PRD v3).

Mirrors `poc_data.py` for the v2 format so the two can be compared like for
like: same recordings, same temporal split, same held-out window, same
cell-level metric. The only thing that changes is what the model reads and
writes:

    prompt   "O: A 9@(34,21) 3x8 | B 4@(37,21) 3x8\nA: right\nT:"
    answer   " A (34,21)->(37,21)"

Scoring goes BACK through rendering to cells, so `cell_metrics`, the v2 floors
and every v2 number remain comparable. An unparseable transaction renders to
"no change" and is counted as a parse failure, never silently as correct.
"""

from __future__ import annotations

import json
import pathlib
import random

import numpy as np

from .encoding import BORDER, cell_metrics, crop, encode_action, transition_delta
from .objects import OBJFMT_VERSION, apply, background, describe, perceive, track, transactions

N_TEST = 40


_LT_CACHE: dict = {}


def load_transitions(game: str, seed: int, conn8: bool = False, n: int | None = None):
    """[(prev_objs, action, cur_objs, before_grid, after_grid, bg)] for one recording.
    n forces a specific recording length (e.g. 400 = the memo's random-play files).
    Cached per process: the harness calls this ~13 times per run (train, four test
    sets, floors under two connectivities) and each call perceives 4,000 frames."""
    key = (game, seed, conn8, n)
    if key not in _LT_CACHE:
        _LT_CACHE[key] = _load_transitions_uncached(game, seed, conn8, n)
    return _LT_CACHE[key]


def _load_transitions_uncached(game: str, seed: int, conn8: bool = False, n: int | None = None):
    src = pathlib.Path(f"results/screen/probes_{game}_s{seed}_n{n or 4000}.json")
    if not src.exists():
        src = pathlib.Path(f"results/screen/probes_{game}_s{seed}_n400.json")
    pts = json.loads(src.read_text())["points"]
    out, prev = [], None
    # A recording is normally consecutive frames (after = next point's grid).
    # Stratified toy recordings store each sampled transition with its own
    # "grid_after", because the sampled transitions are not consecutive.
    steps = ([(a, {"grid": a["grid_after"]}) for a in pts] if pts and "grid_after" in pts[0]
             else list(zip(pts, pts[1:])))
    g0 = crop(np.asarray(pts[0]["grid"]), BORDER) if pts else None
    for a, b in steps:
        ga, gb = crop(np.asarray(a["grid"]), BORDER), crop(np.asarray(b["grid"]), BORDER)
        if ga.shape != gb.shape:
            prev = None
            continue
        bg = background(ga)
        pobjs = prev if prev is not None else perceive(ga, bg, conn8)
        # Ids restart at a level-up or a reset (the next frame is the level's
        # initial layout again). Tracking THROUGH those boundaries is what made
        # sp80's mover 'K' become 'J' after a layout change, and the trained
        # model then predicted the right move for the wrong letter (F25).
        # check_ids.py measures exactly this; re-perceiving here is what it tests.
        boundary = bool(a.get("levels_delta")) or (g0 is not None and np.array_equal(gb, g0)
                                                      and not np.array_equal(ga, g0))
        if a.get("reset"):
            # the frame after a GAME_OVER/WIN reset is not a consequence of the
            # action; it is excluded from the data and ids restart after it
            prev = None
            continue
        cobjs = perceive(gb, bg, conn8) if boundary else track(pobjs, perceive(gb, bg, conn8))
        out.append((pobjs, action_term(a["executed"], pobjs), cobjs, ga, gb, bg))
        prev = cobjs if "grid_after" not in a else None
    return out, src


def action_term(executed: dict, objs) -> str:
    """The locked action term (change 2): keys as-is; clicks as
    click:<id of the object under the cursor> or click:empty. Coordinates in
    the recording are full-frame; objects live in the cropped frame."""
    name = executed.get("name", "?")
    if name != "click":
        return name
    x, y = int(executed.get("x", -1)) - BORDER, int(executed.get("y", -1)) - BORDER
    for o in objs:
        if (x, y) in o.cells:
            return f"click:{o.oid}"
    return "click:empty"


def to_pair(t) -> tuple[str, str]:
    pobjs, act, cobjs, *_ = t
    return f"O: {describe(pobjs)}\nA: {act}\nT:", " " + transactions(pobjs, cobjs)


def split(items, n_test: int = N_TEST):
    return items[:-n_test], items[-n_test:]


def score(pred_text: str, t) -> dict:
    """Render the predicted transaction and score it as cells, v2-style."""
    pobjs, _, _, ga, gb, bg = t
    truth = transition_delta(ga, gb)
    try:
        after = render_objs(apply(pred_text.strip(), pobjs), ga.shape, bg)
        pred = transition_delta(ga, after)
        ok = True
    except (ValueError, IndexError, KeyError):
        pred, ok = "", False
    m = cell_metrics(pred, truth)
    m["parse_ok"] = ok
    return m


def render_objs(objs, shape, bg):
    from .objects import render
    return render(objs, shape, bg)


def floors(items, n_test: int = N_TEST) -> dict:
    """Three model-free floors at object level, scored on the held-out window
    restricted to transitions where something changed (protocol 3a).

      no-change        : predict "none"
      replay           : same action -> the last transaction it produced
      mean-move        : each object moves by this action's mean training displacement
    """
    train, test = split(items, n_test)
    live = [t for t in test if transition_delta(t[3], t[4]) != ""]

    # replay: last transaction text per action, built over the whole sequence
    memo, repl = {}, []
    for i, t in enumerate(items):
        if i >= len(items) - n_test:
            repl.append(memo.get(t[1], "none"))
        memo[t[1]] = transactions(t[0], t[2])
    repl = [r for r, t in zip(repl, test) if transition_delta(t[3], t[4]) != ""]

    # mean move per action, from training pure moves only
    moves: dict[str, list] = {}
    for pobjs, act, cobjs, *_ in train:
        p = {o.oid: o for o in pobjs}
        for c in cobjs:
            if c.oid in p and p[c.oid].shape == c.shape and p[c.oid].cells != c.cells:
                moves.setdefault(act, []).append((c.x0 - p[c.oid].x0, c.y0 - p[c.oid].y0))
    mean = {a: tuple(int(round(v)) for v in np.mean(v, axis=0)) for a, v in moves.items()}
    # only objects of a kind that has EVER moved in training get moved: the first
    # version shifted the walls too, which made the floor trivially weak (0.09 on
    # toy_walls). A floor that is easy to beat is protocol trap 3b, not a floor.
    mobile = set()
    for pobjs, act, cobjs, *_ in train:
        p = {o.oid: o for o in pobjs}
        for c in cobjs:
            if c.oid in p and p[c.oid].shape == c.shape and p[c.oid].cells != c.cells:
                mobile.add((c.colour, c.shape))

    def mean_move_text(t):
        pobjs, act, *_ = t
        dx, dy = mean.get(act, (0, 0))
        movers = [o for o in pobjs if (o.colour, o.shape) in mobile]
        if (dx, dy) == (0, 0) or not movers:
            return "none"
        return " | ".join(f"{o.oid} ({o.x0},{o.y0})->({o.x0+dx},{o.y0+dy})" for o in movers)

    def avg(preds, over):
        return float(np.mean([score(p, t)["f1"] for p, t in zip(preds, over)])) if over else 0.0

    # Two views, both reported. "live" (only transitions where something
    # changed) is the v2 convention and guards against always-none collapse.
    # But on a game whose only hard cases are BLOCKED moves -- where nothing
    # changes -- live-only scoring excludes exactly the cases that test the
    # rule, and a mean-move floor scores a perfect 1.0 (measured on all three
    # toy games). "all" includes them: predicting "none" when nothing changed
    # scores 1, moving an object into a wall scores 0.
    repl_all, memo = [], {}
    for i, t in enumerate(items):
        if i >= len(items) - n_test:
            repl_all.append(memo.get(t[1], "none"))
        memo[t[1]] = transactions(t[0], t[2])
    return {"no_change": avg(["none"] * len(live), live),
            "replay": avg(repl, live),
            "mean_move": avg([mean_move_text(t) for t in live], live),
            "no_change_all": avg(["none"] * len(test), test),
            "replay_all": avg(repl_all, test),
            "mean_move_all": avg([mean_move_text(t) for t in test], test),
            "n_live": len(live), "n_test": len(test), "mean_shift": mean}


__all__ = ["OBJFMT_VERSION", "load_transitions", "to_pair", "split", "score", "floors", "N_TEST"]


def strongest_floor(game: str, seed: int, n_test: int = N_TEST) -> dict:
    """The bar: the strongest model-free floor on the SAME cells across both
    connectivities. F24: quoting a run against the floor of its own
    representation produced a false pass when that representation weakened the
    floor. Cell-level F1 is representation-independent, so the bar is not."""
    best = {"changed": 0.0, "all": 0.0, "by_conn": {}}
    for conn8 in (False, True):
        items, _ = load_transitions(game, seed, conn8)
        fl = floors(items, n_test)
        c = max(fl["no_change"], fl["replay"], fl["mean_move"])
        a = max(fl["no_change_all"], fl["replay_all"], fl["mean_move_all"])
        best["by_conn"][8 if conn8 else 4] = {"changed": c, "all": a}
        best["changed"] = max(best["changed"], c)
        best["all"] = max(best["all"], a)
    return best


def event_kind(t) -> str:
    tx = transactions(t[0], t[2])
    if tx == "none":
        return "none"
    return "shape" if ("=" in tx or "gone" in tx) else "move"


def _stratified(pool, n, rng):
    """Round-robin across event kinds so rare ones are fully represented;
    result kept in chronological order."""
    by = {}
    for i, t in enumerate(pool):
        by.setdefault(event_kind(t), []).append(i)
    for v in by.values():
        rng.shuffle(v)
    picked = []
    while len(picked) < n and any(by.values()):
        for k in sorted(by):
            if by[k] and len(picked) < n:
                picked.append(by[k].pop())
    return [pool[i] for i in sorted(picked)]


def load_split(game: str, seed: int, conn8: bool = False, test_seed: int | None = None,
               n_train: int = 360, n_dev: int = 40, n_test: int = N_TEST, sample_seed: int = 0,
               test_n: int | None = None, dev_balance: str | None = None):
    """Train / dev / test for the bounded iteration (locks 1, 5, 9).

    From a long recording: train = n_train transitions sampled stratified by
    event kind from the first 90% of the training playthrough; dev = n_dev more,
    sampled the same way from what is left and REMOVED from training; test =
    n_test sampled stratified from the last 10% of the test playthrough (another
    seed when given). Train is strictly earlier than test when the playthrough
    is the same. With a short (400-step) recording it falls back to the v3
    temporal split so older results remain reproducible.
    """
    items, src = load_transitions(game, seed, conn8)
    rng = random.Random(sample_seed * 7919 + seed)
    if len(items) <= 400:
        train, test = split(items, n_test)
        dev = train[-n_dev:]
        train = train[:-n_dev]
        if test_seed is not None:
            test = split(load_transitions(game, test_seed, conn8)[0], n_test)[1]
        return train, dev, test, src
    cut = int(len(items) * 0.9)
    pool = items[:cut]
    if dev_balance == "type":
        # 2b (2026-08-25): carve dev BEFORE train, round-robin over correction
        # types, so dev can contain every type present in the pool. With dev
        # carved after train, all 96 of m0r0's override cases went into training
        # and no dev could represent the type that dominates its tests (F27).
        # The heuristic used to type the pool is fitted on the whole pool here;
        # the run's heuristic is still fitted on train only.
        from .residual import Heuristic, all_ok_answer, target
        h0 = Heuristic(pool)
        def ctype(t):
            tg = target(t[0], t[2], t[1], h0).strip()
            if tg == all_ok_answer(t[0], t[1], h0).strip():
                return "zero"
            part, _, extra = tg.partition(" + ")
            k = {"override"} if extra else set()
            for tok in (part.split(" | ") if part and part != "none" else []):
                v = tok.split(" ", 1)[1] if " " in tok else ""
                k.add("stop" if v == "stop" else "vector" if v.startswith("->(") else "")
            k.discard("")
            return "+".join(sorted(k)) or "other"
        by = {}
        for t in pool:
            by.setdefault(ctype(t), []).append(t)
        for v in by.values():
            rng.shuffle(v)
        nz = [k for k in sorted(by) if k != "zero"]
        dev = by.get("zero", [])[: n_dev // 2]
        i = 0
        while len(dev) < n_dev and any(by[k] for k in nz):
            k = nz[i % len(nz)]
            if by[k]:
                dev.append(by[k].pop())
            i += 1
        dev_ids = {id(t) for t in dev}
        dev = [t for t in pool if id(t) in dev_ids]
        train = _stratified([t for t in pool if id(t) not in dev_ids], n_train, rng)
        if test_seed is None:
            test = _stratified(items[cut:], n_test, rng)
        elif test_n:
            test = split(load_transitions(game, test_seed, conn8, n=test_n)[0], n_test)[1]
        else:
            items_t, _ = load_transitions(game, test_seed, conn8)
            test = _stratified(items_t[int(len(items_t) * 0.9):], n_test, rng)
        return train, dev, test, src
    train = _stratified(pool, n_train, rng)
    used = {id(t) for t in train}
    rest = [t for t in pool if id(t) not in used]
    if dev_balance == "residual":
        # Lock-1 amendment (2026-08-25, iteration 2): m0r0's dev window held zero
        # cases where the heuristic is wrong, so every epoch scored ~1.0 on dev
        # and selection picked one that had not learned to correct anything.
        # Dev is now ~50% residual-nonzero, judged by the heuristic fitted on
        # the training set (dev stays removed from training, as before).
        from .residual import Heuristic, all_ok_answer, target
        h = Heuristic(train)
        nz = [t for t in rest if target(t[0], t[2], t[1], h).strip() != all_ok_answer(t[0], t[1], h).strip()]
        z = [t for t in rest if id(t) not in {id(x) for x in nz}]
        rng.shuffle(nz); rng.shuffle(z)
        k = min(n_dev // 2, len(nz))
        dev = sorted(nz[:k] + z[:n_dev - k], key=lambda t: id(t))
        dev = [t for t in rest if id(t) in {id(x) for x in dev}]          # chronological
    else:
        dev = _stratified(rest, n_dev, rng)
    if test_seed is None:
        test = _stratified(items[cut:], n_test, rng)
    elif test_n:
        # Diagnostic A: the memo's original random-play window -- the LAST n_test
        # transitions of the short recording, exactly as the memo scored it
        items_t, _ = load_transitions(game, test_seed, conn8, n=test_n)
        test = split(items_t, n_test)[1]
    else:
        items_t, _ = load_transitions(game, test_seed, conn8)
        test = _stratified(items_t[int(len(items_t) * 0.9):], n_test, rng)
    return train, dev, test, src


def strongest_floor_split(game: str, seed: int, test_seed: int | None, **kw) -> dict:
    """Lock 3 bar on the SAMPLED sets: for each connectivity, fit the floors on
    the sampled training set and score them on the sampled test set of the test
    playthrough; take the max. (The raw last-40 window of a 4,000-step recording
    is not the test set and once gave a bar of 1.0 on an all-no-op tail.)"""
    best = {"changed": 0.0, "all": 0.0, "by_conn": {}}
    for conn8 in (False, True):
        train, dev, test, _ = load_split(game, seed, conn8, test_seed=test_seed, **kw)
        fl = floors(train + test, n_test=len(test))
        c = max(fl["no_change"], fl["replay"], fl["mean_move"])
        a = max(fl["no_change_all"], fl["replay_all"], fl["mean_move_all"])
        best["by_conn"][8 if conn8 else 4] = {"changed": c, "all": a}
        best["changed"], best["all"] = max(best["changed"], c), max(best["all"], a)
    return best
