"""Toy games with rules we wrote down (PRD v3 R2, gate G2s).

v2 went straight to an ARC game and could never tell "the method failed" from
"the game is hard". These games exist so that question has an answer. If a model
cannot learn THESE rules into its weights from a few hundred interactions, it
will not learn re86's.

All three produce 64x64 frames with the same 2-ring status border as real ARC
frames (colour 0, with a tick counter so it changes every step, like the real
thing), so the whole v2 pipeline -- crop, encode, split, floors -- runs on them
unchanged. Recordings are written in the probes_*.json format `poc_data.load_pairs`
already reads.

  toy_walls   a 3x3 player moves 3 cells per press; walls stop it
  toy_push    + one 3x3 block the player can push if the space behind is free
  toy_switch  + a lamp that toggles colour when spacebar is pressed ONLY while
              the player touches the switch tile (hidden state: lamp colour)

Rules are deliberately simple and deliberately different in kind: pure motion,
interaction between objects, and a conditional effect.
"""

from __future__ import annotations

import json
import pathlib
import random

import numpy as np

BG, WALL, PLAYER, BLOCK, SWITCH, LAMP_A, LAMP_B = 5, 4, 9, 11, 7, 14, 3
STEP = 3
ACTIONS = ["up", "down", "left", "right", "spacebar"]
VEC = {"up": (0, -STEP), "down": (0, STEP), "left": (-STEP, 0), "right": (STEP, 0)}
INNER = 60  # cropped playfield; frame is 64x64 with a 2-ring border


# The first toy recordings used the full 54x54 arena with uniformly random
# actions: a random walk that size touches a wall about once per 400 steps, so
# the test window held ONE blocked move and the mean-move floor scored 0.975.
# A toy that never exercises its own rule is not a gate. "toy2_*" games keep
# the rules and shrink the arena to ARENA cells with a thick wall frame, and
# the recorder repeats the previous action with probability PERSIST so the
# player actually reaches walls, pushes the block into things, and sits next to
# the switch.
ARENA = 24
PERSIST = 0.6
# toy3_*: same games and arena as toy2, different RECORDING POLICY. toy2's
# persistent random walk parked the player against walls for long runs (dev
# windows 70% no-op, test 27%) and lined it up behind the block once in 319
# training steps -- a push rule with one training example is untrainable, and
# a dev set that does not resemble test selects the wrong checkpoint. toy3
# persists only while the last action changed something, and with SEEK
# probability steps toward the block (or the switch), so every rule event
# occurs dozens of times in training.
SEEK = 0.35


class Toy:
    def __init__(self, kind: str, seed: int):
        self.kind = kind.replace("toy2_", "toy_").replace("toy3_", "toy_").replace("toy4_", "toy_")
        self.small = kind.startswith(("toy2_", "toy3_", "toy4_"))
        self.seek = kind.startswith(("toy3_", "toy4_"))
        self.lo = (INNER - ARENA) // 2 if self.small else STEP          # first playable cell
        self.hi = self.lo + ARENA if self.small else INNER - STEP        # one past the last
        self.rng = random.Random(seed)
        self.t = 0
        self.player = self._spawn()
        self.block = self._spawn(avoid=[self.player]) if self.kind in ("toy_push", "toy_switch") else None
        self.switch = self._spawn(avoid=[self.player, self.block]) if self.kind == "toy_switch" else None
        self.lamp_on = False

    def _spawn(self, avoid=()):
        cells = list(range(self.lo, self.hi - STEP + 1, STEP))
        while True:
            p = (self.rng.choice(cells), self.rng.choice(cells))
            if all(a is None or p != a for a in avoid):
                return p

    def _free(self, p, others):
        x, y = p
        if not (self.lo <= x <= self.hi - STEP and self.lo <= y <= self.hi - STEP):
            return False
        return all(o is None or o != p for o in others)

    def step(self, action: str):
        self.t += 1
        if action == "spacebar":
            if self.kind == "toy_switch":
                px, py = self.player
                sx, sy = self.switch
                if abs(px - sx) + abs(py - sy) == STEP:   # adjacent
                    self.lamp_on = not self.lamp_on
            return
        dx, dy = VEC[action]
        nxt = (self.player[0] + dx, self.player[1] + dy)
        if nxt == self.block:
            behind = (nxt[0] + dx, nxt[1] + dy)
            if self._free(behind, [self.switch]):
                self.block = behind
                self.player = nxt
            return
        if self._free(nxt, [self.switch if self.kind == "toy_switch" else None]):
            self.player = nxt

    def respawn(self):
        """Re-place player and block. A pushed block is stuck against the wall
        forever (Sokoban deadlock), so without this a 4000-step episode holds
        ~9 pushes. Recorded as a 'reset' event and excluded from the dataset,
        as ARC level changes are."""
        self.player = self._spawn(avoid=[self.switch])
        if self.block is not None:
            self.block = self._spawn(avoid=[self.player, self.switch])

    def frame(self) -> np.ndarray:
        # Background everywhere, then a wall RING around the arena. Filling the
        # whole board with wall made wall the majority colour, so perception took
        # the arena itself as an object with a moving hole in it. Background must
        # stay the majority colour for the ring to be the object.
        g = np.full((INNER, INNER), BG, dtype=np.int16)
        g[self.lo - STEP:self.hi + STEP, self.lo - STEP:self.hi + STEP] = WALL
        g[self.lo:self.hi, self.lo:self.hi] = BG
        if self.switch:
            x, y = self.switch
            g[y:y + STEP, x:x + STEP] = SWITCH
            lx, ly = self.hi - 2, self.lo + 1                     # lamp in a fixed corner of the arena
            g[ly:ly + 2, lx:lx + 2] = LAMP_B if self.lamp_on else LAMP_A
        if self.block:
            x, y = self.block
            g[y:y + STEP, x:x + STEP] = BLOCK
        x, y = self.player
        g[y:y + STEP, x:x + STEP] = PLAYER
        # real ARC frames carry a 2-ring status display that ticks every step (F15);
        # reproduce it so the BORDER crop is exercised, not bypassed
        f = np.zeros((64, 64), dtype=np.int16)
        f[2:62, 2:62] = g
        f[0, : self.t % 64] = 1
        return f


def record(kind: str, steps: int, seed: int, out_dir="results/screen") -> pathlib.Path:
    """Same file shape as the ARC recorder, so load_pairs() reads it unchanged."""
    rng = random.Random(seed * 7919 + 1)
    game = Toy(kind, seed)
    points, a, changed = [], rng.choice(ACTIONS), True

    def toward(target):
        px, py = game.player
        tx, ty = target
        if abs(tx - px) >= abs(ty - py) and tx != px:
            return "right" if tx > px else "left"
        return "down" if ty > py else "up"

    for s in range(steps):
        if game.seek and rng.random() < 0.5 and (game.block or game.switch):
            # rule-seeking: push if lined up, press if next to the switch, else approach
            px, py = game.player
            lined = [a for a, (dx, dy) in VEC.items() if game.block and (px + dx, py + dy) == game.block]
            if lined:
                a = lined[0]
            elif game.switch and abs(px - game.switch[0]) + abs(py - game.switch[1]) == STEP:
                a = "spacebar"
            else:
                a = toward(game.block if (game.block and (not game.switch or rng.random() < 0.6)) else game.switch)
        elif game.seek and rng.random() < SEEK and (game.block or game.switch):
            tgt = game.block if (game.block and (not game.switch or rng.random() < 0.7)) else game.switch
            a = toward(tgt)
            if game.switch and tgt == game.switch and abs(game.player[0]-tgt[0]) + abs(game.player[1]-tgt[1]) == STEP:
                a = "spacebar"                                    # adjacent to the switch: press it
        elif not (game.small and changed and rng.random() < PERSIST):
            a = rng.choice(ACTIONS)
        before = game.frame()
        game.step(a)
        changed = bool((before != game.frame()).any())
        points.append({"step": s, "grid": before.tolist(), "executed": {"name": a},
                       "actual_changed": bool((before != game.frame()).any())})
    p = pathlib.Path(out_dir) / f"probes_{kind}_s{seed}_n{steps}.json"
    p.write_text(json.dumps({"type": "probe_record", "game": kind, "seed": seed, "points": points}))
    return p


def _event(before, after, action):
    """noop / move / push / toggle, from the cropped frames alone."""
    if (before == after).all():
        return "noop"
    if action == "spacebar":
        return "toggle"
    changed = int((before != after).sum())
    return "push" if changed > 2 * 9 + 2 else "move"    # two 3x3 objects moved


def record_stratified(kind: str, steps: int = 4000, n_train: int = 360, n_test: int = 40,
                      seed: int = 1, out_dir="results/screen") -> pathlib.Path:
    """Play a long rule-seeking episode, then sample train from the first part and
    test from the last part, stratified so no event type is starved. Train is
    strictly earlier than test. Each point carries its own grid_after."""
    rng = random.Random(seed * 7919 + 1)
    game = Toy(kind, seed)
    trans = []
    a, changed = rng.choice(ACTIONS), True
    for s in range(steps):
        if s and s % 40 == 0:
            game.respawn()
            trans.append({"step": s, "grid": [], "grid_after": [], "executed": {"name": "reset"},
                          "actual_changed": True, "event": "reset"})
            continue
        px, py = game.player
        lined = [ac for ac, (dx, dy) in VEC.items() if game.block and (px + dx, py + dy) == game.block]
        if rng.random() < 0.5 and (game.block or game.switch):
            if lined:
                a = lined[0]
            elif game.switch and abs(px - game.switch[0]) + abs(py - game.switch[1]) == STEP:
                a = "spacebar"
            else:
                tgt = game.block if (game.block and (not game.switch or rng.random() < 0.6)) else game.switch
                tx, ty = tgt
                a = ("right" if tx > px else "left") if abs(tx - px) >= abs(ty - py) and tx != px else ("down" if ty > py else "up")
        elif not (changed and rng.random() < PERSIST):
            a = rng.choice(ACTIONS)
        before = game.frame()
        game.step(a)
        after = game.frame()
        changed = bool((before != after).any())
        trans.append({"step": s, "grid": before.tolist(), "grid_after": after.tolist(),
                      "executed": {"name": a}, "actual_changed": changed,
                      "event": _event(before[2:62, 2:62], after[2:62, 2:62], a)})

    counts = {}
    for t in trans:
        counts[t["event"]] = counts.get(t["event"], 0) + 1
    print(f"  {kind} s{seed}: raw episode events {counts}")

    def sample(pool, n):
        by = {}
        for t in pool:
            if t["event"] != "reset":
                by.setdefault(t["event"], []).append(t)
        # round-robin across event types so rare ones are fully represented
        picked, order = [], sorted(by)
        while len(picked) < n and any(by.values()):
            for k in order:
                if by[k] and len(picked) < n:
                    picked.append(by[k].pop(rng.randrange(len(by[k]))))
        return sorted(picked, key=lambda t: t["step"])

    cut = int(steps * 0.85)
    points = sample(trans[:cut], n_train) + sample(trans[cut:], n_test)
    p = pathlib.Path(out_dir) / f"probes_{kind}_s{seed}_n{n_train + n_test}.json"
    p.write_text(json.dumps({"type": "probe_record", "game": kind, "seed": seed, "points": points,
                             "stratified": True, "episode_steps": steps}))
    return p


if __name__ == "__main__":
    import sys
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    kinds = sys.argv[2].split(",") if len(sys.argv) > 2 else ("toy3_walls", "toy3_push", "toy3_switch")
    for kind in kinds:
        for seed in (1, 2, 3):
            print(record_stratified(kind, seed=seed) if kind.startswith("toy4_") else record(kind, steps, seed))
