"""Frame dumps for the goal probe: PNGs of the boards around a level-up, plus first frames."""
from __future__ import annotations
import json, pathlib
import numpy as np
from PIL import Image

# ARC-AGI-3 palette (16 colours) -- approximate but distinct
PAL = {0: (0, 0, 0), 1: (0, 116, 217), 2: (255, 65, 54), 3: (46, 204, 64), 4: (255, 220, 0), 5: (170, 170, 170),
       6: (240, 18, 190), 7: (255, 133, 27), 8: (127, 219, 255), 9: (135, 12, 37), 10: (60, 60, 60), 11: (255, 255, 255),
       12: (120, 80, 200), 13: (200, 100, 50), 14: (80, 200, 200), 15: (230, 230, 150)}


def to_png(grid, path, scale: int = 6):
    g = np.asarray(grid); h, w = g.shape
    img = np.zeros((h, w, 3), np.uint8)
    for v, rgb in PAL.items():
        img[g == v] = rgb
    Image.fromarray(img).resize((w * scale, h * scale), Image.NEAREST).save(path)


def grid_of(frame):
    return np.asarray(frame.frame[-1])


def dump_levelup(game: str, frames, action, step: int, root: str):
    d = pathlib.Path(root) / game; d.mkdir(parents=True, exist_ok=True)
    k = frames[-1].levels_completed
    for i, f in enumerate(frames):
        to_png(grid_of(f), d / f"level{k}_step{step}_t{i - len(frames) + 1:+d}.png")
    (d / f"level{k}_step{step}.json").write_text(json.dumps({"action": str(action), "step": step, "levels": k}))
    print(f"[dump] {game}: level {k} at step {step} ({len(frames)} frames) -> {d}", flush=True)


def dump_first_frames(root: str):
    """First frame of every public game (for the goal-type naming probe)."""
    import arc_agi
    from arc_agi import Arcade, OperationMode
    arc = Arcade(operation_mode=OperationMode.OFFLINE)
    d = pathlib.Path(root) / "first"; d.mkdir(parents=True, exist_ok=True)
    for g in arc.get_environments():
        gid = g.game_id if hasattr(g, "game_id") else str(g)
        try:
            env = arc.make(gid); f = env.reset(); to_png(grid_of(f), d / f"{gid[:4]}.png", scale=8)
            print(f"[first] {gid[:4]} ok", flush=True)
        except Exception as e:                                   # noqa: BLE001
            print(f"[first] {gid[:4]} failed: {type(e).__name__}: {e}", flush=True)
