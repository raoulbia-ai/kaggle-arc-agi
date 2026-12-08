"""Property test: the encoding must be EXACTLY invertible on real frames.

Gate for the whole test-time-training design. If a delta does not reconstruct
the next frame bit-for-bit, then every prediction score computed downstream is
measuring the encoding's lossiness rather than the model's, and nothing built on
top of it means anything.

Runs over every recorded episode on disk. No model, no GPU.

Usage: uv run python scripts/verify_encoding.py
"""

import glob
import json
import sys

import numpy as np

sys.path.insert(0, "src")

from arc_action_economy.encoding import (
    ENCODING_VERSION,
    apply_delta,
    decode_grid,
    encode_action,
    encode_delta,
    encode_grid,
)

files = sorted(glob.glob("results/screen/probes_*.json") + glob.glob("results/probes_*.json"))
if not files:
    sys.exit("no recorded episodes found under results/")

n_frames = n_trans = 0
state_toks: list[int] = []
delta_toks: list[int] = []
failures: list[str] = []

for path in files:
    pts = json.loads(open(path).read())["points"]
    for i, pt in enumerate(pts):
        g = np.asarray(pt["grid"])
        enc = encode_grid(g)
        state_toks.append(len(enc) // 4)  # ~4 chars/token, order-of-magnitude only
        n_frames += 1
        if not np.array_equal(decode_grid(enc), g):
            failures.append(f"{path}[{i}]: grid round-trip differs")

        if i + 1 < len(pts):
            nxt = np.asarray(pts[i + 1]["grid"])
            if nxt.shape != g.shape:
                continue  # level change resizes the board; not a transition
            d = encode_delta(g, nxt)
            delta_toks.append(len(d) // 4)
            n_trans += 1
            if not np.array_equal(apply_delta(g, d), nxt):
                failures.append(f"{path}[{i}]: delta does not reconstruct next frame")

        try:
            encode_action(pt["executed"])
        except Exception as e:  # noqa: BLE001 - surface any action we cannot encode
            failures.append(f"{path}[{i}]: action encode failed: {e}")

print(f"encoding {ENCODING_VERSION}")
print(f"  episodes      {len(files)}")
print(f"  frames        {n_frames}  (grid round-trip)")
print(f"  transitions   {n_trans}  (delta reconstruction)")
if state_toks:
    print(f"  state tokens  mean {np.mean(state_toks):.0f}  max {max(state_toks)}  "
          f"(vs 4096 raw)")
if delta_toks:
    print(f"  delta tokens  mean {np.mean(delta_toks):.0f}  max {max(delta_toks)}  "
          f"median {int(np.median(delta_toks))}")

if failures:
    print(f"\nFAILED: {len(failures)} problems")
    for f in failures[:10]:
        print("  " + f)
    sys.exit(1)
print("\nOK - encoding is exactly invertible on every recorded frame")
