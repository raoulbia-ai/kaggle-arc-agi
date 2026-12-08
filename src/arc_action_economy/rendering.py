"""Grid → PNG rendering, matching the Reki/forge convention:
16-color ARC palette, nearest-neighbor upscale, optional step label."""

import base64
import io

import numpy as np
from PIL import Image, ImageDraw

# Standard ARC 16-color palette (index = cell value 0-15).
ARC_PALETTE = [
    (0, 0, 0), (0, 116, 217), (255, 65, 54), (46, 204, 64),
    (255, 220, 0), (170, 170, 170), (240, 18, 190), (255, 133, 27),
    (127, 219, 255), (135, 12, 37), (87, 60, 233), (255, 255, 255),
    (85, 107, 47), (139, 69, 19), (72, 61, 139), (47, 79, 79),
]


def grid_to_png_b64(grid: list[list[int]], scale: int = 8, label: str | None = None) -> str:
    """Render an integer grid as a base64 PNG, upscaled by `scale`."""
    arr = np.asarray(grid, dtype=np.uint8)
    rgb = np.zeros((*arr.shape, 3), dtype=np.uint8)
    for v in np.unique(arr):
        rgb[arr == v] = ARC_PALETTE[int(v) % 16]
    img = Image.fromarray(rgb).resize(
        (arr.shape[1] * scale, arr.shape[0] * scale), Image.NEAREST
    )
    if label:
        ImageDraw.Draw(img).text((4, 4), label, fill=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def grid_to_ascii(grid: list[list[int]]) -> str:
    """Raw integer grid as compact text rows (hex digits)."""
    return "\n".join("".join(f"{v:x}" for v in row) for row in grid)
