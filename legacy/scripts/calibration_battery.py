"""Per-rung noise floor for K-sample dispersion (F4).

Observed disagreement = noise floor + excess (epistemic). This measures the
floor: the same prediction channel, same output schema, same K sampling —
but on items where the answer is GIVEN in the prompt, so a settled model has
nothing to be uncertain about. Residual dispersion is therefore sampling
noise, not confusion.

H2's mechanism variable is observed − floor, per rung.

Usage: uv run python scripts/calibration_battery.py [model] [K]
Writes results/calibration_<model>_k<K>.json
"""

import json
import pathlib
import sys
import time

sys.path.insert(0, "src")

import numpy as np

from arc_action_economy.ollama_native import OllamaNativeClient
from arc_action_economy.rendering import grid_to_png_b64
from arc_action_economy.selector import CandidatePrediction, extract_json_predictions

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemma3:12b"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
TEMPERATURE = 0.9  # must match the selector's sampling temperature

PROMPT = """You are studying a grid puzzle game. The image shows the current board.

THE RULES OF THIS GAME ARE FULLY KNOWN AND STATED BELOW. Apply them literally.
{rules}

For EACH candidate action, state its effect on the board:
{candidates}

Reply with ONLY a JSON object mapping each candidate id to a prediction:
{{"predictions": {{"<id>": {{"board_will_change": true|false, "change_region": [x0,y0,x1,y1]|null, "change_description": "<one short sentence>"}}, ...}}}}"""


def make_items(rng: np.random.Generator) -> list[dict]:
    """Items whose answers are dictated by the stated rules."""
    items = []

    # 1. Single block, rules name exactly which actions do what.
    g = np.zeros((64, 64), dtype=int)
    g[20:30, 20:30] = 3
    items.append({
        "name": "block_shift",
        "grid": g,
        "rules": (
            "- 'up' shifts the green block up by exactly one row. The cells that change "
            "are within rows 19-30, columns 20-29.\n"
            "- 'left' is disabled in this game and never changes anything.\n"
            "- 'spacebar' is disabled in this game and never changes anything."
        ),
        "candidates": {"a0": {"name": "up"}, "a1": {"name": "left"}, "a2": {"name": "spacebar"}},
        "expected": {"a0": True, "a1": False, "a2": False},
    })

    # 2. Empty board — nothing can change under any action.
    items.append({
        "name": "empty_board",
        "grid": np.zeros((64, 64), dtype=int),
        "rules": (
            "- The board is empty. Every action is disabled in this game and none of them "
            "changes anything."
        ),
        "candidates": {"a0": {"name": "up"}, "a1": {"name": "down"}, "a2": {"name": "click", "x": 10, "y": 10}},
        "expected": {"a0": False, "a1": False, "a2": False},
    })

    # 3. Busy board, one action recolours a stated region.
    g = rng.integers(0, 6, (64, 64))
    items.append({
        "name": "busy_recolour",
        "grid": g,
        "rules": (
            "- 'click' at (10,10) recolours the 8x8 square whose corners are (8,8) and (15,15). "
            "Those are the only cells that change.\n"
            "- 'down' is disabled in this game and never changes anything."
        ),
        "candidates": {"a0": {"name": "click", "x": 10, "y": 10}, "a1": {"name": "down"}},
        "expected": {"a0": True, "a1": False},
    })

    return items


def main() -> None:
    client = OllamaNativeClient(think=False)
    rng = np.random.default_rng(0)
    items = make_items(rng)

    per_item, all_disagreements, correct, total = [], [], 0, 0
    t0 = time.monotonic()

    for item in items:
        cand_lines = "\n".join(f"  {cid}: {json.dumps(spec)}" for cid, spec in item["candidates"].items())
        content = [
            {"type": "text", "text": PROMPT.format(rules=item["rules"], candidates=cand_lines)},
            {"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{grid_to_png_b64(item['grid'])}"}},
        ]
        samples = {cid: CandidatePrediction([], []) for cid in item["candidates"]}
        for _ in range(K):
            resp = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": content}],
                max_tokens=500, temperature=TEMPERATURE,
            )
            obj = extract_json_predictions(resp.choices[0].message.content or "")
            if not obj:
                continue
            for cid in item["candidates"]:
                pred = obj.get(cid)
                if isinstance(pred, dict):
                    samples[cid].will_change.append(bool(pred.get("board_will_change")))
                    region = pred.get("change_region")
                    samples[cid].regions.append(
                        [int(v) for v in region]
                        if isinstance(region, (list, tuple)) and len(region) == 4 else None
                    )

        scores = {}
        for cid, cp in samples.items():
            d = cp.disagreement()
            scores[cid] = round(d, 3)
            all_disagreements.append(d)
            # comprehension check: did the majority vote match the stated rule?
            if cp.will_change:
                majority = sum(cp.will_change) > len(cp.will_change) / 2
                correct += int(majority == item["expected"][cid])
                total += 1
        per_item.append({"item": item["name"], "disagreement": scores,
                         "votes": {c: samples[c].will_change for c in samples}})
        print(f"{item['name']}: {scores}")

    floor = float(np.mean(all_disagreements)) if all_disagreements else None
    record = {
        "model": MODEL, "k": K, "temperature": TEMPERATURE,
        "noise_floor": round(floor, 4) if floor is not None else None,
        "rule_comprehension": round(correct / total, 3) if total else None,
        "n_candidates": total,
        "seconds": round(time.monotonic() - t0, 1),
        "per_item": per_item,
    }
    out = pathlib.Path("results")
    out.mkdir(exist_ok=True)
    (out / f"calibration_{MODEL.replace(':', '-')}_k{K}.json").write_text(json.dumps(record, indent=1))

    print(f"\nNOISE FLOOR ({MODEL}, K={K}): {record['noise_floor']}")
    print(f"rule comprehension: {record['rule_comprehension']} (n={total}) — "
          f"low value means the floor is contaminated by not understanding the prompt")


if __name__ == "__main__":
    main()
