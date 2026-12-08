"""K-sample disagreement action selector (Track 1 exploration policy).

For each candidate action, sample K predictions of its effect from the model
(one batched call per sample: predictions for ALL candidates at once, at
temperature > 0). Disagreement across the K samples per action proxies
expected information gain; act where the model is least certain of its own
prediction (PRD §5.2b).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from .baseline_agent import extract_json
from .rendering import grid_to_png_b64

# Output format matters far more than model size here. The keyed-object format
# below makes the model emit one pretty-printed JSON object PER CANDIDATE:
# measured on the 27B with 8 candidates, 470 completion tokens/sample and 209 s
# per decision, with 1 of 3 samples truncated at the token cap. The compact
# format asks for parallel arrays instead: 61 tokens/sample, 19 s, 0 truncated
# - an 11x speedup and the truncation disappears, because the content is
# identical and only the punctuation is gone. Decode on this box is
# memory-bandwidth-bound, so wall-clock is ~linear in tokens emitted.
COMPACT_PROMPT = """You are studying an unknown grid puzzle game. The image shows the current board.
{memory}
Recent transitions (JSON): {transitions}

For EACH of these {n} candidate actions, IN ORDER, predict its effect on the board:
{candidates}

Reply with ONLY this JSON object, arrays in the same order as the candidates:
{{"c": [<true if the board will change, false if not, one per candidate>]{region_field}}}
Be terse. Do not explain. Output the JSON object and nothing else."""

# Bounding boxes triple the cost (19 s vs 5.8 s per decision at 8 candidates):
# 3x the tokens, and decode here is bandwidth-bound. They feed only the
# SPATIAL half of the dispersion score - the categorical half comes from `c`
# alone. Kept switchable so one cheap rung can still record them and show
# whether the model ever populates them at all.
REGION_FIELD = (',\n  "r": [<[x0,y0,x1,y1] bounding box of the change, or null, one per candidate>]')

PREDICT_PROMPT = """You are studying an unknown grid puzzle game. The image shows the current board.
{memory}
Recent transitions (JSON): {transitions}

For EACH candidate action below, predict its effect on the board:
{candidates}

Reply with ONLY a JSON object mapping each candidate id to a prediction:
{{"predictions": {{"<id>": {{"board_will_change": true|false, "change_region": [x0,y0,x1,y1]|null, "change_description": "<one short sentence>"}}, ...}}}}
Be terse. Do not explain your reasoning. Output the JSON object and nothing else."""


@dataclass
class CandidatePrediction:
    will_change: list[bool]
    regions: list[list[int] | None]

    def disagreement(self) -> float:
        """0..1+: categorical variance on will_change + mean pairwise region non-overlap."""
        n = len(self.will_change)
        if n < 2:
            return 0.0
        p = sum(self.will_change) / n
        cat = 4 * p * (1 - p)  # 0 when unanimous, 1 at 50/50
        boxes = [r for r in self.regions if r]
        spatial = 0.0
        if len(boxes) >= 2:
            pairs, total = 0, 0.0
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    total += 1.0 - _bbox_iou(boxes[i], boxes[j])
                    pairs += 1
            spatial = total / pairs if pairs else 0.0
        return cat + 0.5 * spatial


def _bbox_iou(a: list[int], b: list[int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0 + 1) * max(0, iy1 - iy0 + 1)
    area_a = (ax1 - ax0 + 1) * (ay1 - ay0 + 1)
    area_b = (bx1 - bx0 + 1) * (by1 - by0 + 1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class DisagreementSelector:
    """Pick the candidate action whose K sampled predictions disagree most."""

    def __init__(self, client, model: str, k: int = 3, temperature: float = 0.9,
                 max_tokens: int = 500, image_scale: int = 8, batched: bool = True,
                 structured: bool = True, compact: bool = True,
                 regions: bool = True):
        self.client = client
        self.model = model
        self.k = k
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.image_scale = image_scale
        self.batched = batched
        self.structured = structured
        self.compact = compact
        self.regions = regions
        self.stats: list[dict] = []

    def select(self, grid, candidates: list[dict], memory: str = "",
               transitions: list[dict] | None = None) -> tuple[dict, dict]:
        """candidates: action specs [{'name':'up'}, {'name':'click','x':..,'y':..}, ...]
        Returns (chosen_spec, info) where info has per-candidate disagreement."""
        ids = {f"a{i}": spec for i, spec in enumerate(candidates)}
        cand_lines = "\n".join(f'  {cid}: {json.dumps(spec)}' for cid, spec in ids.items())
        tmpl = COMPACT_PROMPT if self.compact else PREDICT_PROMPT
        prompt_kw = dict(
            memory=f"Notes so far:\n{memory}" if memory else "",
            transitions=json.dumps((transitions or [])[-4:]),
            candidates=cand_lines,
        )
        if self.compact:
            prompt_kw["n"] = len(ids)
            prompt_kw["region_field"] = REGION_FIELD if self.regions else ""
        content = [
            {"type": "text", "text": tmpl.format(**prompt_kw)},
            {"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{grid_to_png_b64(grid, self.image_scale)}"}},
        ]

        samples: dict[str, CandidatePrediction] = {
            cid: CandidatePrediction([], []) for cid in ids
        }
        t0 = time.monotonic()
        calls = 0
        parse_failures = 0
        prompt_tokens = completion_tokens = 0

        # Prefer one batched request returning K samples (vLLM `n=K`): the
        # prompt is processed once instead of K times. Measured 3.2x faster
        # than K serial calls. Backends without `n` (ollama) return a single
        # choice, and we fall back to looping.
        # Structured decoding (vLLM): constrain output to the exact schema so a
        # verbose or truncated answer cannot become an unparseable sample.
        # Dropped samples silently DEFLATE measured disagreement, which is the
        # H2 mechanism variable — a 9B rung lost 31/48 samples this way and its
        # dispersion looked 6x lower than a 2B rung purely as an artefact.
        extra = {}
        n_c = len(ids)
        if self.structured and self.compact:
            box = {"anyOf": [
                {"type": "array", "items": {"type": "integer"},
                 "minItems": 4, "maxItems": 4},
                {"type": "null"}]}
            extra = {"response_format": {"type": "json_schema", "json_schema": {
                "name": "predictions", "strict": True,
                "schema": {
                    "type": "object",
                    "properties": dict(
                        {"c": {"type": "array", "items": {"type": "boolean"},
                               "minItems": n_c, "maxItems": n_c}},
                        **({"r": {"type": "array", "items": box,
                                  "minItems": n_c, "maxItems": n_c}}
                           if self.regions else {})),
                    "required": ["c", "r"] if self.regions else ["c"],
                    "additionalProperties": False}}}}
        elif self.structured:
            pred = {
                "type": "object",
                "properties": {
                    "board_will_change": {"type": "boolean"},
                    "change_region": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "integer"},
                             "minItems": 4, "maxItems": 4},
                            {"type": "null"},
                        ]
                    },
                },
                "required": ["board_will_change", "change_region"],
                "additionalProperties": False,
            }
            extra = {"response_format": {"type": "json_schema", "json_schema": {
                "name": "predictions", "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"predictions": {
                        "type": "object",
                        "properties": {cid: pred for cid in ids},
                        "required": list(ids),
                        "additionalProperties": False}},
                    "required": ["predictions"],
                    "additionalProperties": False}}}}

        texts: list[str] = []
        if self.batched:
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": content}],
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    n=self.k,
                    **extra,
                )
                calls += 1
                if getattr(resp, "usage", None):
                    prompt_tokens += resp.usage.prompt_tokens or 0
                    completion_tokens += resp.usage.completion_tokens or 0
                texts = [c.message.content or "" for c in resp.choices]
            except Exception:
                texts = []
            if len(texts) < self.k:
                texts = []  # backend ignored n -> use the serial path

        for i in range(self.k if not texts else 0):
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": content}],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                **extra,
            )
            calls += 1
            if getattr(resp, "usage", None):
                prompt_tokens += resp.usage.prompt_tokens or 0
                completion_tokens += resp.usage.completion_tokens or 0
            texts.append(resp.choices[0].message.content or "")

        for text in texts:
            obj = (extract_compact(text, list(ids)) if self.compact
                   else extract_json_predictions(text))
            if not obj:
                # A dropped sample silently lowers measured disagreement —
                # track it so contamination of the mechanism variable is
                # visible rather than invisible.
                parse_failures += 1
                continue
            for cid in ids:
                pred = obj.get(cid)
                if isinstance(pred, dict):
                    samples[cid].will_change.append(bool(pred.get("board_will_change")))
                    region = pred.get("change_region")
                    samples[cid].regions.append(
                        [int(v) for v in region]
                        if isinstance(region, (list, tuple)) and len(region) == 4
                        else None
                    )

        scores = {cid: samples[cid].disagreement() for cid in ids}
        best = max(scores, key=scores.get) if scores else next(iter(ids))
        info = {
            "scores": {json.dumps(ids[c]): round(s, 3) for c, s in scores.items()},
            "samples": {
                json.dumps(ids[c]): {
                    "will_change": samples[c].will_change,
                    "regions": samples[c].regions,
                }
                for c in ids
            },
            "chosen": ids[best],
            "k": self.k,
            "calls": calls,
            "parse_failures": parse_failures,
            # Token accounting per decision: without it, a slowdown cannot be
            # attributed to prompt growth vs generation length vs serving
            # overhead — which cost us a day of guesswork (F5/F6).
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "seconds": round(time.monotonic() - t0, 1),
        }
        self.stats.append(info)
        return ids[best], info


def extract_compact(text: str, ids: list[str]) -> dict | None:
    """Parse {"c":[bools], "r":[boxes]} back into the per-candidate shape.

    Length is checked against the candidate list: a short array means the model
    silently dropped candidates, which would otherwise show up as artificially
    low disagreement on the missing ones (the F8/F9 contamination mode)."""
    obj = _first_json_object(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("c"), list):
        return None
    changed, regions = obj["c"], obj.get("r") or [None] * len(ids)
    if len(changed) != len(ids):
        return None
    out = {}
    for i, cid in enumerate(ids):
        reg = regions[i] if i < len(regions) else None
        out[cid] = {
            "board_will_change": bool(changed[i]),
            "change_region": (list(reg) if isinstance(reg, (list, tuple))
                              and len(reg) == 4 else None),
        }
    return out


def _first_json_object(text: str):
    for m in re.finditer(r"\{", text):
        depth = 0
        for i in range(m.start(), len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[m.start():i + 1])
                    except json.JSONDecodeError:
                        break
    return None


def extract_json_predictions(text: str) -> dict | None:
    """Extract the 'predictions' map from a model response."""
    import re

    for m in re.finditer(r"\{", text):
        depth = 0
        for i in range(m.start(), len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[m.start() : i + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict):
                        if "predictions" in obj and isinstance(obj["predictions"], dict):
                            return obj["predictions"]
                        if all(k.startswith("a") for k in obj) and obj:
                            return obj
                    break
    return None
