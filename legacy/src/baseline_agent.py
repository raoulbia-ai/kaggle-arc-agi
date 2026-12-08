"""Reki-style reflection baseline agent (D2), ported to run against the
official offline engine directly, with any OpenAI-compatible backend
(ollama, vLLM). See docs/reki-baseline-notes.md for provenance.

Core loop (faithful to Reki's scored configuration):
  - state to model: rendered PNG images of the last N frames (no ASCII)
  - JSON output {board_change_assessment, plan_summary, actions:[...]}
  - plan queue capped at 4 actions, invalidated on level change/reflection
  - reflection memory every 10 transitions (structured Markdown, <=1800 chars)
  - exact-state ineffective-action masking (changed_pixels==0 & no level delta)

Not ported in v0 (flags reserved): structural dead-signature classes,
numpy saliency click fallback.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from arcengine.enums import GameAction

from .metrics import direction_metrics, mean_or_none
from .rendering import grid_to_png_b64

log = logging.getLogger("baseline")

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

ACTION_PROMPT = """You are playing an unknown grid puzzle game. You see the last {n} frames as images (chronological, last = current; red STEP labels are annotations, not game UI).

Legal actions now: {legal}.
Action JSON formats: {{"name":"up"}} {{"name":"down"}} {{"name":"left"}} {{"name":"right"}} {{"name":"spacebar"}} {{"name":"click","x":<0-63>,"y":<0-63>}}
{ineffective}
{memory}
Recent transitions (JSON): {transitions}

Figure out the rules and goal from evidence. Prefer purposeful new states; a repeated state is not progress. Use one exploratory action if uncertain.

Reply with ONLY a JSON object:
{{"board_change_assessment":"...","plan_summary":"...","actions":[{{"name":"..."}}]}}
(1 to {max_plan} actions.)"""

# Prediction-probe addendum (Track 1 instrument, PRD §5.2b): elicit a
# prediction of the first action's effect + the currently-believed goal.
PROBE_ADDENDUM = """
Also include a "prediction" for the FIRST action in your list and your current goal belief:
"prediction":{{"board_will_change":true|false,"change_region":[x0,y0,x1,y1]|null,"change_description":"..."}},
"believed_goal":"..."
change_region is the bounding box (grid coords, inclusive) of cells you expect to change; null if none."""

REFLECTION_PROMPT = """You are maintaining a compact memory for an agent playing an unknown grid game. Previous memory:
{memory}

Last {k} transitions: {transitions}
Current level: {level}

Rewrite the memory (max 1800 chars) with exactly these headings:
# Agent Memory
## Rules
## Goal
## Progress
## Avoid
Keep only evidence-supported conclusions. Correct stale beliefs. Distinguish confirmed rules from hypotheses and state a concrete next goal. Reply with ONLY the markdown document."""


def _frame_hash(grid: list[list[int]], border: int = 3) -> str:
    arr = np.asarray(grid)
    trimmed = arr[border:-border, border:-border] if min(arr.shape) > 2 * border else arr
    return hashlib.sha1(trimmed.tobytes()).hexdigest()


def _changed_pixels(a: list[list[int]], b: list[list[int]], border: int = 3) -> int:
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape:
        return int(x.size)
    if min(x.shape) > 2 * border:
        x, y = x[border:-border, border:-border], y[border:-border, border:-border]
    return int((x != y).sum())


def extract_json(text: str) -> dict | None:
    """Largest decodable JSON object containing an 'actions'/'action' key."""
    candidates = []
    for m in re.finditer(r"\{", text):
        depth = 0
        for i in range(m.start(), len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[m.start() : i + 1])
                    break
    for c in sorted(candidates, key=len, reverse=True):
        try:
            obj = json.loads(c)
            if isinstance(obj, dict) and ("actions" in obj or "action" in obj):
                return obj
        except json.JSONDecodeError:
            continue
    return None


@dataclass
class Budget:
    """Budget accountant seed (PRD: real actions, tokens, wall-clock)."""

    real_actions: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_seconds: float = 0.0
    started_at: float = field(default_factory=time.monotonic)

    def as_dict(self) -> dict[str, Any]:
        return {
            "real_actions": self.real_actions,
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "llm_seconds": round(self.llm_seconds, 1),
            "wall_seconds": round(time.monotonic() - self.started_at, 1),
        }


class RekiStyleAgent:
    CONTEXT_FRAMES = 4
    MAX_PLAN = 4
    REFLECTION_INTERVAL = 10
    IMAGE_SCALE = 8
    MAX_MEMORY_CHARS = 1800

    def __init__(
        self,
        client,
        model: str,
        seed: int = 0,
        trace_path: str | None = None,
        max_action_tokens: int = 1024,
        probe: bool = False,
    ):
        self.client = client
        self.model = model
        self.rng = random.Random(seed)
        self.trace_path = trace_path
        self.max_action_tokens = max_action_tokens
        self.probe = probe
        self.probe_records: list[dict] = []
        self._pending_prediction: dict | None = None
        self.budget = Budget()

        self.frames: list[Any] = []          # FrameDataRaw history
        self.grids: list[list[list[int]]] = []
        self.pending: list[dict] = []
        self.memory = ""
        self.transitions: list[dict] = []
        self.failed_state_actions: dict[str, set[str]] = {}
        self.last_level = 0
        self.action_counter = 0
        self.last_action_spec: dict | None = None

    # ---------- LLM ----------

    def _chat(self, messages: list[dict], max_tokens: int = 1024) -> str:
        t0 = time.monotonic()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.2,
        )
        self.budget.llm_calls += 1
        self.budget.llm_seconds += time.monotonic() - t0
        if resp.usage:
            self.budget.prompt_tokens += resp.usage.prompt_tokens or 0
            self.budget.completion_tokens += resp.usage.completion_tokens or 0
        text = resp.choices[0].message.content or ""
        if self.trace_path:
            with open(self.trace_path, "a") as f:
                f.write(json.dumps({"t": time.time(), "response": text[:2000]}) + "\n")
        return text

    # ---------- bookkeeping ----------

    def _current_grid(self, frame):
        # frame.frame is a list of animation grids (ndarrays); last = settled state.
        return np.asarray(frame.frame[-1])

    def observe(self, frame) -> None:
        grid = self._current_grid(frame)
        if self.grids and self.last_action_spec is not None:
            changed = _changed_pixels(self.grids[-1], grid)
            level_delta = frame.levels_completed - self.last_level
            key = self._failure_key(self.last_action_spec)
            if self._pending_prediction is not None:
                self._score_prediction(self._pending_prediction, grid, changed)
                self._pending_prediction = None
            if changed == 0 and level_delta == 0:
                self.failed_state_actions.setdefault(_frame_hash(self.grids[-1]), set()).add(key)
            self.transitions.append(
                {
                    "action": key,
                    "changed_pixels": changed,
                    "levels_delta": level_delta,
                    "repeated_state": _frame_hash(grid) in {_frame_hash(g) for g in self.grids[-8:]},
                }
            )
        if frame.levels_completed != self.last_level:
            self.pending.clear()
            self.failed_state_actions.clear()
            self.last_level = frame.levels_completed
        self.frames.append(frame)
        self.grids.append(grid)

    def _score_prediction(self, pred: dict, new_grid, changed: int) -> None:
        """Score a probe prediction against the observed transition.

        Metrics: change-direction correctness (predicted board_will_change vs
        observed), and region IoU between predicted change bbox and actual
        changed-cell bbox (border-trimmed diff, same as _changed_pixels).
        """
        actual_changed = changed > 0
        predicted_changed = bool(pred.get("board_will_change"))
        iou = None
        if actual_changed and self.grids:
            prev, cur = np.asarray(self.grids[-1]), np.asarray(new_grid)
            if prev.shape == cur.shape:
                ys, xs = np.nonzero(prev != cur)
                if len(xs):
                    ax0, ay0, ax1, ay1 = xs.min(), ys.min(), xs.max(), ys.max()
                    region = pred.get("change_region")
                    if isinstance(region, (list, tuple)) and len(region) == 4:
                        try:
                            px0, py0, px1, py1 = (int(v) for v in region)
                            ix0, iy0 = max(ax0, px0), max(ay0, py0)
                            ix1, iy1 = min(ax1, px1), min(ay1, py1)
                            inter = max(0, ix1 - ix0 + 1) * max(0, iy1 - iy0 + 1)
                            union = (
                                (ax1 - ax0 + 1) * (ay1 - ay0 + 1)
                                + (px1 - px0 + 1) * (py1 - py0 + 1)
                                - inter
                            )
                            iou = inter / union if union else 0.0
                        except (TypeError, ValueError):
                            iou = 0.0
                    else:
                        iou = 0.0
        rec = {
            "step": self.action_counter,
            "predicted_changed": predicted_changed,
            "actual_changed": actual_changed,
            "direction_correct": predicted_changed == actual_changed,
            "region_iou": iou,
            "believed_goal": pred.get("believed_goal"),
        }
        self.probe_records.append(rec)
        if self.trace_path:
            with open(self.trace_path, "a") as f:
                f.write(json.dumps({"probe": rec}) + "\n")

    def probe_summary(self) -> dict:
        summary = direction_metrics(
            [(r["predicted_changed"], r["actual_changed"]) for r in self.probe_records]
        )
        summary["mean_region_iou"] = mean_or_none(
            [r["region_iou"] for r in self.probe_records]
        )
        return summary

    @staticmethod
    def _failure_key(spec: dict) -> str:
        if spec["name"] == "click":
            return f"click@{spec.get('x')},{spec.get('y')}"
        return spec["name"]

    def _legal_semantic(self, frame) -> list[str]:
        names = []
        for a in frame.available_actions:
            ga = a if isinstance(a, GameAction) else GameAction.from_id(int(a))
            if ga != GameAction.RESET:
                names.append(ACTION_TO_SEMANTIC[ga])
        return names or ["up"]

    # ---------- reflection ----------

    def _maybe_reflect(self) -> None:
        if len(self.transitions) and len(self.transitions) % self.REFLECTION_INTERVAL == 0:
            text = self._chat(
                [{"role": "user", "content": REFLECTION_PROMPT.format(
                    memory=self.memory or "(none)",
                    k=self.REFLECTION_INTERVAL,
                    transitions=json.dumps(self.transitions[-self.REFLECTION_INTERVAL:]),
                    level=self.last_level,
                )}],
                max_tokens=2048,
            )
            self.memory = text.strip()[: self.MAX_MEMORY_CHARS]
            self.pending.clear()  # reflection may revise the goal

    # ---------- action selection ----------

    def choose(self, frame) -> tuple[GameAction, dict | None]:
        self.observe(frame)
        self._maybe_reflect()

        if self.pending:
            spec = self.pending.pop(0)
            if self._usable(spec, frame):
                return self._to_game_action(spec)
            self.pending.clear()

        legal = self._legal_semantic(frame)
        state_hash = _frame_hash(self.grids[-1])
        ineffective = sorted(self.failed_state_actions.get(state_hash, set()))

        prompt_text = ACTION_PROMPT.format(
            n=min(len(self.grids), self.CONTEXT_FRAMES),
            legal=", ".join(legal),
            ineffective=f"Ineffective in this exact state: {ineffective}" if ineffective else "",
            memory=f"Memory (authoritative but revisable):\n{self.memory}" if self.memory else "",
            transitions=json.dumps(self.transitions[-4:]),
            max_plan=self.MAX_PLAN,
        )
        if self.probe:
            prompt_text += PROBE_ADDENDUM
        content: list[dict] = [{"type": "text", "text": prompt_text}]
        for i, grid in enumerate(self.grids[-self.CONTEXT_FRAMES:]):
            step = len(self.grids) - min(len(self.grids), self.CONTEXT_FRAMES) + i
            content.append({"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{grid_to_png_b64(grid, self.IMAGE_SCALE, f'STEP {step}')}"}})

        text = self._chat(
            [{"role": "user", "content": content}], max_tokens=self.max_action_tokens
        )
        obj = extract_json(text)
        specs = self._normalize(obj, frame, state_hash) if obj else []

        if not specs:
            spec = {"name": legal[self.action_counter % len(legal)]}
            if spec["name"] == "click":
                spec.update(x=self.rng.randrange(64), y=self.rng.randrange(64))
        else:
            spec, self.pending = specs[0], specs[1 : self.MAX_PLAN]
            if self.probe and obj and isinstance(obj.get("prediction"), dict):
                self._pending_prediction = {
                    **obj["prediction"],
                    "believed_goal": obj.get("believed_goal"),
                }
        return self._to_game_action(spec)

    def _normalize(self, obj: dict, frame, state_hash: str) -> list[dict]:
        raw = obj.get("actions") or [obj.get("action")]
        legal = set(self._legal_semantic(frame))
        bad = self.failed_state_actions.get(state_hash, set())
        out = []
        for a in raw:
            if not isinstance(a, dict) or a.get("name") not in legal:
                continue
            if self._failure_key(a) in bad:
                continue
            if a["name"] == "click":
                try:
                    a["x"], a["y"] = int(a["x"]) % 64, int(a["y"]) % 64
                except (KeyError, TypeError, ValueError):
                    continue
            out.append(a)
        return out

    def _usable(self, spec: dict, frame) -> bool:
        return spec["name"] in self._legal_semantic(frame) and self._failure_key(
            spec
        ) not in self.failed_state_actions.get(_frame_hash(self.grids[-1]), set())

    def _to_game_action(self, spec: dict) -> tuple[GameAction, dict | None]:
        self.action_counter += 1
        self.budget.real_actions += 1
        self.last_action_spec = spec
        action = SEMANTIC_TO_ACTION[spec["name"]]
        data = {"x": spec["x"], "y": spec["y"]} if spec["name"] == "click" else None
        return action, data
