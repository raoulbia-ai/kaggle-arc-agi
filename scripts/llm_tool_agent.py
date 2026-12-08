"""F57: frozen-LLM-centered tool agent for ARC-AGI-3 (2026-09-01).

Architecture (LLM as controller, deterministic code as toolbox):
    environment -> compact symbolic observation -> frozen LLM (notebook + tool call)
    -> explicit executor runs the tool safely -> object-level effect report -> repeat.

The LLM never sees game source, game ids, pixels, or any known solution; it sees only
object tables and verified effect summaries produced live by the executor.  Baseline A
is a scripted generic policy over the SAME tools and budget (no LLM).

Usage:
  OPERATION_MODE=OFFLINE python scripts/llm_tool_agent.py --game dc22 --arm B \
      [--budget 700] [--rounds 80] [--model qwen2.5:7b-instruct] [--tag t]
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys
import time
import urllib.request

sys.path.insert(0, "src")
import numpy as np
from arc_agi import Arcade, OperationMode
from arcengine import GameAction

KEYS = {1: "up", 2: "down", 3: "left", 4: "right"}


class Done(Exception):
    pass


# ---------------------------------------------------------------------- executor
class Executor:
    """Deterministic toolbox.  Every tool costs raw env actions and returns a factual report."""

    def __init__(self, game, budget, log, env=None):
        if env is None:
            self.arc = Arcade(operation_mode=OperationMode.OFFLINE)
            card = self.arc.open_scorecard(tags=["f57-llm-tool-agent"])
            self.env = self.arc.make(game, scorecard_id=card)
        else:
            self.env = env                     # injected environment (mock tests)
        self.fr = self.env.reset()
        self.budget = budget
        self.actions = 0
        self.levels = 0
        self.deaths = 0
        self.log = log
        self.objs = {}                       # id -> dict(colour, centroid(y,x), size, bbox)
        self.vec = {}                        # key -> (dy, dx) learned step vector
        self.mover_colours = set()
        self.inert = set()                   # (board-hash, signature) with zero effect
        self.seen_hashes = set()
        self.events = []                     # (action#, text) notable events
        self.survey_used = collections.Counter()   # (tool, level) -> uses
        # F57c ambient baseline: per-colour change frequency/magnitude over ALL observed
        # transitions (generic; no colour constants, no periods).  A colour that changes in
        # >=35% of >=8 transitions at similar magnitude is 'ambient-active'; its expected
        # changes are reported separately from action-conditioned residuals.
        self.n_trans = 0
        self.chg = collections.defaultdict(lambda: [0, 0])   # colour -> [n_changed, total_px]

    # -- state helpers
    def grid(self):
        return np.asarray(self.fr.frame[-1])

    def bg(self, G):
        vals, counts = np.unique(G, return_counts=True)
        return int(vals[np.argmax(counts)])

    def comps(self, G):
        bg = self.bg(G)
        seen = np.zeros_like(G, bool)
        out = []
        for (y, x) in np.argwhere(G != bg):
            if seen[y, x]:
                continue
            c = int(G[y, x])
            stack = [(y, x)]; seen[y, x] = True; cells = []
            while stack:
                cy, cx = stack.pop(); cells.append((cy, cx))
                for ny, nx in ((cy+1,cx),(cy-1,cx),(cy,cx+1),(cy,cx-1)):
                    if 0 <= ny < G.shape[0] and 0 <= nx < G.shape[1] and not seen[ny, nx] and int(G[ny, nx]) == c:
                        seen[ny, nx] = True; stack.append((ny, nx))
            a = np.array(cells)
            out.append({"colour": c, "cells": cells, "size": len(cells),
                        "bbox": (int(a[:,0].min()), int(a[:,1].min()), int(a[:,0].max()), int(a[:,1].max())),
                        "centroid": (int(a[:,0].mean()), int(a[:,1].mean()))})
        out.sort(key=lambda o: -o["size"])
        return out

    def _ambient(self, colour, px):
        """is a change of `px` pixels in this colour consistent with observed background evolution?
        F60: frequency alone cannot erase changes causally aligned with the agent's learned control
        model - a colour verified to move under the agent's keys is never classified as ambient."""
        if int(colour) in self.mover_colours:
            return False
        n, tot = self.chg.get(int(colour), (0, 0))
        if self.n_trans < 8 or n < 0.35 * self.n_trans:
            return False
        return px <= 2 * (tot / max(1, n)) + 3

    def _match_diff(self, G0, G1):
        """object-level change summary: action-conditioned residual vs expected ambient evolution."""
        if (G0 == G1).all():
            return "no visible change"
        n = int((G0 != G1).sum())
        c0, c1 = self.comps(G0), self.comps(G1)
        by0 = collections.defaultdict(list); by1 = collections.defaultdict(list)
        for o in c0: by0[o["colour"]].append(o)
        for o in c1: by1[o["colour"]].append(o)
        moved, appeared, vanished = [], [], []
        for col, l1 in by1.items():
            l0 = by0.get(col, [])
            for o1 in l1:
                best = None
                for o0 in l0:
                    if abs(o0["size"] - o1["size"]) > 0.2 * max(o0["size"], o1["size"]) + 2:
                        continue
                    d = abs(o0["centroid"][0]-o1["centroid"][0]) + abs(o0["centroid"][1]-o1["centroid"][1])
                    if best is None or d < best[0]:
                        best = (d, o0)
                if best is None:
                    appeared.append(f"colour-{col} object ({o1['size']}px) appeared at {o1['centroid']}")
                    continue
                d, o0 = best
                l0.remove(o0)
                if d == 0 and o0["size"] == o1["size"]:
                    continue
                if d == 0:
                    moved.append(f"colour-{col} object changed size {o0['size']}->{o1['size']}px at {o1['centroid']}")
                elif d <= 30:
                    dy = o1["centroid"][0]-o0["centroid"][0]; dx = o1["centroid"][1]-o0["centroid"][1]
                    moved.append(f"colour-{col} object ({o1['size']}px) moved by (dy={dy},dx={dx}) to {o1['centroid']}")
                else:
                    moved.append(f"colour-{col} object ({o1['size']}px) relocated to {o1['centroid']}")
        for col, l0 in by0.items():
            for o0 in l0:
                vanished.append(f"colour-{col} object ({o0['size']}px) gone from {o0['centroid']}")
        res, amb = [], []
        px_by_colour = {}
        for line in (moved + appeared + vanished):
            m = re.search(r"colour-(\d+)", line)
            colour = int(m.group(1)) if m else -1
            if colour not in px_by_colour:
                px_by_colour[colour] = int(((G0 == colour) != (G1 == colour)).sum())
            (amb if self._ambient(colour, px_by_colour[colour]) else res).append(line)
        if res:
            out = "ACTION-CONDITIONED: " + "; ".join(res[:8]) + f" ({n} px changed in total)"
            if amb:
                out += " || ambient background evolution (expected, ignore unless relevant): " + "; ".join(amb[:4])
            return out
        return f"no action-conditioned change - only expected ambient background evolution ({n} px: " + "; ".join(amb[:4]) + ")"

    # -- stepping
    def step(self, aid, data=None):
        if self.actions >= self.budget:
            raise Done("BUDGET")
        G0 = self.grid()
        act = GameAction.ACTION6 if aid == 6 else GameAction.from_id(aid)
        self.fr = self.env.step(act, data=data)
        self.actions += 1
        note = ""
        if self.fr.levels_completed > self.levels:
            self.levels = self.fr.levels_completed
            note = f" *** LEVEL UP! now completed {self.levels} level(s) ***"
            self.events.append((self.actions, f"LEVEL UP -> {self.levels}"))
        st = str(self.fr.state)
        if "WIN" in st:
            self.events.append((self.actions, "WIN"))
            raise Done("WIN")
        if "GAME_OVER" in st:
            self.deaths += 1
            self.events.append((self.actions, f"death (action id {aid})"))
            self.fr = self.env.reset()
            self.actions += 1
            note = " *** that action caused GAME_OVER (a death). Board auto-reset to level start ***"
        G1 = self.grid()
        self.n_trans += 1
        mask = G0 != G1
        if mask.any():
            for c in set(np.unique(G0[mask])) | set(np.unique(G1[mask])):
                px = int(((G0 == c) != (G1 == c)).sum())
                if px:
                    self.chg[int(c)][0] += 1
                    self.chg[int(c)][1] += px
        h = hash(G1.tobytes())
        self.seen_hashes.add(h)
        return G0, G1, note

    # -- tools
    def look(self):
        G = self.grid()
        objs = self.comps(G)[:22]
        self.objs = {}
        lines = [f"board {G.shape[1]}x{G.shape[0]}, background colour {self.bg(G)}, "
                 f"available action ids {sorted(int(getattr(a,'value',a)) for a in self.fr.available_actions)} "
                 f"(1=up 2=down 3=left 4=right 5,7=special 6=click)",
                 f"levels completed: {self.levels}; actions used {self.actions}/{self.budget}; deaths {self.deaths}",
                 "objects (id: colour size centre bbox):"]
        for i, o in enumerate(objs):
            self.objs[i] = o
            tag = " <- moves under your keys" if o["colour"] in self.mover_colours else ""
            lines.append(f"  obj{i}: colour {o['colour']}, {o['size']}px, centre {o['centroid']}, bbox {o['bbox']}{tag}")
        if self.vec:
            lines.append(f"learned key steps (dy,dx): { {k: v for k, v in sorted(self.vec.items())} }")
        return "\n".join(lines)

    def press(self, aid, n=1):
        if int(aid) == 6:
            return "action 6 is clicking - use click(id) or click_at(x,y) instead"
        n = max(1, min(int(n), 10))
        avail = [int(getattr(a, "value", a)) for a in self.fr.available_actions]
        if aid not in avail:
            return f"action {aid} is not available here (available: {avail})"
        out = []
        for i in range(n):
            G0, G1, note = self.step(aid)
            d = self._match_diff(G0, G1)
            if aid in KEYS and "moved by" in d:
                m = re.search(r"colour-(\d+) object \(\d+px\) moved by \(dy=(-?\d+),dx=(-?\d+)\)", d)
                if m:
                    self.mover_colours.add(int(m.group(1)))
                    self.vec[aid] = (int(m.group(2)), int(m.group(3)))
            out.append(f"press {i+1}: {d}{note}")
            if note:
                break
        return "\n".join(out)

    def click_at(self, x, y):
        G0v = self.grid()
        sig = ("c", int(x), int(y)); h = hash(G0v.tobytes())
        G0, G1, note = self.step(6, {"x": int(x), "y": int(y)})
        d = self._match_diff(G0, G1)
        if d == "no visible change":
            self.inert.add((h, sig))
        return f"clicked ({x},{y}): {d}{note}"

    def click(self, obj_id):
        o = self.objs.get(int(obj_id))
        if o is None:
            return f"unknown obj{obj_id} - call look() first"
        y, x = o["cells"][len(o["cells"]) // 2]
        return f"click obj{obj_id} (colour {o['colour']}): " + self.click_at(x, y)

    def survey_keys(self):
        self.survey_used[("keys", self.levels)] += 1
        if self.survey_used[("keys", self.levels)] > 2:
            return ("survey_keys already done on this level - you KNOW the key effects (see learned key steps). "
                    "Design a targeted experiment instead: click(id) an object, move_to(id) somewhere, or press a key repeatedly.")
        avail = [int(getattr(a, "value", a)) for a in self.fr.available_actions]
        out = []
        for aid in [a for a in avail if a != 6]:
            out.append(f"[action {aid}] " + self.press(aid, 2).replace("\n", " | "))
        return "\n".join(out) or "no non-click actions available"

    def survey_clicks(self):
        self.survey_used[("clicks", self.levels)] += 1
        if self.survey_used[("clicks", self.levels)] > 2:
            return ("survey_clicks already done on this level. You already know each colour's click response. "
                    "Now EXPLOIT what you learned: pick the object whose click had the largest/persistent effect, "
                    "click it again, observe with a follow-up experiment, or move_to(id) and test routes.")
        G = self.grid()
        bg = self.bg(G)
        out = []
        done = set()
        for o in self.comps(G):
            if o["colour"] in done or o["colour"] == bg:
                continue
            done.add(o["colour"])
            y, x = o["cells"][len(o["cells"]) // 2]
            out.append(f"[colour {o['colour']}] " + self.click_at(x, y))
            if len(done) >= 12:
                break
        return "\n".join(out) or "nothing to click"

    def move_to(self, obj_id):
        o = self.objs.get(int(obj_id))
        if o is None:
            return f"unknown obj{obj_id} - call look() first"
        if not self.vec or not self.mover_colours:
            return "no key-controlled object known yet - run survey_keys() first"
        tgt = o["centroid"]
        report = []
        blocked = set()
        for attempt in range(3):
            G = self.grid()
            me = None
            for c in self.comps(G):
                if c["colour"] in self.mover_colours:
                    me = c["centroid"]; break
            if me is None:
                return "cannot find the key-controlled object on the board"
            if abs(me[0]-tgt[0]) + abs(me[1]-tgt[1]) <= 4:
                return "; ".join(report + [f"arrived next to obj{obj_id} at {me}"])
            path = self._bfs(G, me, tgt, blocked)
            if not path:
                return "; ".join(report + [f"no open route found from {me} toward {tgt} (unknown cells treated as walls)"])
            ok = True
            for aid in path[:30]:
                G0, G1, note = self.step(aid)
                if note:
                    return "; ".join(report + [f"stopped: {note.strip()}"])
                if (G0 == G1).all():
                    cur = None
                    for c in self.comps(G1):
                        if c["colour"] in self.mover_colours:
                            cur = c["centroid"]; break
                    if cur:
                        dy, dx = self.vec[aid]
                        blocked.add((cur[0]+dy, cur[1]+dx))
                    report.append(f"blocked while moving {KEYS.get(aid)} at {cur}")
                    ok = False
                    break
            if ok:
                continue
        G = self.grid()
        me = next((c["centroid"] for c in self.comps(G) if c["colour"] in self.mover_colours), None)
        return "; ".join(report + [f"gave up; controlled object now at {me}, target obj{obj_id} at {tgt}"])

    def _bfs(self, G, start, goal, blocked):
        bg = self.bg(G)
        step = max(1, max(abs(v[0]) + abs(v[1]) for v in self.vec.values()) or 1)
        seen = {start}; q = collections.deque([(start, [])])
        H, W = G.shape
        while q:
            (y, x), path = q.popleft()
            if abs(y-goal[0]) + abs(x-goal[1]) <= max(4, step):
                return path
            if len(path) > 60:
                continue
            for aid, (dy, dx) in self.vec.items():
                ny, nx = y + dy, x + dx
                if not (0 <= ny < H and 0 <= nx < W) or (ny, nx) in seen or (ny, nx) in blocked:
                    continue
                c = int(G[min(H-1, max(0, ny)), min(W-1, max(0, nx))])
                near_goal = abs(ny-goal[0]) + abs(nx-goal[1]) <= max(6, 2*step)
                if c != bg and c not in self.mover_colours and not near_goal:
                    continue
                seen.add((ny, nx)); q.append(((ny, nx), path + [aid]))
        return None

    def reset(self):
        self.fr = self.env.reset()
        self.actions += 1
        return "environment reset to the current level start"


# ---------------------------------------------------------------------- arm B: frozen LLM controller
SYSTEM = """You are a scientist-agent playing an UNFAMILIAR grid puzzle game. Nobody knows its rules.
You interact ONLY through tools; deterministic code executes them and reports verified effects.
Your job: discover the game's mechanics and goal by experiment, then exploit what you learn to
complete levels ("LEVEL UP" / "WIN" in a report = real progress).

Tool reports separate ACTION-CONDITIONED changes (temporally tied to YOUR action, beyond the
learned ambient baseline) from expected ambient background evolution. A persistent
ACTION-CONDITIONED effect is a discovery: record it and build on it.

Method rules:
- Maintain several numbered hypotheses about mechanics and about the level goal; mark each
  OBSERVED-supported or SPECULATIVE. Reject hypotheses that evidence contradicts.
- Before each tool call, state what information the call should produce.
- Never repeat an action already reported as having no effect in the same situation.
- When a tool reveals a persistent or repeatable effect, treat it as a discovered mechanism:
  reason about what it could enable, and follow up (e.g. toggle it, then re-test movement or
  routes that previously failed; inspect what changed; try combining it with other actions).
- Prefer discriminating experiments over repetition. Exploit confirmed effects to make progress.

The CURRENT BOARD (object table, available actions, budget) is ALWAYS shown to you below -
you never need to ask for it.

TOOLS (one per turn, exact syntax):
  survey_keys()       - press each non-click action twice, report what moves/changes
  survey_clicks()     - click one cell of each distinct colour, report each effect
  press(a, n)         - press action id a (1-5,7), n times (<=10)
  click(id)           - click object id from the last look()
  click_at(x, y)      - click a specific cell
  move_to(id)         - walk the key-controlled object next to object id (needs survey_keys first)
  reset()             - restart the current level

Never call the same tool with the same arguments twice in a row. If you have not yet learned
the controls, call survey_keys() first; if you have not yet tested clicking, survey_clicks().

Respond in EXACTLY this format (keep NOTEBOOK <= 22 lines, rewrite it fully each turn):
THOUGHT: <one or two sentences: interpretation of the last result + what you need next>
NOTEBOOK:
FACTS: <verified facts, compact>
EFFECTS: <confirmed action effects / discovered mechanisms>
HYPOTHESES: <numbered, each with status>
PLAN: <current plan, next 2-3 steps>
TOOL: <one tool call>"""


def call_llm(model, prompt):
    req_d = {"model": model, "prompt": prompt, "stream": False,
             "options": {"temperature": 0.4, "num_predict": 500, "num_ctx": 8192}}
    if "qwen3" in model:
        req_d["think"] = False
        req_d["options"]["temperature"] = 0.7
        req_d["options"]["top_p"] = 0.8
    body = json.dumps(req_d).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read()).get("response", "")


TOOL_RE = re.compile(r"TOOL:\s*`?(\w+)\s*\(([^)]*)\)", re.I)


def run_llm_arm(ex, model, rounds, outpath):
    recent = []
    nb = "FACTS: (none yet)\nEFFECTS: (none)\nHYPOTHESES: (none)\nPLAN: survey the controls, then the clickable objects."
    result = "(no tool called yet - start by looking around)"
    trace = []
    try:
        for rnd in range(rounds):
            board = ex.look()
            prompt = (SYSTEM + "\n\n== YOUR NOTEBOOK (previous turn) ==\n" + nb +
                      "\n\n== YOUR RECENT TOOL CALLS (do not loop) ==\n" + (", ".join(recent[-5:]) or "(none)") +
                      "\n\n== LAST TOOL RESULT ==\n" + result +
                      "\n\n== CURRENT BOARD ==\n" + board +
                      "\n\nYour response:")
            resp = call_llm(model, prompt)
            m = TOOL_RE.search(resp)
            nbm = re.search(r"NOTEBOOK:\s*\n(.*?)(?:\nTOOL:|$)", resp, re.S)
            if nbm:
                nb = nbm.group(1).strip()[:2200]
            if not m:
                result = "MALFORMED RESPONSE: your TOOL: line was missing or unparseable. Use exactly one tool call."
                trace.append({"round": rnd, "resp": resp, "tool": None, "result": result, "actions": ex.actions})
                continue
            name, args = m.group(1).lower(), [a.strip() for a in m.group(2).split(",") if a.strip()]
            sig = f"{name}({','.join(args)})"
            try:
                ints = [int(re.sub(r"[^-\d]", "", a) or 0) for a in args]
                if name == "look":
                    result = "the current board is already shown below every turn; choose an EXPERIMENT instead (e.g. survey_keys, survey_clicks, click, press, move_to)"
                elif name == "survey_keys":
                    result = ex.survey_keys()
                elif name == "survey_clicks":
                    result = ex.survey_clicks()
                elif name == "press":
                    result = ex.press(ints[0], ints[1] if len(ints) > 1 else 1)
                elif name == "click":
                    result = ex.click(ints[0])
                elif name == "click_at":
                    result = ex.click_at(ints[0], ints[1])
                elif name == "move_to":
                    result = ex.move_to(ints[0])
                elif name == "reset":
                    result = ex.reset()
                else:
                    result = f"unknown tool {name}"
            except Done:
                raise
            except Exception as e:                              # noqa: BLE001
                result = f"tool error: {type(e).__name__}: {e}"
            recent.append(sig)
            trace.append({"round": rnd, "resp": resp, "tool": sig,
                          "result": result, "actions": ex.actions, "levels": ex.levels})
            print(f"[B r{rnd:02d} a{ex.actions:4d} L{ex.levels}] {name}({','.join(args)}) -> {result.splitlines()[0][:110]}", flush=True)
    except Done as e:
        trace.append({"end": str(e), "actions": ex.actions, "levels": ex.levels})
        print(f"[B] DONE: {e} at action {ex.actions}, levels {ex.levels}", flush=True)
    json.dump({"trace": trace, "notebook": nb, "events": ex.events, "actions": ex.actions,
               "levels": ex.levels, "deaths": ex.deaths, "distinct_states": len(ex.seen_hashes)},
              open(outpath, "w"), indent=1)


# ---------------------------------------------------------------------- arm A: scripted generic policy
def run_baseline(ex, outpath):
    trace = []
    def do(name, fn):
        try:
            r = fn()
        except Done as e:
            trace.append({"end": str(e), "actions": ex.actions, "levels": ex.levels})
            raise
        trace.append({"tool": name, "result": r, "actions": ex.actions, "levels": ex.levels})
        print(f"[A a{ex.actions:4d} L{ex.levels}] {name} -> {str(r).splitlines()[0][:110]}", flush=True)
        return r
    try:
        do("survey_keys", ex.survey_keys)
        do("survey_clicks", ex.survey_clicks)
        while True:
            do("look", ex.look)
            for i in list(ex.objs):
                do(f"click({i})", lambda i=i: ex.click(i))
            if ex.vec:
                for i in list(ex.objs)[:6]:
                    do(f"move_to({i})", lambda i=i: ex.move_to(i))
                    do(f"click({i})", lambda i=i: ex.click(i))
            do("survey_clicks", ex.survey_clicks)
            avail = [int(getattr(a, "value", a)) for a in ex.fr.available_actions]
            for aid in (5, 7):
                if aid in avail:
                    do(f"press({aid},3)", lambda a=aid: ex.press(a, 3))
    except Done:
        pass
    json.dump({"trace": trace, "events": ex.events, "actions": ex.actions,
               "levels": ex.levels, "deaths": ex.deaths, "distinct_states": len(ex.seen_hashes)},
              open(outpath, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--arm", choices=["A", "B"], required=True)
    ap.add_argument("--budget", type=int, default=700)
    ap.add_argument("--rounds", type=int, default=80)
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--tag", default="f57")
    a = ap.parse_args()
    outdir = pathlib.Path("results/goal_probe/f57"); outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{a.tag}_{a.game}_{a.arm}.json"
    ex = Executor(a.game, a.budget, print)
    t0 = time.time()
    if a.arm == "B":
        run_llm_arm(ex, a.model, a.rounds, out)
    else:
        run_baseline(ex, out)
    print(f"== {a.arm} {a.game}: actions {ex.actions}, levels {ex.levels}, deaths {ex.deaths}, "
          f"states {len(ex.seen_hashes)}, {time.time()-t0:.0f}s -> {out}")
