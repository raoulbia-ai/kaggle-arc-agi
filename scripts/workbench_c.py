"""Variant C: LLM + PERSISTENT computational workspace
(docs/iv/ab-workbench-c-prereg.md).  Copy-iterated from the frozen B harness
(workbench_agent.py); the ONLY design change under test is cross-turn
analysis persistence (+ its guard rails, per prereg).

  python scripts/workbench_c.py --task CondPassage --calls 30 --budget 400
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import io
import json
import pathlib
import re
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
import numpy as np

from workbench_agent import (MODEL, TELEMETRY, call_model, extract_json,  # noqa: F401
                             Done, make_env, Core)


# ------------------------------------------------------------------ instruments
def make_instruments(core, ws):
    def mover():
        return core.mover_pos()

    def find_changes(cell=None, value=None, action=None):
        """Change events [(step, y, x, v_before, v_after, action)]."""
        out = []
        for t in core.trace:
            if action is not None and t.get("action") != action:
                continue
            for (y, x, v0, v1) in t["changes"]:
                if cell is not None and (y, x) != tuple(cell):
                    continue
                if value is not None and value not in (v0, v1):
                    continue
                out.append((t["i"], y, x, v0, v1, t.get("action")))
        return out

    def value_history(cell):
        """[(step, value_after)] change points for one cell."""
        y, x = cell
        out = [(0, int(core.grids[0][y, x]))]
        for t in core.trace:
            for (yy, xx, v0, v1) in t["changes"]:
                if (yy, xx) == (y, x):
                    out.append((t["i"], v1))
        return out

    def remote_effects(action=None):
        """Non-mover cells changed on steps (optionally with `action`):
        Counter{(y,x,v0,v1): count}."""
        m = core.mover_guess()
        cnt = collections.Counter()
        for t in core.trace:
            if action is not None and t.get("action") != action:
                continue
            for (y, x, v0, v1) in t["changes"]:
                if m is not None and (v0 == m or v1 == m):
                    continue
                cnt[(y, x, v0, v1)] += 1
        return cnt

    def contexts(indices):
        """{step: {(y,x): value}} over cells that ever changed (compact
        context snapshots for success/failure contrasts)."""
        vary = sorted({(y, x) for t in core.trace
                       for (y, x, _a, _b) in t["changes"]})
        out = {}
        for i in indices:
            g = core.grids[min(i, len(core.grids) - 1)]
            out[i] = {c: int(g[c]) for c in vary}
        return out

    def counterexamples(pred, outcome):
        """Steps where pred(step_dict) is true but outcome(step_dict) is
        false - the cheap null test.  pred/outcome: callables over trace
        entries."""
        return [t["i"] for t in core.trace if pred(t) and not outcome(t)]

    def record_hypo(hid, effect="", condition="", support="",
                    counterex="", status="OPEN", next_test=""):
        ws.setdefault("_hypos", {})[hid] = {
            "effect": effect, "condition": condition, "support": support,
            "counterex": counterex, "status": status, "next_test": next_test}
        return f"hypothesis {hid} recorded"

    def hypos():
        return ws.get("_hypos", {})

    return {"mover": mover, "find_changes": find_changes,
            "value_history": value_history, "remote_effects": remote_effects,
            "contexts": contexts, "counterexamples": counterexamples,
            "record_hypo": record_hypo, "hypos": hypos}


SAFE = ("len", "range", "min", "max", "sum", "sorted", "set", "list", "dict",
        "tuple", "enumerate", "zip", "abs", "any", "all", "map", "filter",
        "repr", "str", "int", "float", "bool", "print", "isinstance",
        "getattr", "hasattr", "type")


class Workspace:
    def __init__(self, core):
        self.core = core
        self.ns = {}
        self.instruments = make_instruments(core, self.ns)
        self.reserved = set(self.instruments) | {"trace", "grids", "np",
                                                 "Counter", "__builtins__"}
        self.seen_code = {}          # normalized-code hash -> (turn, summary)
        self.full_dump_used = False
        self.py_calls = 0
        self.reused_calls = 0
        self.new_artifacts = 0
        self.refused_repeats = 0

    def inventory(self):
        rows = []
        for k, v in self.ns.items():
            if k in self.reserved or k.startswith("__"):
                continue
            if k == "_hypos":
                for hid, h in v.items():
                    rows.append(f"  {hid}: hypothesis[{h.get('status')}] "
                                f"{str(h.get('condition'))[:40]}")
                continue
            try:
                if callable(v):
                    d = "function"
                elif isinstance(v, (list, tuple, set, dict)):
                    d = f"{type(v).__name__}[{len(v)}]"
                elif isinstance(v, np.ndarray):
                    d = f"array{v.shape}"
                else:
                    d = repr(v)[:40]
            except Exception:                       # noqa: BLE001
                d = "?"
            rows.append(f"  {k}: {d}")
        return "WORKSPACE (persists across turns; inspect any item in "  \
               "python):\n" + ("\n".join(rows[:24]) if rows else "  (empty)")

    def run(self, code, turn):
        self.py_calls += 1
        norm = hashlib.sha1(re.sub(r"\s+", "", code).encode()).hexdigest()
        if norm in self.seen_code:
            t0, summ = self.seen_code[norm]
            self.refused_repeats += 1
            return (f"REFUSED: you already ran this exact analysis on turn "
                    f"{t0}. Its output began: {summ!r}. Build on your "
                    f"workspace objects instead of re-deriving them."), False
        user_names0 = {k for k in self.ns if k not in self.reserved
                       and not k.startswith("__")}
        refs_existing = any(re.search(rf"\b{re.escape(n)}\b", code)
                            for n in user_names0)
        env = self.ns
        env["__builtins__"] = {k: getattr(__builtins__, k)
                               if not isinstance(__builtins__, dict)
                               else __builtins__[k] for k in SAFE}
        env["trace"] = self.core.trace
        env["grids"] = np.stack(self.core.grids)
        env["np"] = np
        env["Counter"] = collections.Counter
        env.update(self.instruments)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(code, "<wb>", "exec"), env)   # noqa: S102
            out = buf.getvalue() or "(no output - use print())"
        except Exception as e:                             # noqa: BLE001
            out = f"python error: {type(e).__name__}: {e}\n{buf.getvalue()[:800]}"
        # trace-dump guard: one big dump allowed, then hard cap
        if len(out) > 1500:
            if not self.full_dump_used:
                self.full_dump_used = True
                out = out[:6000] + "\n[...one full inspection allowed; "  \
                    "further outputs are capped - filter/aggregate]"
            else:
                out = out[:1200] + "\n[OUTPUT CAPPED at 1200 chars: use "  \
                    "filtered/aggregated queries or a narrow trace range]"
        self.seen_code[norm] = (turn, out[:120])
        user_names1 = {k for k in self.ns if k not in self.reserved
                       and not k.startswith("__")}
        new = user_names1 - user_names0
        if new:
            self.new_artifacts += len(new)
        if refs_existing:
            self.reused_calls += 1
        return out, bool(new)


INSTR = """You are a scientist-agent playing an UNFAMILIAR deterministic grid game. Nobody knows its rules.
You control everything through ONE tool call per turn. Reply with ONLY one JSON object.

Tools:
{"tool":"execute","actions":[..]}   - 1 to 5 actions from {1,2,3,4}; per-step change reports.
{"tool":"path_to","cell":[y,x]}     - deterministic walk toward a cell over known-passable ground.
{"tool":"python","code":"..."}      - analysis over recorded evidence in a PERSISTENT workspace:
    any variable/function you define SURVIVES to later turns (see WORKSPACE inventory).
    Fresh each turn: trace (list of {i,action,state,levels,changes:[(y,x,v0,v1),..]}),
    grids (T,H,W array), np, Counter.  Lab instruments (optional, call when useful):
      mover() -> (colour, (y,x)) authoritative
      find_changes(cell=|value=|action=) -> [(step,y,x,v0,v1,action)]
      value_history(cell) -> [(step, value)] change points
      remote_effects(action=) -> Counter of NON-mover cell changes for that action
      contexts([steps]) -> snapshot of every ever-changing cell at those steps
      counterexamples(pred, outcome) -> steps where pred(t) holds but outcome(t) fails (null test!)
      record_hypo(id, effect=, condition=, support=, counterex=, status=, next_test=), hypos()
    Repeating an identical analysis is refused; capped output - filter, aggregate, build objects.
{"tool":"note","known":[..],"open":[..],"rejected":[..],"goal":"..","next":".."}
                                    - REPLACE compact notebook sections; REFERENCE workspace names,
                                      do not restate evidence. Conversation is not kept.
{"tool":"reset"}                    - restart the episode.
{"tool":"stop"}                     - only when certain nothing more can be done.

Discipline:
- The AUTHORITATIVE STATE line is deterministic perception; it overrides your notes. Never store positions.
- Normal loop: query -> decide -> EXECUTE 1-5 actions -> observe. At most 2 consecutive no-action turns,
  EXCEPT a python turn that creates a NEW workspace object (that is real progress).
- Before trusting a mechanism, run counterexamples(...) against it. Record hypotheses with record_hypo.
- Build on your workspace objects; do not re-derive them. Convert confirmed mechanisms into levels fast.
"""


def run(task, calls, budget, out_path):
    env = make_env(task)
    log_lines = []

    def log(*a):
        s = " ".join(str(x) for x in a)
        log_lines.append(s)
        print(s, flush=True)

    core = Core(env, budget, log)
    ws = Workspace(core)
    notebook = {"known": [], "open": [], "rejected": [], "goal": "",
                "next": ""}
    last_results = collections.deque(maxlen=2)
    transcript = []
    stop = False
    noact_streak = 0
    forced_violations = 0
    try:
        for c in range(calls):
            nb = json.dumps(notebook, indent=0)
            lr = "\n\n".join(f"[result of your call {i}]\n{r}"
                             for i, r in last_results) or "(none yet)"
            forced = noact_streak >= 2
            force_txt = ("\n\n== MANDATORY THIS TURN ==\nYou have taken "
                         f"{noact_streak} consecutive turns without acting or "
                         "creating a new workspace object. You MUST now "
                         "execute, path_to, or reset.\n") if forced else ""
            prompt = (INSTR + "\n== YOUR NOTEBOOK ==\n" + nb
                      + "\n\n== " + ws.inventory()
                      + "\n\n== RECENT RESULTS ==\n" + lr
                      + "\n\n== CURRENT BOARD ==\n" + core.board_text()
                      + force_txt
                      + "\n\nReply with ONE JSON tool call.")
            resp = call_model(prompt)
            obj = extract_json(resp)
            if obj is None:
                resp2 = call_model(prompt + "\n\nYour previous reply was not "
                                   "valid JSON. Reply with ONLY the JSON object.")
                obj = extract_json(resp2)
            log(f"[call {c+1}/{calls}] tool={obj.get('tool') if obj else 'INVALID'}"
                f" actions={core.actions}")
            pre_actions = core.actions
            new_artifact = False
            if obj is None:
                result = "invalid reply; nothing executed"
            else:
                tool = obj.get("tool")
                try:
                    if tool == "execute":
                        acts = [int(a) for a in obj.get("actions", [])][:5]
                        outs = []
                        for aid in acts:
                            st = core.step(aid)
                            ch = core.trace[-1]["changes"] \
                                if core.trace[-1]["action"] == aid else []
                            outs.append(f"a{aid}: state={st}; changes={ch}")
                        result = "\n".join(outs) or "no actions given"
                    elif tool == "path_to":
                        result = core.path_to(obj.get("cell", [0, 0]))
                    elif tool == "python":
                        result, new_artifact = ws.run(obj.get("code", ""),
                                                      c + 1)
                    elif tool == "note":
                        for k in ("known", "open", "rejected"):
                            if k in obj:
                                notebook[k] = [str(x) for x in obj[k]][:12]
                        for k in ("goal", "next"):
                            if k in obj:
                                notebook[k] = str(obj[k])[:300]
                        result = "notebook updated"
                    elif tool == "reset":
                        result = core.reset()
                    elif tool == "stop":
                        result = "stopped"
                        stop = True
                    else:
                        result = f"unknown tool {tool!r}"
                except Done:
                    raise
                except Exception as e:                  # noqa: BLE001
                    result = f"tool error: {type(e).__name__}: {e}"
            acted = core.actions > pre_actions
            if acted:
                noact_streak = 0
                result += "\n" + core.auth_state()
            elif new_artifact:
                noact_streak = 0                 # real analytical progress
            else:
                noact_streak += 1
                if forced:
                    forced_violations += 1
                    result += ("\n(You were required to act this turn and "
                               "did not - execute/path_to/reset next turn.)")
            transcript.append({"call": c + 1, "resp": resp[:2000],
                               "tool": obj, "result": result[:2500],
                               "actions": core.actions, "acted": acted,
                               "new_artifact": new_artifact,
                               "forced": forced})
            last_results.append((c + 1, result[:2500]))
            if stop:
                break
    except Done as d:
        log(f"DONE: {d}")
    res = {"task": task, "arm": "workbench_c", "win": core.win,
           "levels": core.levels, "actions": core.actions,
           "resets": core.resets, "calls": len(transcript),
           "act_ratio": round(core.actions / max(1, len(transcript)), 2),
           "acted_turns": sum(1 for t in transcript if t.get("acted")),
           "forced_violations": forced_violations,
           "py_calls": ws.py_calls, "reused_calls": ws.reused_calls,
           "new_artifacts": ws.new_artifacts,
           "refused_repeats": ws.refused_repeats,
           "hypo_records": ws.ns.get("_hypos", {}),
           "workspace_final": ws.inventory(),
           "notebook": notebook,
           "telemetry": TELEMETRY,
           "tokens": sum((t.get("gen_tok") or 0) + (t.get("prompt_tok") or 0)
                         for t in TELEMETRY),
           "wall_s": round(sum(t["wall_s"] for t in TELEMETRY), 1),
           "transcript": transcript}
    pathlib.Path(out_path).write_text(json.dumps(res, indent=1, default=str))
    log(f"saved {out_path}: win={core.win} levels={core.levels} "
        f"actions={core.actions} calls={len(transcript)} "
        f"reuse={ws.reused_calls}/{ws.py_calls} refused={ws.refused_repeats}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--calls", type=int, default=30)
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    outdir = pathlib.Path("results/goal_probe/ab_workbench")
    outdir.mkdir(parents=True, exist_ok=True)
    out = a.out or (outdir / f"C_{a.task}.json")
    run(a.task, a.calls, a.budget, out)
