"""A/B arm B: LLM + executable evidence workbench (docs/iv/ab-workbench-prereg.md).

Minimal coding-agent variant: deterministic code owns stepping/legality/trace
recording/board parsing/nav; the LLM owns hypotheses, temporary
representations, experiment choice and its own notebook, and can interrogate
the RAW recorded trace with its own python.  Same qwen3.8:27b/ollama/params
as the frozen F60 baseline (num_predict 900 for code room; disclosed).

Usage:
  python scripts/workbench_agent.py --task RemoteToggle --calls 30 --budget 400
  python scripts/workbench_agent.py --task dc22 --calls 30 --budget 700
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import pathlib
import sys
import time
import urllib.request

sys.path.insert(0, "src")
import numpy as np

MODEL = "qwen3.8:27b"
TELEMETRY = []


def call_model(prompt):
    body = json.dumps({"model": MODEL, "prompt": prompt, "stream": False,
                       "think": False,
                       "options": {"temperature": 0.7, "top_p": 0.8,
                                   "num_predict": 900, "num_ctx": 8192}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    TELEMETRY.append({"wall_s": round(time.time() - t0, 1),
                      "prompt_tok": d.get("prompt_eval_count"),
                      "gen_tok": d.get("eval_count")})
    return d.get("response", "")


def extract_json(text):
    i = text.find("{")
    while i != -1:
        depth = 0
        for j in range(i, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[i:j + 1])
                    except json.JSONDecodeError:
                        break
        i = text.find("{", i + 1)
    return None


class Done(Exception):
    pass


# ------------------------------------------------------------------ env adapters
class MockEnvAdapter:
    """MF-mock -> arcengine-ish interface (int aids)."""

    def __init__(self, game):
        self.g = game

    def reset(self):
        return self.g.reset()

    def step(self, aid):
        return self.g.step(int(aid))


def make_env(task):
    if task == "dc22":
        from arc_agi import Arcade, OperationMode
        arc = Arcade(operation_mode=OperationMode.OFFLINE)
        card = arc.open_scorecard(tags=["ab-workbench"])
        env = arc.make("dc22", scorecard_id=card)

        class ArcAdapter:
            def reset(self):
                return env.reset()

            def step(self, aid):
                from arcengine import GameAction
                return env.step(GameAction.from_id(int(aid)))
        return ArcAdapter()
    from arc_intervene import actv_mocks as V
    from arc_intervene import cons_mocks as U
    game = {"CondPassage": V.CondPassage, "RemoteToggle": U.RemoteToggle,
            "ChainLevel": U.ChainLevel}[task]()
    return MockEnvAdapter(game)


# ------------------------------------------------------------------ recorder core
class Core:
    def __init__(self, env, budget, log):
        self.env = env
        self.budget = budget
        self.log = log
        self.actions = 0
        self.levels = 0
        self.resets = 0
        self.trace = []            # {i, action, state, levels, changes}
        self.grids = []
        self.win = False
        fr = env.reset()
        self._absorb(None, fr)

    def grid(self):
        return self.grids[-1]

    def _absorb(self, aid, fr):
        G = np.asarray(fr.frame[-1], dtype=np.int16)
        changes = []
        if self.grids and self.grids[-1].shape == G.shape:
            ys, xs = np.where(self.grids[-1] != G)
            changes = [(int(y), int(x), int(self.grids[-1][y, x]), int(G[y, x]))
                       for y, x in zip(ys.tolist(), xs.tolist())]
        self.grids.append(G)
        st = str(fr.state)
        lv = int(fr.levels_completed)
        self.trace.append({"i": len(self.trace), "action": aid, "state": st,
                           "levels": lv, "changes": changes})
        if lv > self.levels:
            self.levels = lv
        if "WIN" in st:
            self.win = True
            raise Done("WIN")
        return st

    def step(self, aid):
        if self.actions >= self.budget:
            raise Done("BUDGET")
        self.actions += 1
        fr = self.env.step(aid)
        st = self._absorb(int(aid), fr)
        if "GAME_OVER" in st:
            self.reset(forced=True)
            return "GAME_OVER (auto-reset done)"
        return st

    def reset(self, forced=False):
        self.resets += 1
        fr = self.env.reset()
        self._absorb("reset", fr)
        return "reset done"

    # mover estimate: colour that displaces 1 cell in the acted direction
    def mover_guess(self):
        votes = collections.Counter()
        for t in self.trace:
            if not isinstance(t.get("action"), int) or len(t["changes"]) < 2:
                continue
            for (y1, x1, a0, a1) in t["changes"]:
                for (y2, x2, b0, b1) in t["changes"]:
                    if (y1, x1) != (y2, x2) and b1 == a0 \
                            and abs(y1 - y2) + abs(x1 - x2) == 1:
                        votes[a0] += 1
        return votes.most_common(1)[0][0] if votes else None

    def mover_pos(self):
        m = self.mover_guess()
        if m is None:
            return None, None
        w = np.argwhere(self.grid() == m)
        return (m, (int(w[0][0]), int(w[0][1]))) if len(w) == 1 else (m, None)

    def path_to(self, cell, cap=30):
        m, p = self.mover_pos()
        if p is None:
            return "no unique mover known yet - use execute to learn moves first"
        G = self.grid()
        H, W = G.shape
        # passable = values the mover has been observed standing on + target
        stood = set()
        for i, t in enumerate(self.trace):
            for (y, x, a0, a1) in t["changes"]:
                if a1 == m and a0 != m:
                    stood.add(a0)
        stood |= {0}
        dirvec = self._dirvec()
        if not dirvec:
            return "no learned action directions yet"
        prev = {p: None}
        q = collections.deque([p])
        tgt = tuple(cell)
        while q:
            cur = q.popleft()
            if cur == tgt:
                break
            for aid, (dy, dx) in dirvec.items():
                n = (cur[0] + dy, cur[1] + dx)
                if n in prev or not (0 <= n[0] < H and 0 <= n[1] < W):
                    continue
                if int(G[n]) in stood or n == tgt:
                    prev[n] = (cur, aid)
                    q.append(n)
        if tgt not in prev:
            return f"no known-passable route to {tgt} (passable values so far: {sorted(stood)})"
        seq = []
        cur = tgt
        while prev[cur] is not None:
            cur, aid = prev[cur]
            seq.append(aid)
        seq.reverse()
        seq = seq[:cap]
        outs = []
        for aid in seq:
            outs.append(self.step(aid))
        m2, p2 = self.mover_pos()
        return f"walked {len(seq)} steps toward {tgt}; mover now at {p2}; last state {outs[-1] if outs else '-'}"

    def _dirvec(self):
        vec = {}
        for t in self.trace:
            aid = t.get("action")
            if not isinstance(aid, int):
                continue
            m = None
            for (y1, x1, a0, a1) in t["changes"]:
                for (y2, x2, b0, b1) in t["changes"]:
                    if (y1, x1) != (y2, x2) and b1 == a0 \
                            and abs(y1 - y2) + abs(x1 - x2) == 1:
                        vec.setdefault(aid, (y2 - y1, x2 - x1))
        return vec

    def auth_state(self):
        m, p = self.mover_pos()
        return (f"AUTHORITATIVE STATE (deterministic perception - if your "
                f"notes disagree, THIS wins): mover colour {m} at {p}; "
                f"actions used {self.actions}/{self.budget}; "
                f"levels {self.levels}; resets {self.resets}")

    def board_text(self):
        G = self.grid()
        rows = ["".join(f"{int(v):X}" if v < 16 else "?" for v in r) for r in G]
        vals = sorted(set(int(v) for v in np.unique(G)))
        return ("board (hex digits per cell, row 0 top):\n" + "\n".join(rows)
                + f"\nvalues present: {vals}\n" + self.auth_state())


# ------------------------------------------------------------------ python tool
def run_python(code, core):
    buf = io.StringIO()
    safe_builtins = {k: __builtins__[k] if isinstance(__builtins__, dict)
                     else getattr(__builtins__, k)
                     for k in ("len", "range", "min", "max", "sum", "sorted",
                               "set", "list", "dict", "tuple", "enumerate",
                               "zip", "abs", "any", "all", "map", "filter",
                               "repr", "str", "int", "float", "bool", "print")}
    env = {"__builtins__": safe_builtins,
           "trace": core.trace, "grids": np.stack(core.grids),
           "np": np, "Counter": collections.Counter}
    import contextlib
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<wb>", "exec"), env)   # noqa: S102 - local sandboxed scratchpad
    except Exception as e:                             # noqa: BLE001
        return f"python error: {type(e).__name__}: {e}\n{buf.getvalue()[:1500]}"
    out = buf.getvalue()
    return out[:2000] if out else "(no output - use print())"


# ------------------------------------------------------------------ agent loop
INSTR = """You are a scientist-agent playing an UNFAMILIAR deterministic grid game. Nobody knows its rules.
You control everything through ONE tool call per turn. Reply with ONLY one JSON object.

Tools:
{"tool":"execute","actions":[..]}        - 1 to 5 actions from {1,2,3,4}; you get per-step change reports.
{"tool":"path_to","cell":[y,x]}          - deterministic walk toward a cell over known-passable ground.
{"tool":"python","code":"..."}           - run analysis code over the FULL recorded evidence. Variables:
    trace  = list of {i, action, state, levels, changes:[(y,x,v_before,v_after),..]} for every step so far
    grids  = numpy array (T,H,W) of every board seen;  np, Counter available. print() your findings.
{"tool":"note","known":[..],"hypotheses":[..],"rejected":[..],"unresolved":[..],"plan":".."}
                                         - REPLACE your notebook sections (they persist; conversation does not).
{"tool":"reset"}                         - restart the episode (persistent effects may reset).
{"tool":"stop"}                          - only when you are certain nothing more can be done.

Discipline:
- The AUTHORITATIVE STATE line is deterministic perception. Never rely on a remembered position;
  if your notebook disagrees with it, your notebook is wrong. Do not store positions in notes.
- Normal loop: query/inspect -> decide -> EXECUTE 1-5 actions -> observe. Pure analysis turns are
  the exception, allowed only right after a query that changes your next experiment. You may take
  AT MOST 2 consecutive turns without environment actions.
- The board digits are colours, hex. Learn what your actions do first.
- Interrogate the trace yourself: which cells change, when, correlated with what? Do not guess.
- A hypothesis in your notebook must cite supporting step indices, contradicting ones if any, and ONE next discriminating test.
- Before relying on a mechanism, run a python query looking for counterexamples in trace.
- Invent any temporary representation you like in python (conjunctions, remote links, phases).
- Prefer 1-5 action probes; convert confirmed mechanisms into goal progress (levels) quickly.
"""


def run(task, calls, budget, out_path):
    env = make_env(task)
    log_lines = []

    def log(*a):
        s = " ".join(str(x) for x in a)
        log_lines.append(s)
        print(s, flush=True)

    core = Core(env, budget, log)
    notebook = {"known": [], "hypotheses": [], "rejected": [],
                "unresolved": [], "plan": ""}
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
                         f"{noact_streak} consecutive turns without acting. "
                         "You MUST now reply with execute, path_to, or reset "
                         "(state the reason inside your plan next time).\n"
                         ) if forced else ""
            prompt = (INSTR + "\n== YOUR NOTEBOOK ==\n" + nb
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
            if obj is None:
                result = "invalid reply; nothing executed"
            else:
                tool = obj.get("tool")
                try:
                    if tool == "execute":
                        acts = [int(a) for a in obj.get("actions", [])][:5]
                        outs = []
                        for aid in acts:
                            pre = len(core.trace)
                            st = core.step(aid)
                            ch = core.trace[-1]["changes"] \
                                if core.trace[-1]["action"] == aid else []
                            outs.append(f"a{aid}: state={st}; changes={ch}")
                        result = "\n".join(outs) or "no actions given"
                    elif tool == "path_to":
                        result = core.path_to(obj.get("cell", [0, 0]))
                    elif tool == "python":
                        result = run_python(obj.get("code", ""), core)
                    elif tool == "note":
                        for k in ("known", "hypotheses", "rejected",
                                  "unresolved"):
                            if k in obj:
                                notebook[k] = [str(x) for x in obj[k]][:14]
                        if "plan" in obj:
                            notebook["plan"] = str(obj["plan"])[:400]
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
            else:
                noact_streak += 1
                if forced:
                    forced_violations += 1
                    result += ("\n(You were required to act this turn and "
                               "did not - execute/path_to/reset next turn.)")
            transcript.append({"call": c + 1, "resp": resp[:2000],
                               "tool": obj, "result": result[:2500],
                               "actions": core.actions, "acted": acted,
                               "forced": forced})
            last_results.append((c + 1, result[:2500]))
            if stop:
                break
    except Done as d:
        log(f"DONE: {d}")
    res = {"task": task, "arm": "workbench", "win": core.win,
           "levels": core.levels, "actions": core.actions,
           "resets": core.resets, "calls": len(transcript),
           "act_ratio": round(core.actions / max(1, len(transcript)), 2),
           "acted_turns": sum(1 for t in transcript if t.get("acted")),
           "forced_violations": forced_violations,
           "notebook": notebook,
           "telemetry": TELEMETRY,
           "tokens": sum(t.get("gen_tok") or 0 for t in TELEMETRY)
           + sum(t.get("prompt_tok") or 0 for t in TELEMETRY),
           "wall_s": round(sum(t["wall_s"] for t in TELEMETRY), 1),
           "transcript": transcript}
    pathlib.Path(out_path).write_text(json.dumps(res, indent=1))
    log(f"saved {out_path}: win={core.win} levels={core.levels} "
        f"actions={core.actions} calls={len(transcript)}")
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
    out = a.out or (outdir / f"B_{a.task}.json")
    run(a.task, a.calls, a.budget, out)
