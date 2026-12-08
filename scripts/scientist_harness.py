"""F58: scientist harness for a frozen local LLM (2026-09-01).

One coherent redesign of the F57 loop around qwen3.8:27b's demonstrated strengths:
the model reasons ONLY at high-value semantic decision points in a FRESH context each
call; deterministic code owns memory integrity, experiment execution, action legality,
repetition prevention, causal summarisation and bookkeeping.

    environment -> causal observer -> structured memory -> fresh-context scientist call
    -> high-level experiment/subgoal -> deterministic executor -> causal verifier
    -> memory auto-update -> next fresh-context call

Everything is local (ollama + RAM/JSON); no internet, no game source, no encoded answers.

Usage:
  OPERATION_MODE=OFFLINE python scripts/scientist_harness.py --mock harness   # det. self-test
  OPERATION_MODE=OFFLINE python scripts/scientist_harness.py --mock llm       # model chain test
  OPERATION_MODE=OFFLINE python scripts/scientist_harness.py --game dc22 --arm A|B
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import re
import sys
import time
import urllib.request

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
import numpy as np

from llm_tool_agent import Executor, KEYS, Done

MODEL = "qwen3.8:27b"


# ===================================================================== structured memory
class Memory:
    def __init__(self):
        self.facts = []            # {id, text, evidence}
        self.effects = []          # {id, cell, colour, action, consequence, repeats, last_exp}
        self.control = {}          # filled from executor (vectors, movers, unavailable)
        self.goals = []            # ranked strings (model-proposed)
        self.hypotheses = []       # {id, text, status}
        self.rejected = []         # {id, text, reason}
        self.experiments = []      # {id, tool, args, prediction, result, new_fact}
        self.unresolved = []
        self.strategy = ""
        self.progress = []         # notable progress notes
        self._fid = 0; self._eid = 0; self._xid = 0

    def add_fact(self, text, evidence):
        self._fid += 1
        f = {"id": f"F{self._fid}", "text": text, "evidence": evidence}
        self.facts.append(f); return f

    def add_effect(self, cell, colour, consequence, exp_id):
        for e in self.effects:                       # dedupe by cell
            if e["cell"] == cell:
                e["repeats"] += 1; e["last_exp"] = exp_id
                return e, False
        self._eid += 1
        e = {"id": f"C{self._eid}", "cell": cell, "colour": colour, "action": "click",
             "consequence": consequence, "repeats": 1, "last_exp": exp_id}
        self.effects.append(e); return e, True

    def add_exp(self, tool, args, prediction, result, new_fact):
        self._xid += 1
        x = {"id": f"E{self._xid}", "tool": tool, "args": args, "prediction": prediction,
             "result": result[:700], "new_fact": new_fact}
        self.experiments.append(x); return x


# ===================================================================== stable references (F58 fix 2)
class Refs:
    """Stable generic object references.  Labels (T1, T2, ...) are assigned at first sighting
    and re-resolved each board update by (same colour, nearest anchor, similar size) matching.
    A reference never silently redirects: it is either resolved, AMBIGUOUS, or NOT VISIBLE."""

    def __init__(self):
        self.reg = {}
        self._n = 0

    def update(self, comps):
        used = set()
        for lab, r in self.reg.items():
            cands = []
            for i, c in enumerate(comps):
                if i in used or c["colour"] != r["colour"]:
                    continue
                if abs(c["size"] - r["size"]) > 0.3 * max(c["size"], r["size"]) + 2:
                    continue
                d = abs(c["centroid"][0] - r["anchor"][0]) + abs(c["centroid"][1] - r["anchor"][1])
                cands.append((d, i))
            cands.sort()
            if cands and cands[0][0] <= 30:
                amb = len(cands) > 1 and cands[1][0] - cands[0][0] <= 4
                i = cands[0][1]; used.add(i)
                r.update(anchor=comps[i]["centroid"], size=comps[i]["size"],
                         visible=True, comp=comps[i], ambiguous=amb)
            else:
                r["visible"] = False; r["comp"] = None; r["ambiguous"] = False
        for i, c in enumerate(comps):
            if i not in used:
                self._n += 1
                self.reg[f"T{self._n}"] = {"colour": c["colour"], "size": c["size"],
                                           "anchor": c["centroid"], "visible": True,
                                           "comp": c, "ambiguous": False}

    def resolve(self, lab):
        """-> (comp, error_string).  Never silently redirects."""
        r = self.reg.get(str(lab).strip())
        if r is None:
            return None, f"unknown reference '{lab}' - use a T-label from the board table"
        if not r["visible"]:
            return None, f"{lab} (colour {r['colour']}, last seen near {r['anchor']}) is NOT VISIBLE on the current board"
        if r["ambiguous"]:
            return None, f"{lab} is AMBIGUOUS right now (several similar colour-{r['colour']} objects nearby); use board coordinates \"(y,x)\" as the ref instead"
        return r["comp"], None


# ===================================================================== tool layer
class Tools:
    """High-level experiments over the F57 executor; every run is recorded and causally
    summarised.  Legality / inertness / known-vector bookkeeping is enforced here."""

    def __init__(self, ex: Executor, mem: Memory, log):
        self.ex = ex; self.mem = mem; self.log = log
        self.inert_cells = set()          # (cell) with confirmed no residual
        self.sterile_streak = 0           # experiments since the last new fact
        self.refs = Refs()

    # ---- helpers
    def _avail(self):
        return sorted(int(getattr(a, "value", a)) for a in self.ex.fr.available_actions)

    def _record(self, tool, args, prediction, result, discovered, outcome=None):
        if outcome is None:
            outcome = "EXECUTED_EFFECT_FOUND" if discovered else "EXECUTED_NO_EFFECT"
        x = self.mem.add_exp(tool, args, prediction, result, bool(discovered))
        x["outcome"] = outcome
        if outcome.startswith("EXECUTED"):
            self.sterile_streak = 0 if discovered else self.sterile_streak + 1
        return x

    def _refuse(self, tool, args, reason, outcome):
        """FIX 1 invariant: a suppressed/refused proposal becomes canonical evidence
        visible in the next briefing, even though no environment action was spent."""
        self._record(tool, args, args.get("prediction", ""), reason, False, outcome)
        return reason

    def _residual(self, report):
        return "ACTION-CONDITIONED" in report

    def _mover_pos(self):
        G = self.ex.grid()
        for c in self.ex.comps(G):
            if c["colour"] in self.ex.mover_colours:
                return c["centroid"]
        return None

    def board_summary(self):
        self.ex.look()                                   # refresh executor tables too
        G = self.ex.grid()
        comps = self.ex.comps(G)[:22]
        self.refs.update(comps)
        avail = self._avail()
        lines = [f"board {G.shape[1]}x{G.shape[0]}, background colour {self.ex.bg(G)}, "
                 f"available action ids {avail} (1=up 2=down 3=left 4=right 6=click)",
                 f"levels completed: {self.ex.levels}; actions used {self.ex.actions}/{self.ex.budget}; deaths {self.ex.deaths}",
                 "objects (stable reference: colour, size, centre):"]
        shown = 0
        for lab, r in self.refs.reg.items():
            if not r["visible"] or shown >= 22:
                continue
            shown += 1
            tags = []
            if r["colour"] in self.ex.mover_colours:
                tags.append("moves under your keys")
            for e in self.mem.effects:
                if r["comp"] and tuple(e["cell"]) in {tuple(c) for c in r["comp"]["cells"]}:
                    tags.append(f"known effect {e['id']}")
            cy, cx = r["anchor"]
            if (int(cy), int(cx)) in self.inert_cells or any(
                    (int(c[0]), int(c[1])) in self.inert_cells for c in (r["comp"]["cells"][len(r["comp"]["cells"])//2:1+len(r["comp"]["cells"])//2] if r["comp"] else [])):
                tags.append("click known inert")
            lines.append(f"  {lab}: colour {r['colour']}, {r['size']}px, centre {tuple(int(v) for v in r['anchor'])}"
                         + (f"  [{'; '.join(tags)}]" if tags else ""))
        if self.ex.vec:
            lines.append(f"learned key steps (dy,dx): { {k: list(v) for k, v in sorted(self.ex.vec.items())} }")
        return "\n".join(lines)

    # ---- experiments (env cost > 0)
    def survey_action_channels(self, args):
        out = self.ex.survey_keys()
        if out.startswith("survey_keys already done"):
            return self._refuse("survey_action_channels", args, out, "NOT_EXECUTED_DUPLICATE")
        vec = dict(self.ex.vec)
        disc = bool(vec)
        if disc:
            self.mem.control["key_vectors"] = {k: list(v) for k, v in vec.items()}
            self.mem.control["mover_colours"] = sorted(self.ex.mover_colours)
        self.mem.control["available_actions"] = self._avail()
        self._record("survey_action_channels", args, "", out, disc)
        return out

    def survey_interactive_objects(self, args):
        """click one representative cell of EVERY component (per colour, up to 4 components,
        preferring distinct positions) - separates same-colour instances mechanically."""
        pre = self.ex.survey_used[("clicks", self.ex.levels)] if hasattr(self.ex, "survey_used") else 0
        G = self.ex.grid()
        bg = self.ex.bg(G)
        per_colour = {}
        for o in self.ex.comps(G):
            per_colour.setdefault(o["colour"], []).append(o)
        lines = []
        discovered = []
        for colour, comps in per_colour.items():
            if colour == bg:
                continue
            for o in comps[:4]:
                y, x = (int(v) for v in o["cells"][len(o["cells"]) // 2])
                if (y, x) in self.inert_cells or colour in self.ex.mover_colours:
                    continue
                if any(tuple(eff["cell"]) == (y, x) for eff in self.mem.effects):
                    continue                     # known effect cell: do not re-trigger during surveys
                r = self.ex.click_at(x, y)
                if self._residual(r):
                    e, new = self.mem.add_effect((y, x), colour, r.split("ACTION-CONDITIONED: ")[1][:220], f"E{self.mem._xid+1}")
                    if new:
                        f = self.mem.add_fact(f"clicking cell {(y,x)} (colour {colour}) has a repeatable action-conditioned effect: {e['consequence'][:120]}", e["id"])
                        discovered.append(e["id"])
                elif "no visible change" in r or "only expected ambient" in r:
                    self.inert_cells.add((y, x))
                lines.append(f"[colour {colour} @ {(y,x)}] {r}")
                if self.ex.actions >= self.ex.budget - 2:
                    break
        out = "\n".join(lines) or "nothing new to click"
        self._record("survey_interactive_objects", args, "", out, discovered)
        return out

    def test_object(self, args):
        eid_or_obj = args.get("object")
        cell, err = self._resolve_cell(eid_or_obj)
        if cell is None:
            return self._refuse("test_object", args, err, "NOT_EXECUTED_INVALID_REFERENCE")
        if cell in self.inert_cells:
            return self._refuse("test_object", args,
                                f"REFUSED: clicking {eid_or_obj} (cell {cell}) is already known inert - clicking it again "
                                f"cannot produce new evidence. Choose a DIFFERENT object or experiment.",
                                "NOT_EXECUTED_ALREADY_KNOWN_INERT")
        r = self.ex.click_at(cell[1], cell[0])
        disc = []
        if self._residual(r):
            e, new = self.mem.add_effect(cell, int(self.ex.grid()[cell]) if 0 else -1, r.split("ACTION-CONDITIONED: ")[1][:220], f"E{self.mem._xid+1}")
            if new:
                self.mem.add_fact(f"clicking cell {cell} has an action-conditioned effect: {e['consequence'][:120]}", e["id"])
            disc.append(e["id"])
        elif "no visible change" in r:
            self.inert_cells.add(cell)
        self._record("test_object", args, args.get("prediction", ""), r, disc)
        return r

    def repeat_test(self, args):
        e = self._effect(args.get("effect"))
        if e is None:
            return self._refuse("repeat_test", args,
                                "unknown effect id; known effects: " + ", ".join(x["id"] for x in self.mem.effects),
                                "NOT_EXECUTED_INVALID_REFERENCE")
        n = min(int(args.get("n", 2)), 3)
        outs = []
        for i in range(n):
            r = self.ex.click_at(e["cell"][1], e["cell"][0])
            outs.append(f"repeat {i+1}: {r}")
        consistent = all(self._residual(o) for o in outs)
        out = "\n".join(outs) + f"\n=> effect {e['id']} is {'REPEATABLE' if consistent else 'NOT consistently repeatable'}"
        if consistent:
            self.mem.add_fact(f"effect {e['id']} at {e['cell']} is repeatable ({n}x)", e["id"])
        self._record("repeat_test", args, args.get("prediction", ""), out, consistent)
        return out

    def toggle_then_test(self, args):
        """THE exploitation primitive: measure a capability, trigger a known effect, measure
        again, report the delta.  test: 'movement' or 'reachability:<obj id>'."""
        e = self._effect(args.get("effect"))
        test = str(args.get("test", "movement"))
        if e is None:
            return self._refuse("toggle_then_test", args,
                                "unknown effect id; known effects: " + ", ".join(x["id"] for x in self.mem.effects),
                                "NOT_EXECUTED_INVALID_REFERENCE")
        pre, ref = self._measure(test)
        r = self.ex.click_at(e["cell"][1], e["cell"][0])
        post, _ = self._measure(test, ref)
        delta = "NO DIFFERENCE" if pre == post else f"CHANGED:\n  before: {pre}\n  after:  {post}"
        out = f"trigger {e['id']} -> {r[:160]}\ntest '{test}': {delta}"
        disc = pre != post
        if disc:
            self.mem.add_fact(f"triggering {e['id']} changes '{test}': {pre} -> {post}", e["id"])
        if disc and "NONE" in pre and "found" in post and ref is not None:
            # a route that did not exist now exists: complete the causal chain by walking it
            tgt = self._locate(*ref)
            if tgt is not None:
                self.ex.look()
                oid = next((i for i, o in self.ex.objs.items() if o["centroid"] == tgt["centroid"]), None)
                if oid is not None:
                    walk = self._walk(oid)
                    out += f"\nfollow-up: walking the newly open route -> {walk[:200]}"
                    if "arrived" in walk:
                        self.mem.add_fact(f"after triggering {e['id']}, the colour-{ref[0]} target became reachable and was reached", e["id"])
        self._record("toggle_then_test", args, args.get("prediction", ""), out, disc)
        return out

    def _locate(self, colour, near):
        """nearest current component of `colour` to a remembered centroid - a stable physical
        referent that survives object-id shifts between frames."""
        best = None
        for c in self.ex.comps(self.ex.grid()):
            if c["colour"] != colour:
                continue
            d = abs(c["centroid"][0] - near[0]) + abs(c["centroid"][1] - near[1])
            if best is None or d < best[0]:
                best = (d, c)
        return best[1] if best else None

    def _measure(self, test, ref=None):
        if test.startswith("reachability"):
            if ref is None:
                tgt = test.split(":", 1)[1].strip() if ":" in test else ""
                o, err = self._resolve_comp(tgt)
                if o is None:
                    return f"target {tgt}: {err}", None
                ref = (o["colour"], o["centroid"])
            o = self._locate(*ref)
            if o is None:
                return f"target (colour {ref[0]} near {ref[1]}) not on board", ref
            me = self._mover_pos()
            if me is None or not self.ex.vec:
                return "no known mover", ref
            path = self.ex._bfs(self.ex.grid(), me, o["centroid"], set())
            return f"route to colour-{ref[0]} target at {o['centroid']}: {'found, length ' + str(len(path)) if path else 'NONE'}", ref
        # movement: which keys currently move the mover (1 press + undo where possible)
        ref = None
        moved = []
        for k in sorted(self.ex.vec):
            G0, G1, note = self.ex.step(k)
            if (G0 != G1).any():
                moved.append(k)
                opp = {1: 2, 2: 1, 3: 4, 4: 3}.get(k)
                if opp in self.ex.vec:
                    self.ex.step(opp)
            if note:
                break
        return f"keys that move things: {moved}", None

    def _walk_cell(self, cell):
        """BFS-walk the controlled object to a raw cell with per-step verification."""
        me = self._mover_pos()
        if me is None or not self.ex.vec:
            return "no known key-controlled object yet"
        path = self.ex._bfs(self.ex.grid(), me, tuple(cell), set())
        if not path:
            return f"no open route from {me} to {tuple(cell)}"
        for aid in path[:40]:
            G0, G1, note = self.ex.step(aid)
            if note:
                return f"stopped: {note.strip()}"
            if (G0 == G1).all():
                return f"blocked en route at {self._mover_pos()}"
        return f"arrived near {tuple(cell)} at {self._mover_pos()}"

    def _walk(self, oid):
        """move next to obj `oid`, then continue ONTO its centre (coverage-style goals)."""
        r = self.ex.move_to(oid)
        if "arrived" not in r:
            return r
        o = self.ex.objs.get(oid)
        for _ in range(8):
            me = self._mover_pos()
            if me is None or o is None:
                break
            dy = o["centroid"][0] - me[0]; dx = o["centroid"][1] - me[1]
            if abs(dy) + abs(dx) <= 1:
                break
            cand = sorted(self.ex.vec.items(), key=lambda kv: abs(dy - kv[1][0]) + abs(dx - kv[1][1]))
            G0, G1, note = self.ex.step(cand[0][0])
            if note or (G0 == G1).all():
                break
        return r + " (continued onto the target centre)"

    def test_reachability(self, args):
        o, err = self._resolve_comp(args.get("target", ""))
        if o is None:
            return self._refuse("test_reachability", args, err, "NOT_EXECUTED_INVALID_REFERENCE")
        self.ex.look()
        oid = next((i for i, oo in self.ex.objs.items() if oo["centroid"] == o["centroid"]), None)
        if oid is None:
            return self._refuse("test_reachability", args, "target not addressable right now", "NOT_EXECUTED_INVALID_REFERENCE")
        me = self._mover_pos()
        if me is None or not self.ex.vec:
            return "no known key-controlled object yet - survey_action_channels first"
        path = self.ex._bfs(self.ex.grid(), me, o["centroid"], set())
        if not path:
            out = f"no open route from {me} to obj{oid} at {o['centroid']} on the current board"
            self._record("test_reachability", args, args.get("prediction", ""), out, False)
            return out
        r = self._walk(oid)
        arrived = "arrived" in r
        out = f"route found (length {len(path)}); walk result: {r}"
        if arrived:
            self.mem.add_fact(f"obj{oid} at {o['centroid']} is reachable (walked there)", f"E{self.mem._xid+1}")
        self._record("test_reachability", args, args.get("prediction", ""), out, arrived)
        return out

    def explore_region(self, args):
        d = {"up": 1, "down": 2, "left": 3, "right": 4}.get(str(args.get("direction", "right")).lower(), 4)
        if d not in self.ex.vec:
            return f"direction not usable; learned keys: {sorted(self.ex.vec)}"
        n = min(int(args.get("budget", 10)), 15)
        blocked_at = None
        for i in range(n):
            G0, G1, note = self.ex.step(d)
            if note:
                break
            if (G0 == G1).all():
                blocked_at = self._mover_pos(); break
        out = f"walked {i+1} steps {args.get('direction')}; " + (f"blocked at {blocked_at}" if blocked_at else "not blocked")
        self._record("explore_region", args, "", out, False)
        return out

    def restore_baseline(self, args):
        r = self.ex.reset()
        self._record("restore_baseline", args, "", r, False)
        return r

    # ---- F59: bounded multi-step experiment programs
    MAX_PROG_STEPS = 24
    MAX_PROG_ACTIONS = 80

    def run_program(self, args):
        """Execute one bounded experiment program: a short list of primitive steps, expanded and
        verified stepwise.  Fixed generic abort rules: level progress / WIN, death, a NEW causal
        effect (recorded first), a refused or failing step, or a known effect failing to fire
        (contradiction).  One compact summary is returned; canonical memory updates as usual."""
        steps = args.get("steps") or []
        # expand one level of repeat
        flat = []
        for st in steps:
            if not isinstance(st, dict):
                continue
            if st.get("op") == "repeat":
                body = [b for b in (st.get("body") or []) if isinstance(b, dict)]
                for _ in range(min(int(st.get("n", 2)), 6)):
                    flat.extend(body)
            else:
                flat.append(st)
        if not flat:
            return self._refuse("run_program", args, "empty or unparseable program", "NOT_EXECUTED_INVALID_REFERENCE")
        flat = flat[: self.MAX_PROG_STEPS]
        a0 = self.ex.actions
        lv0 = self.ex.levels
        n_eff0 = len(self.mem.effects)
        lines = []
        abort = None
        for i, st in enumerate(flat):
            if self.ex.actions - a0 >= self.MAX_PROG_ACTIONS:
                abort = "action cap reached"; break
            op = str(st.get("op", ""))
            try:
                if op == "click":
                    cell, err = self._resolve_cell(st.get("ref"))
                    if cell is None:
                        abort = f"step {i+1} click: {err}"; break
                    if cell in self.inert_cells:
                        abort = f"step {i+1} click {st.get('ref')}: known inert - program assumption invalid"; break
                    known = any(tuple(e["cell"]) == tuple(cell) for e in self.mem.effects)
                    r = self.ex.click_at(cell[1], cell[0])
                    lines.append(f"{i+1}. click {st.get('ref')}: {r[:120]}")
                    if "ACTION-CONDITIONED" in r and not known:
                        e, new = self.mem.add_effect(tuple(cell), int(self.ex.grid()[cell]), r.split("ACTION-CONDITIONED: ")[1][:200], f"E{self.mem._xid+1}")
                        if new:
                            self.mem.add_fact(f"clicking cell {tuple(cell)} has an action-conditioned effect: {e['consequence'][:110]}", e["id"])
                            abort = f"NEW causal effect {e['id']} discovered - stopping for evaluation"; break
                    if known and "ACTION-CONDITIONED" not in r:
                        abort = f"step {i+1}: known effect at {cell} did NOT fire - contradiction"; break
                elif op == "press":
                    r = self.ex.press(int(st.get("action", 0)), min(int(st.get("n", 1)), 8))
                    lines.append(f"{i+1}. press {st.get('action')}x{st.get('n',1)}: {r.splitlines()[-1][:110]}")
                    if "not available" in r:
                        abort = f"step {i+1}: {r[:90]}"; break
                elif op == "observe":
                    G = self.ex.grid()
                    lines.append(f"{i+1}. observe: " + "; ".join(
                        f"{lab}:{r['size']}px@{tuple(int(v) for v in r['anchor'])}"
                        for lab, r in list(self.refs.reg.items())[:8] if r["visible"]))
                    self.refs.update(self.ex.comps(G))
                elif op == "move_to":
                    o, err = self._resolve_comp(st.get("ref"))
                    if o is None:
                        abort = f"step {i+1} move_to: {err}"; break
                    self.ex.look()
                    oid = next((k for k, oo in self.ex.objs.items() if oo["centroid"] == o["centroid"]), None)
                    r = self._walk(oid) if oid is not None else self._walk_cell(o["centroid"])
                    lines.append(f"{i+1}. move_to {st.get('ref')}: {r[:110]}")
                elif op == "test_reachability":
                    pre, ref = self._measure(f"reachability:{st.get('ref')}")
                    lines.append(f"{i+1}. reachability {st.get('ref')}: {pre[:110]}")
                elif op == "measure":
                    pre, _ = self._measure(str(st.get("test", "movement")))
                    lines.append(f"{i+1}. measure {st.get('test','movement')}: {str(pre)[:110]}")
                else:
                    abort = f"step {i+1}: unknown op '{op}'"; break
            except Done:
                raise
            except Exception as e:                              # noqa: BLE001
                abort = f"step {i+1} error: {type(e).__name__}: {e}"; break
            if self.ex.levels > lv0:
                abort = "LEVEL PROGRESS - stopping"; break
        used = self.ex.actions - a0
        out = (f"program ran {len(lines)}/{len(flat)} steps, {used} env actions"
               + (f"; ABORTED: {abort}" if abort else "; completed") + "\n" + "\n".join(lines[-12:]))
        disc = len(self.mem.effects) > n_eff0 or self.ex.levels > lv0
        self._record("run_program", {"steps": f"{len(flat)} steps"}, args.get("prediction", ""), out, disc)
        return out

    # ---- zero-cost inspection
    def show_experiment(self, args):
        xid = str(args.get("id", ""))
        for x in self.mem.experiments:
            if x["id"] == xid:
                return json.dumps(x, default=str)
        return "unknown experiment id"

    def show_object(self, args):
        o, err = self._resolve_comp(args.get("id", ""))
        return json.dumps({k: v for k, v in o.items() if k != "cells"}, default=str) if o else str(err)

    def show_effects(self, args):
        return json.dumps(self.mem.effects, default=str)

    def _effect(self, ref):
        for e in self.mem.effects:
            if e["id"] == str(ref).strip():
                return e
        return None

    def _resolve_comp(self, ref):
        """-> (component, err). Stable T-labels via the registry; (y,x) coordinates as shown on the
        board resolve to the component at/nearest that cell (or the cell itself for movement);
        live objN for the baseline."""
        r = str(ref).strip()
        m = re.fullmatch(r"[\(\[]?\s*(\d+)\s*,\s*(\d+)\s*[\)\]]?", r)
        if m:
            y, x = int(m.group(1)), int(m.group(2))
            G = self.ex.grid()
            if not (0 <= y < G.shape[0] and 0 <= x < G.shape[1]):
                return None, f"coordinates ({y},{x}) are off the board"
            for c in self.ex.comps(G):
                if (y, x) in {tuple(cc) for cc in c["cells"]}:
                    return c, None
            return {"colour": int(G[y, x]), "size": 1, "cells": [(y, x)],
                    "centroid": (y, x), "bbox": (y, x, y, x)}, None
        if r.startswith("T"):
            return self.refs.resolve(r)
        if r.lower().startswith("obj"):
            oid = int(re.sub(r"[^0-9]", "", r) or -1)
            self.ex.look()
            o = self.ex.objs.get(oid)
            return (o, None) if o else (None, f"unknown object '{ref}'")
        return None, f"unknown reference '{ref}'"

    def _resolve_cell(self, ref):
        e = self._effect(ref)
        if e:
            return tuple(e["cell"]), None
        o, err = self._resolve_comp(ref)
        if o:
            return tuple(int(v) for v in o["cells"][len(o["cells"]) // 2]), None
        return None, err


TOOL_MENU = """EXPERIMENT tools (cost env actions):
  survey_action_channels {}                     - learn what every non-click action does
  survey_interactive_objects {}                 - click each object component once, find responders
  test_object {"object": "T3" or "C1"}          - click one specific object/effect cell (T-labels from the board table)
  repeat_test {"effect": "C1", "n": 2}          - is a discovered effect repeatable?
  toggle_then_test {"effect": "C1", "test": "movement" | "reachability:T4"}
                                                - trigger a known effect, measure what CHANGED
  test_reachability {"target": "T4"}            - route-plan and walk to an object
  explore_region {"direction": "left", "budget": 10}
  restore_baseline {}                           - reset the level
  run_program {"steps": [...]}                  - ONE bounded multi-step experiment executed and
      verified stepwise. Step ops: {"op":"click","ref":"T5"|"C1"}, {"op":"press","action":1,"n":2},
      {"op":"observe"}, {"op":"move_to","ref":"T4" or "(32,22)"}, {"op":"test_reachability","ref":"T4"},
      {"op":"measure","test":"movement"}, {"op":"repeat","n":3,"body":[...]}. Max 24 steps.
      The harness aborts early on: level progress, death, a NEW causal effect, a known effect
      failing to fire (contradiction), or an invalid/inert step. Prefer ONE coherent program
      per call over many single probes.
INSPECTION tools (free): show_experiment {"id":"E3"}, show_object {"id":"T4"}, show_effects {}"""


# ===================================================================== scientist calls
TELEMETRY = []


def call_model(prompt, retries=1):
    body = json.dumps({"model": MODEL, "prompt": prompt, "stream": False, "think": False,
                       "options": {"temperature": 0.7, "top_p": 0.8,
                                   "num_predict": 600, "num_ctx": 8192}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    TELEMETRY.append({"wall_s": round(time.time() - t0, 1),
                      "prompt_tok": d.get("prompt_eval_count"), "gen_tok": d.get("eval_count"),
                      "prompt_s": round(d.get("prompt_eval_duration", 0) / 1e9, 1),
                      "gen_s": round(d.get("eval_duration", 0) / 1e9, 1)})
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


def briefing(mem: Memory, tools: Tools, phase, extra=""):
    b = ["You are the scientist controlling an agent in an UNFAMILIAR grid puzzle game. Nobody knows its rules.",
         "Deterministic software executes your chosen experiment and maintains the records below. Your job is",
         "semantic: explain the mechanics, choose the experiment or goal-directed strategy with the highest",
         "information or progress value, and exploit confirmed causal effects to complete levels.",
         "",
         "== CURRENT BOARD ==", tools.board_summary(), ""]
    if mem.control:
        b += ["== CONTROL MODEL (verified) ==", json.dumps(mem.control), ""]
    if mem.facts:
        b += ["== CONFIRMED FACTS ==" ] + [f"{f['id']}: {f['text']} [ev {f['evidence']}]" for f in mem.facts[-12:]] + [""]
    if mem.effects:
        b += ["== DISCOVERED CAUSAL EFFECTS =="] + [
            f"{e['id']}: click {tuple(e['cell'])} (colour {e['colour']}) -> {e['consequence'][:130]} (seen {e['repeats']}x)"
            for e in mem.effects] + [""]
    if mem.hypotheses:
        b += ["== ACTIVE HYPOTHESES =="] + [f"{h['id']}: {h['text']} [{h['status']}]" for h in mem.hypotheses[-8:]] + [""]
    if mem.rejected:
        b += ["== REJECTED (do not re-propose) =="] + [f"{h['id']}: {h['text'][:70]} - {h['reason'][:60]}" for h in mem.rejected[-6:]] + [""]
    rej = [x for x in mem.experiments if str(x.get("outcome", "")).startswith("NOT_EXECUTED")]
    if rej:
        b += ["== RECENTLY REFUSED PROPOSALS (canonical evidence - do NOT re-propose these) =="] + [
            f"{x['id']}: {x['tool']}{json.dumps({k: v for k, v in x['args'].items() if k != 'prediction'})[:60]} -> {x['outcome']}: {x['result'][:110]}"
            for x in rej[-6:]] + [""]
    if mem.experiments:
        b += ["== RECENT EXPERIMENTS =="] + [
            f"{x['id']}: {x['tool']}{json.dumps(x['args'])[:60]} -> {x['result'][:160]}{' [NEW FACT]' if x['new_fact'] else ''}"
            for x in mem.experiments if not str(x.get("outcome","")).startswith("NOT_EXECUTED")][-3:] + [""]
    if mem.goals:
        b += ["== CANDIDATE GOALS (ranked) =="] + [f"{i+1}. {g}" for i, g in enumerate(mem.goals[:4])] + [""]
    if mem.unresolved:
        b += ["== UNRESOLVED QUESTIONS =="] + [f"- {u}" for u in mem.unresolved[-5:]] + [""]
    if mem.strategy:
        b += ["== CURRENT STRATEGY ==", mem.strategy, ""]
    b += [f"== PHASE: {phase} ==", extra, "", TOOL_MENU, "",
          'Respond with ONLY a JSON object:',
          '{"reasoning": "<2-4 sentences>",',
          ' "memory": {"hypotheses_add": ["..."], "hypotheses_reject": [{"id":"H1","reason":"..."}],',
          '            "goals": ["ranked goal interpretations"], "unresolved": ["..."], "strategy": "..."},',
          ' "decision": {"tool": "<tool name>", "args": {...}, "prediction": "<what you expect and why>"}}']
    return "\n".join(b)


PHASE_EXTRA = {
    "DECIDE": "Choose the single most informative experiment OR the most promising goal-directed action.",
    "EVALUATE": ("A NEW CAUSAL FACT was just verified (see the newest experiment above).\n"
                 "We have confirmed this causal effect. What previously impossible, unexplained, or goal-relevant\n"
                 "possibility should we test BECAUSE this fact is now known? State the consequence to test, why it\n"
                 "follows from the new fact, and what result would support or refute its usefulness. Then choose the\n"
                 "experiment that tests it (toggle_then_test is often appropriate)."),
    "REASSESS": ("Milestone reassessment. Recent experiments produced no new facts, or the situation changed.\n"
                 "What would constitute progress in this game? Which observations support that? What competing goal\n"
                 "interpretations remain, and what evidence would discriminate among them? Update goals/strategy,\n"
                 "then choose the next experiment or goal-directed action."),
}


class Hypotheses:
    _n = 0


def apply_memory_edits(mem: Memory, edits):
    if not isinstance(edits, dict):
        return
    for t in edits.get("hypotheses_add", [])[:4]:
        Hypotheses._n += 1
        mem.hypotheses.append({"id": f"H{Hypotheses._n}", "text": str(t)[:200], "status": "ACTIVE"})
    for rj in edits.get("hypotheses_reject", [])[:4]:
        hid = rj.get("id") if isinstance(rj, dict) else str(rj)
        for h in list(mem.hypotheses):
            if h["id"] == hid:
                mem.hypotheses.remove(h)
                mem.rejected.append({"id": hid, "text": h["text"], "reason": str(rj.get("reason", "") if isinstance(rj, dict) else "")[:120]})
    if edits.get("goals"):
        mem.goals = [str(g)[:160] for g in edits["goals"]][:5]
    if edits.get("unresolved"):
        mem.unresolved = [str(u)[:160] for u in edits["unresolved"]][:6]
    if edits.get("strategy"):
        mem.strategy = str(edits["strategy"])[:300]


def _p(*a):
    print(*a, flush=True)


def run_llm_arm(ex, max_calls, outpath, log=_p):
    mem = Memory(); tools = Tools(ex, mem, log)
    trace = []
    phase = "DECIDE"
    calls = 0
    t0 = time.time()
    try:
        # deterministic opening: the two surveys are always the right first moves and need no LLM
        tools.survey_action_channels({})
        tools.survey_interactive_objects({})
        if any(x["new_fact"] for x in mem.experiments):
            phase = "EVALUATE"
        while calls < max_calls and ex.actions < ex.budget:
            prompt = briefing(mem, tools, phase, PHASE_EXTRA[phase])
            resp = call_model(prompt)
            calls += 1
            d = extract_json(resp)
            if d is None or not isinstance(d.get("decision"), dict):
                resp2 = call_model(prompt + "\n\nYour previous reply was not valid JSON. Reply with ONLY the JSON object.")
                calls += 1
                d = extract_json(resp2)
                if d is None or not isinstance(d.get("decision"), dict):
                    trace.append({"call": calls, "phase": phase, "resp": resp[:400], "error": "malformed twice"})
                    tools._refuse("(malformed)", {}, "response was not valid JSON twice; no experiment executed",
                                  "NOT_EXECUTED_INVALID_REFERENCE")
                    phase = "DECIDE"
                    continue
            apply_memory_edits(mem, d.get("memory"))
            dec = d["decision"]
            tool = str(dec.get("tool", "")).strip()
            args = dec.get("args") or {}
            args["prediction"] = str(dec.get("prediction", ""))[:200]
            fn = getattr(tools, tool, None)
            n_facts0 = len(mem.facts)
            # record the decision BEFORE execution so a mid-tool WIN keeps its causal evidence
            entry = {"call": calls, "phase": phase, "reasoning": d.get("reasoning", "")[:400],
                     "tool": tool, "args": {k: v for k, v in args.items() if k != "prediction"},
                     "prediction": args["prediction"][:160], "result": "(executing)"}
            trace.append(entry)
            if fn is None or tool.startswith("_"):
                result = tools._refuse(tool or "(none)", args, f"unknown tool '{tool}' - choose from the menu",
                                       "NOT_EXECUTED_INVALID_REFERENCE")
            else:
                try:
                    result = fn(args)
                except Done:
                    entry["result"] = f"terminated mid-execution (levels={ex.levels})"
                    raise
                except Exception as e:                          # noqa: BLE001
                    result = f"tool error: {type(e).__name__}: {e}"
            entry["result"] = str(result)[:500]
            entry["actions"] = ex.actions; entry["levels"] = ex.levels
            log(f"[B c{calls:02d} {phase:8} a{ex.actions:3d} L{ex.levels}] {tool}({json.dumps({k:v for k,v in args.items() if k!='prediction'})[:60]}) -> {str(result).splitlines()[0][:90]}")
            # phase transitions (harness-enforced)
            if len(mem.facts) > n_facts0:
                phase = "EVALUATE"
            elif tools.sterile_streak >= 3:
                phase = "REASSESS"; tools.sterile_streak = 0
            else:
                phase = "DECIDE"
    except Done as e:
        trace.append({"end": str(e), "actions": ex.actions, "levels": ex.levels})
        log(f"DONE: {e} actions={ex.actions} levels={ex.levels}")
    dump(outpath, mem, trace, ex, calls, time.time() - t0)


def run_baseline(ex, outpath, log=_p):
    mem = Memory(); tools = Tools(ex, mem, log)
    trace = []
    t0 = time.time()

    def do(tool, args):
        fn = getattr(tools, tool)
        try:
            r = fn(dict(args))
        except Done as e:
            trace.append({"end": str(e), "actions": ex.actions, "levels": ex.levels})
            raise
        trace.append({"tool": tool, "args": args, "result": str(r)[:300], "actions": ex.actions, "levels": ex.levels})
        log(f"[A a{ex.actions:3d} L{ex.levels}] {tool}({json.dumps(args)[:50]}) -> {str(r).splitlines()[0][:90]}")
        return r

    try:
        do("survey_action_channels", {})
        do("survey_interactive_objects", {})
        tested = set()
        while ex.actions < ex.budget:
            progressed = False
            for e in list(mem.effects):
                if (e["id"], "rep") not in tested:
                    tested.add((e["id"], "rep")); do("repeat_test", {"effect": e["id"], "n": 2}); progressed = True
                if (e["id"], "mov") not in tested:
                    tested.add((e["id"], "mov")); do("toggle_then_test", {"effect": e["id"], "test": "movement"}); progressed = True
                ex.look()
                for oid in list(ex.objs)[:6]:
                    key = (e["id"], "reach", oid)
                    if key not in tested:
                        tested.add(key)
                        r = do("toggle_then_test", {"effect": e["id"], "test": f"reachability:obj{oid}"})
                        if "CHANGED" in str(r) and "found" in str(r):
                            do("test_reachability", {"target": f"obj{oid}"})
                        progressed = True
                        break
            if not progressed:
                for oid in list(ex.objs)[:8]:
                    if ("go", oid) not in tested:
                        tested.add(("go", oid)); do("test_reachability", {"target": f"obj{oid}"}); progressed = True
                        break
            if not progressed:
                for dirn in ("left", "up", "right", "down"):
                    if ("ex", dirn) not in tested:
                        tested.add(("ex", dirn)); do("explore_region", {"direction": dirn, "budget": 10}); progressed = True
                        break
            if not progressed:
                do("survey_interactive_objects", {})
                tested = {t for t in tested if not (isinstance(t[0], str) and t[0] in ("go", "ex"))}
    except Done:
        pass
    dump(outpath, mem, trace, ex, 0, time.time() - t0)


def dump(outpath, mem, trace, ex, calls, wall):
    json.dump({"telemetry": TELEMETRY, "trace": trace, "facts": mem.facts, "effects": mem.effects,
               "hypotheses": mem.hypotheses, "rejected": mem.rejected, "goals": mem.goals,
               "strategy": mem.strategy, "experiments": mem.experiments,
               "actions": ex.actions, "levels": ex.levels, "deaths": ex.deaths,
               "distinct_states": len(ex.seen_hashes), "llm_calls": calls, "wall_s": round(wall)},
              open(outpath, "w"), indent=1, default=str)
    print(f"== done: actions {ex.actions}, levels {ex.levels}, calls {calls}, wall {wall:.0f}s -> {outpath}")


# ===================================================================== mock environment
class MockFrame:
    def __init__(self, grid, state, levels, avail):
        self.frame = [grid]
        self.state = state
        self.levels_completed = levels
        self.available_actions = avail


class MockEnv:
    """button toggles a wall; win = mover reaches the target region.  Generic door metaphor
    for validating the discover->interpret->exploit chain; teaches nothing about any real game."""

    def __init__(self):
        self.reset()

    def _grid(self):
        G = np.zeros((32, 32), int)
        if self.wall_closed:
            G[2:30, 16] = 5
        G[26:29, 26:29] = 7                       # button
        G[15:18, 28:31] = 9                       # target
        y, x = self.mover
        G[y:y+2, x:x+2] = 2
        G[1, 1] = 11 if self.t % 2 else 0         # ambient blinker
        return G

    def reset(self):
        self.mover = (16, 4); self.wall_closed = True; self.t = 0; self.won = False
        return MockFrame(self._grid().tolist(), "NOT_FINISHED", 0, [1, 2, 3, 4, 6])

    def step(self, action, data=None):
        self.t += 1
        aid = int(getattr(action, "value", action))
        y, x = self.mover
        if aid in (1, 2, 3, 4):
            dy, dx = {1: (-2, 0), 2: (2, 0), 3: (0, -2), 4: (0, 2)}[aid]
            ny, nx = y + dy, x + dx
            G = self._grid()
            ok = 0 <= ny < 31 and 0 <= nx < 31
            if ok and self.wall_closed and nx <= 16 <= nx + 1 and not (ny > 29 or ny < 2):
                ok = 16 not in (nx, nx + 1) or not self.wall_closed
                ok = not (nx <= 16 <= nx + 1)
            if ok:
                self.mover = (ny, nx)
        elif aid == 6 and data:
            cy, cx = int(data.get("y", 0)), int(data.get("x", 0))
            if 26 <= cy < 29 and 26 <= cx < 29:
                self.wall_closed = not self.wall_closed
        y, x = self.mover
        won = 15 <= y <= 17 and 28 <= x <= 30
        return MockFrame(self._grid().tolist(), "WIN" if won else "NOT_FINISHED", 1 if won else 0, [1, 2, 3, 4, 6])


# ===================================================================== main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="dc22")
    ap.add_argument("--arm", choices=["A", "B"], default="B")
    ap.add_argument("--budget", type=int, default=700)
    ap.add_argument("--calls", type=int, default=28)
    ap.add_argument("--mock", choices=["harness", "llm"], default=None)
    ap.add_argument("--tag", default="f58")
    a = ap.parse_args()
    outdir = pathlib.Path("results/goal_probe/f58"); outdir.mkdir(parents=True, exist_ok=True)
    if a.mock:
        ex = Executor("mock", 300, print, env=MockEnv())
        out = outdir / f"mock_{a.mock}.json"
        if a.mock == "harness":
            run_baseline(ex, out)
        else:
            run_llm_arm(ex, 12, out)
    else:
        ex = Executor(a.game, a.budget, print)
        out = outdir / f"{a.tag}_{a.game}_{a.arm}.json"
        if a.arm == "A":
            run_baseline(ex, out)
        else:
            run_llm_arm(ex, a.calls, out)
