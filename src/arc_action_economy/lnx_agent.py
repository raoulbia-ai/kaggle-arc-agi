"""LNX (2026-09-05): LLM-native explore-first — iteration 1.

Gating correction to the research programme: the LLM must be an operational
part of the agent, not an advisory layer.  LNX keeps the replicated v11
phenotype (GoalAgent + F61 explore-first prelude + F54 probe machinery)
and puts a frozen LLM INSIDE the action loop:

    observe -> evidence packet -> LLM interpretation + directive (strict
    JSON) -> deterministic validation/compilation -> the directive's
    actions EXECUTE (they preempt the policy) -> per-action effect
    measurement -> outcomes fed into the NEXT packet -> revised directive.

Authority is real but structured: the LLM chooses WHAT the next bounded
block of actions does (clicks, colour sweeps, key sequences, a forced
exploration burst, or deferring to the policy); deterministic code keeps
bookkeeping, legality filtering, execution, effect verification and
budgets.  This supersedes the F55 hook (<=2 stall-gated calls compiled
through a fixed regex): LNX consults periodically from the moment the
prelude completes, with structured output and a persistent
consult->outcome history (belief revision channel).

Ablation modes (ARC_LNX_MODE) hold every surrounding component constant:
  llm     real inference (default; ARC_LNX_MODEL / ARC_LNX_URL)
  random  directive sampled uniformly from the same schema, same cadence
  frozen  constant {"type": "policy"} directive, same cadence
  off     never consult (== v11 explore-first control)

Audit trail: self.lnx_log (packet, response, directive, compiled actions,
outcomes) and self.lnx_actions (every action signature + state hash, for
behavioural metrics).
"""
import json as _json
import os
import re
import urllib.request as _rq

import numpy as np

from .goal_agent import GoalAgent

LNX_MODE = os.getenv("ARC_LNX_MODE", "llm")            # llm (DEFAULT) | random | frozen | off (ablations only)
LNX_MODEL = os.getenv("ARC_LNX_MODEL", "gpt-oss:120b")  # bench 2026-09-05: 7/8 frozen screen, ~20s/call, 4/4 JSON
LNX_URL = os.getenv("ARC_LNX_URL", "http://localhost:11434/api/generate")
LNX_API = os.getenv("ARC_LNX_API", "ollama")            # ollama | openai (vLLM server on Kaggle)
LNX_EVERY = int(os.getenv("ARC_LNX_EVERY", "150"))     # steps between consultations
LNX_MAX = int(os.getenv("ARC_LNX_MAX", "10"))          # consultations per game
LNX_ACTS = 20                                          # max actions per directive
LNX_NUM_PREDICT = int(os.getenv("ARC_LNX_NUM_PREDICT", "3000"))
LNX_EXPLOIT = os.getenv("ARC_LNX_EXPLOIT", "1") == "1"  # iteration 2: exploit directive (arm C sets 0)
LNX_ATTR = os.getenv("ARC_LNX_ATTR", "1") == "1"        # iteration 3: level-up attribution in packet
LNX_SREL = os.getenv("ARC_LNX_SREL", "1") == "1"        # iteration 4: state-relative attribution
#                                                          + refuted-replay refusal (arm C sets 0)

def _llm_generate(prompt):
    """transport to the local LLM: ollama /api/generate (default) or an OpenAI-compatible
    server (ARC_LNX_API=openai; vLLM on Kaggle).  Returns the raw text completion."""
    if LNX_API == "openai":
        body = _json.dumps({"model": LNX_MODEL,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0, "max_tokens": LNX_NUM_PREDICT}).encode()
        req = _rq.Request(LNX_URL.rstrip("/") + "/chat/completions", data=body,
                          headers={"Content-Type": "application/json",
                                   "Authorization": "Bearer sk-local"})
        with _rq.urlopen(req, timeout=600) as r:
            return _json.loads(r.read())["choices"][0]["message"]["content"]
    payload = {"model": LNX_MODEL, "prompt": prompt, "stream": False,
               "options": {"temperature": 0, "num_predict": LNX_NUM_PREDICT}}
    if LNX_MODEL.startswith("qwen"):
        payload["format"] = "json"
        payload["think"] = False
    req = _rq.Request(LNX_URL, data=_json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with _rq.urlopen(req, timeout=600) as r:
        return _json.loads(r.read()).get("response", "")


_EXPLOIT_LINE = (
    '  {"type": "exploit", "sequence": [...], "repeat": r, "predict": "levelup" or "change"}\n'
    "      deliberately RE-USE a mechanism you believe you understand: the sequence executes\n"
    "      VERBATIM, repeated r times (1-5, 20 actions max total), stopping early on level-up,\n"
    "      aborted if the first pass changes nothing. Each sequence element is EITHER an integer\n"
    '      action id OR {"click": [x, y]} for a click - never a bare pair. State your\n'
    "      prediction; it will be checked and reported back to you.\n"
)

_SCHEMA = (
    "You are the reasoning module of an agent playing an unfamiliar grid-based game.\n"
    "You are consulted periodically. Between consultations a deterministic layer explores, learns\n"
    "controls and routes; your directive PREEMPTS it for a bounded block of actions, and the\n"
    "measured consequences of your previous directives are reported back to you below.\n"
    "Grid cells hold colours 0-15. Coordinates are (x, y) with (0,0) top-left.\n\n"
    "Reply with EXACTLY ONE JSON object and nothing else:\n"
    '{"interpretation": "<at most 2 sentences: your current model of the game and what is unknown>",\n'
    ' "directive": <one of the following>}\n'
    '  {"type": "clicks", "cells": [[x, y], ...]}          click up to 20 specific cells, in order\n'
    '  {"type": "click_colours", "colours": [c, ...]}      click one representative cell of each colour\n'
    '  {"type": "press", "sequence": [a, ...]}             press up to 20 action ids from the legal set\n'
    '  {"type": "explore"}                                 force a broad exploration burst now\n'
    '  {"type": "policy"}                                  the deterministic layer should continue\n'
    + (_EXPLOIT_LINE if LNX_EXPLOIT else "")
    + "Choose the directive with the highest expected information or progress. Do not repeat a\n"
    "directive whose reported outcome was no effect."
    + ("\nPrefer \"exploit\" once you have a concrete causal hypothesis with a verified effect:\n"
       "converting understood mechanisms into progress beats further exploration."
       if LNX_EXPLOIT else "")
)


class LNXAgent(GoalAgent):
    def reset(self, game_id: str):
        super().reset(game_id)
        self.xm_first_done = False   # LNX phenotype: explore-first prelude ALWAYS on (no env gate)
        self._prelude_per_level = True   # F68: and re-run it at every level entry
        self.lnx_log = []            # consult records (audit + causal traces)
        self.lnx_actions = []        # per-action [step, sig..., state hash] for behavioural metrics
        self.lnx_n = 0               # consultations used
        self.lnx_last = 0            # xm_step of the last consultation
        self.lnx_rng = np.random.RandomState(0)
        self.lnx_exploit = None      # in-flight exploit attempt: {n, level0, seqlen, predict}
        self.lnx_recent = []         # rolling [(sig, grid)] of the last 12 actions (attribution)
        self.lnx_refuted = []        # normalized exploit plans whose levelup prediction failed
        self.lnx_rejected = 0        # replay attempts refused by the guard (iteration 4)
        self.lnx_levelups = []       # level-up attribution records (iteration 3)
        self.lnx_seen_level = 0      # last level for which attribution was recorded
        self.lnx_deferred = 0        # consults deferred by the carry guard (starvation report)
        self._lnx_reject_flag = False

    # ------------------------------------------------------- level-up attribution (iteration 3)
    @staticmethod
    def _sig_txt(sig):
        return f"click({sig[1]},{sig[2]})" if sig[0] == "c" else f"press {sig[1]}"

    def _lnx_record_levelup(self, lvl, G):
        """snapshot the evidence window that preceded a completed level.  With LNX_SREL each
        window action also carries its STATE-RELATIVE identity (clicked colour, class counts
        before/after, last-of-class elimination) computed from the stored pre-action grids."""
        window = self.lnx_recent[-10:]
        rec = {"level": lvl, "step": self.xm_step,
               "last_actions": [self._sig_txt(s) for (s, _g) in window],
               "final": self._sig_txt(window[-1][0]) if window else "?"}
        if window:
            pre = window[-1][1]
            c0 = {int(c): int(n) for c, n in zip(*np.unique(pre, return_counts=True))}
            c1 = {int(c): int(n) for c, n in zip(*np.unique(G, return_counts=True))}
            diffs = sorted(((abs(c1.get(c, 0) - c0.get(c, 0)), c) for c in set(c0) | set(c1)),
                           reverse=True)
            rec["delta"] = [f"colour {c}: {c0.get(c, 0)}->{c1.get(c, 0)} cells"
                            for d, c in diffs[:4] if d]
            rec["changed_px"] = int((pre != G).sum()) if pre.shape == G.shape else -1
        if LNX_SREL and window:
            srel = []
            for i, (sig, g) in enumerate(window):
                after = window[i + 1][1] if i + 1 < len(window) else G
                item = {"act": self._sig_txt(sig)}
                if sig[0] == "c":
                    x, y = int(sig[1]), int(sig[2])
                    c = int(g[y, x]) if 0 <= y < g.shape[0] and 0 <= x < g.shape[1] else -1
                    nb = int((g == c).sum())
                    item.update(colour=c, count_before=nb)
                    if nb > g.size // 2:
                        item["is_background"] = True
                    n3 = g[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
                    item["around"] = sorted(int(cc) for cc in np.unique(n3))
                    if i + 1 < len(window) and after.shape == g.shape:
                        item["count_after"] = int((after == c).sum())
                    if nb == 1:
                        item["last_of_class"] = True
                else:
                    if after.shape == g.shape:
                        d0 = {int(cc): int(n) for cc, n in zip(*np.unique(g, return_counts=True))}
                        d1 = {int(cc): int(n) for cc, n in zip(*np.unique(after, return_counts=True))}
                        top = sorted(((abs(d1.get(cc, 0) - d0.get(cc, 0)), cc)
                                      for cc in set(d0) | set(d1)), reverse=True)
                        item["top_delta"] = [f"colour {cc}: {d0.get(cc, 0)}->{d1.get(cc, 0)}"
                                             for dd, cc in top[:2] if dd]
                srel.append(item)
            rec["srel"] = srel
        self.lnx_levelups.append(rec)
        self.log(f"[lnx] {self.game} s{self.xm_step} LEVEL-UP attributed: final {rec['final']}, "
                 f"window {rec['last_actions']}")

    @staticmethod
    def _srel_txt(item, is_final):
        t = f"  - {item['act']}"
        if "colour" in item:
            t += f": clicked a colour-{item['colour']} cell ({item['count_before']} colour-{item['colour']} cells on the board before"
            if "count_after" in item:
                t += f", {item['count_after']} after"
            t += ")"
            if item.get("is_background"):
                t += " [that colour is the BACKGROUND - the location, not the colour, is what was chosen]"
            if item.get("around") and len(item["around"]) > 1:
                t += f"; colours in the 3x3 neighbourhood: {item['around']}"
            if item.get("last_of_class"):
                t += f" -- this was the LAST remaining colour-{item['colour']} cell"
        elif item.get("top_delta"):
            t += ": " + "; ".join(item["top_delta"])
        if is_final:
            t += "  <== LEVEL-UP OCCURRED ON THIS ACTION"
        return t

    def _lnx_attr_lines(self):
        if not (LNX_ATTR and self.lnx_levelups):
            return []
        lines = ["LEVEL-UP EVIDENCE (the interactions that actually produced progress):"]
        for r in self.lnx_levelups:
            lines.append(f"- LEVEL {r['level']} COMPLETED at step {r['step']}. "
                         f"The 10 actions before it: {r['last_actions']}.")
            if r.get("srel"):
                lines.append("  Each action's STATE-RELATIVE identity (coordinates change between "
                             "levels; cell classes and counts are what transfer):")
                for i, item in enumerate(r["srel"]):
                    lines.append(self._srel_txt(item, i == len(r["srel"]) - 1))
            else:
                lines.append(f"  FINAL ACTION (the one on which the level completed): {r['final']} "
                             f"<== LEVEL-UP OCCURRED HERE")
            if r.get("delta"):
                lines.append(f"  Board change on that transition ({r.get('changed_px', '?')} px, "
                             f"includes the new level's redraw): " + "; ".join(r["delta"]) + ".")
        return lines

    # ---------------------------------------------------------------- packet
    def _lnx_packet(self, G, latest):
        base = self._xm_llm_packet(G, latest)
        lines = [base, "", f"PROGRESS: level {self.level}, step {self.xm_step}."]
        lines += self._lnx_attr_lines()
        if self.lnx_log:
            lines.append("YOUR PREVIOUS CONSULTATIONS AND MEASURED OUTCOMES:")
            for i, rec in enumerate(self.lnx_log):
                outs = rec.get("outcomes", [])
                if outs:
                    changed = [o for o in outs if o["changed_px"] >= 20]
                    eff = (f"{len(changed)}/{len(outs)} actions changed the board"
                           + (f"; strongest: {max(outs, key=lambda o: o['changed_px'])['tag']} "
                              f"({max(o['changed_px'] for o in outs)} px)" if changed else ""))
                else:
                    eff = "no actions executed" if rec["directive"].get("type") != "policy" else "deferred to policy"
                if rec.get("rejected_replay"):
                    eff = ("REJECTED by the agent: materially identical to a plan already tested "
                           "and REFUTED against a levelup prediction. Propose a materially "
                           "different hypothesis or strategy")
                er = rec.get("exploit_result")
                if er:
                    eff += (f"; your prediction '{er['predict']}' was "
                            + ("CONFIRMED" if er["confirmed"] else "NOT confirmed")
                            + (" (aborted: first pass changed nothing)"
                               if rec.get("exploit_aborted") else ""))
                lines.append(f"- consult {i + 1} (step {rec['step']}, level {rec['level']}): "
                             f"you said \"{rec.get('interpretation', '')[:160]}\"; "
                             f"directive {_json.dumps(rec['directive'])[:120]}; outcome: {eff}; "
                             f"levels gained since: {self.level - rec['level']}.")
        return "\n".join(lines)

    # ---------------------------------------------------------------- inference (+ ablations)
    def _lnx_infer(self, packet, G, latest):
        if LNX_MODE == "frozen":
            return "<frozen-ablation>", {"interpretation": "", "directive": {"type": "policy"}}
        if LNX_MODE == "random":
            return "<random-ablation>", {"interpretation": "", "directive": self._lnx_random(G, latest)}
        text = _llm_generate(_SCHEMA + "\n\n" + packet + "\n\nJSON:")
        try:
            obj = _json.loads(text)
        except ValueError:
            m = re.search(r"\{.*\}", text, re.S)
            if not m:
                raise ValueError("no JSON object in response")
            obj = _json.loads(m.group(0))
        if not isinstance(obj.get("directive"), dict):
            raise ValueError("missing directive")
        return text, obj

    def _lnx_random(self, G, latest):
        avail = [int(getattr(a, "value", a)) for a in (latest.available_actions or []) if a != 0]
        kinds = ["press", "explore", "policy"] + (["clicks", "click_colours"] if 6 in avail else [])
        k = kinds[self.lnx_rng.randint(len(kinds))]
        if k == "clicks":
            H, W = G.shape
            return {"type": "clicks", "cells": [[int(self.lnx_rng.randint(W)), int(self.lnx_rng.randint(H))]
                                                for _ in range(8)]}
        if k == "click_colours":
            cols = [int(c) for c in np.unique(G)]
            return {"type": "click_colours", "colours": cols[:8]}
        if k == "press":
            ids = [a for a in avail if a != 6] or avail
            return {"type": "press", "sequence": [int(ids[self.lnx_rng.randint(len(ids))]) for _ in range(8)]}
        return {"type": k}

    # ---------------------------------------------------------------- deterministic compilation
    def _lnx_compile(self, directive, G, latest):
        """validate + bound the directive into (action id, data, tag) probes; legality is enforced
        here, never trusted from the model."""
        avail = [int(getattr(a, "value", a)) for a in (latest.available_actions or [])]
        H, W = G.shape
        t = directive.get("type")
        probes = []
        if t == "clicks" and 6 in avail:
            for cell in list(directive.get("cells") or [])[:LNX_ACTS]:
                try:
                    x, y = int(cell[0]), int(cell[1])
                except (TypeError, ValueError, IndexError):
                    continue
                if 0 <= x < W and 0 <= y < H:
                    probes.append((6, {"x": x, "y": y}, f"lnx{self.lnx_n} click ({x},{y})"))
        elif t == "click_colours" and 6 in avail:
            present = set(int(c) for c in np.unique(G))
            for c in list(directive.get("colours") or [])[:16]:
                if int(c) in present:
                    cells = np.argwhere(G == int(c))
                    y, x = cells[len(cells) // 2]
                    probes.append((6, {"x": int(x), "y": int(y)}, f"lnx{self.lnx_n} colour {int(c)}"))
        elif t == "press":
            legal = [a for a in avail if a not in (0, 6)]
            for i, a in enumerate(list(directive.get("sequence") or [])[:LNX_ACTS]):
                try:
                    a = int(a)
                except (TypeError, ValueError):
                    continue
                if a in legal:
                    probes.append((a, None, f"lnx{self.lnx_n} press {a} #{i}"))
        elif t == "explore":
            self.xm_burst = max(self.xm_burst, 16)
        elif t == "exploit" and LNX_EXPLOIT:
            legal = [a for a in avail if a not in (0, 6)]
            seq = []
            for el in list(directive.get("sequence") or [])[:LNX_ACTS]:
                if isinstance(el, dict) and "click" in el:       # unambiguous click form (iter 3)
                    el = el["click"]
                    if not (isinstance(el, (list, tuple)) and len(el) == 2 and 6 in avail):
                        continue
                if isinstance(el, (list, tuple)) and len(el) == 2 and 6 in avail:
                    try:
                        x, y = int(el[0]), int(el[1])
                    except (TypeError, ValueError):
                        continue
                    if 0 <= x < W and 0 <= y < H:
                        seq.append((6, {"x": x, "y": y}, f"({x},{y})"))
                else:
                    try:
                        a = int(el)
                    except (TypeError, ValueError):
                        continue
                    if a in legal:
                        seq.append((a, None, str(a)))
            # refuted-replay refusal (iteration 4): an exploit plan materially identical to one
            # whose levelup prediction already failed is refused; the LLM is told next consult.
            if LNX_SREL and str(directive.get("predict")) == "levelup" and seq:
                elems = tuple(("a", a) if data is None else ("c", data["x"], data["y"])
                              for (a, data, _l) in seq)
                for ref in self.lnx_refuted:
                    inter = len(set(elems) & set(ref))
                    if elems == ref or inter / max(len(set(elems)), len(set(ref))) >= 0.8:
                        self.lnx_rejected += 1
                        self._lnx_reject_flag = True
                        self.log(f"[lnx] {self.game} s{self.xm_step} exploit REJECTED: "
                                 f"materially identical to a refuted plan")
                        return []
            try:
                rep = max(1, min(5, int(directive.get("repeat") or 1)))
            except (TypeError, ValueError):
                rep = 1
            for r in range(rep):
                for j, (a, data, lbl) in enumerate(seq):
                    probes.append((a, data, f"lnx{self.lnx_n} exploit p{r} {lbl} #{j}"))
        return probes[:LNX_ACTS]

    # ---------------------------------------------------------------- consultation trigger
    def _lnx_maybe_consult(self, G, latest):
        if (LNX_MODE == "off" or not self.xm_first_done or self.lnx_n >= LNX_MAX
                or self.xm_probe_queue
                or self.xm_step - self.lnx_last < (1 if self.lnx_n == 0 else LNX_EVERY)):
            return
        if (self.carry["carrying"] or self.carry["attach_key"] is not None
                or self.carry.get("contact_obj") is not None or self.switch_pending
                or bool(self.path)
                or (getattr(self, "slots", None) and getattr(self, "futile_probes", 0) == 0)):
            # policy-busy guard (2026-09-06): directive blocks reset the policy's plan and
            # attribution; on cd82 that cost L1 (2/10 with consults vs 6/10 without).  Consult
            # only when the goal machinery is idle or provably futile.
            self.lnx_deferred += 1
            return
        self.lnx_last = self.xm_step
        self.lnx_n += 1
        packet = self._lnx_packet(G, latest)
        try:
            text, obj = self._lnx_infer(packet, G, latest)
        except Exception as e:                                   # noqa: BLE001
            self.log(f"[lnx] {self.game} s{self.xm_step} consult {self.lnx_n} FAILED "
                     f"({type(e).__name__}: {e}); policy continues")
            self.lnx_log.append({"step": self.xm_step, "level": self.level, "packet": packet,
                                 "error": str(e), "directive": {"type": "policy"}, "outcomes": []})
            return
        directive = obj["directive"]
        self._lnx_reject_flag = False
        probes = self._lnx_compile(directive, G, latest)
        self.xm_probe_queue.extend(probes)
        if directive.get("type") == "exploit" and probes:
            self.lnx_exploit = {"n": self.lnx_n,
                                "level0": max(self.level,
                                              int(getattr(latest, "levels_completed", 0) or 0)),
                                "seqlen": sum(1 for p in probes if " p0 " in p[2]),
                                "predict": str(directive.get("predict") or "change"),
                                "elems": tuple(("a", a) if d is None else ("c", d["x"], d["y"])
                                               for (a, d, t) in probes if " p0 " in t)}
        self.lnx_log.append({"step": self.xm_step, "level": self.level, "packet": packet,
                             "response": text, "interpretation": obj.get("interpretation", ""),
                             "directive": directive, "compiled": [t for (_a, _d, t) in probes],
                             "outcomes": [],
                             **({"rejected_replay": True} if self._lnx_reject_flag else {})})
        self.log(f"[lnx] {self.game} s{self.xm_step} consult {self.lnx_n} ({LNX_MODE}): "
                 f"{directive.get('type')} -> {len(probes)} actions | "
                 f"{obj.get('interpretation', '')[:100]}")

    # ---------------------------------------------------------------- exploit lifecycle
    def _lnx_exploit_tick(self, lvl):
        """stop-on-levelup, first-pass-inert abort, and finalization with prediction check."""
        ex = self.lnx_exploit
        if ex is None:
            return
        pref = f"lnx{ex['n']} exploit"
        rec = self.lnx_log[ex["n"] - 1]
        outs = rec.get("outcomes", [])
        queued = any(p[2].startswith(pref) for p in self.xm_probe_queue)
        pending = self.xm_probe_pre is not None and str(self.xm_probe_pre[1]).startswith(pref)
        if queued and lvl > ex["level0"]:
            self.xm_probe_queue = [p for p in self.xm_probe_queue if not p[2].startswith(pref)]
            self.log(f"[lnx] {self.game} s{self.xm_step} exploit {ex['n']}: LEVEL-UP, stopping early")
            queued = False
        elif queued and len(outs) >= ex["seqlen"] and all(o["changed_px"] < 20 for o in outs):
            self.xm_probe_queue = [p for p in self.xm_probe_queue if not p[2].startswith(pref)]
            self.log(f"[lnx] {self.game} s{self.xm_step} exploit {ex['n']}: first pass inert, aborting")
            rec["exploit_aborted"] = True
            queued = False
        if not queued and not pending:
            gained = lvl - ex["level0"]
            effects = sum(1 for o in outs if o["changed_px"] >= 20)
            confirmed = gained > 0 if ex["predict"] == "levelup" else effects > 0
            rec["exploit_result"] = {"predict": ex["predict"], "levels_gained": gained,
                                     "effects": effects, "executed": len(outs),
                                     "confirmed": confirmed}
            if LNX_SREL and ex["predict"] == "levelup" and not confirmed and ex.get("elems"):
                self.lnx_refuted.append(tuple(ex["elems"]))
            self.log(f"[lnx] {self.game} s{self.xm_step} exploit {ex['n']} done: predicted "
                     f"{ex['predict']}, {len(outs)} executed, {effects} effects, "
                     f"+{gained} levels -> {'CONFIRMED' if confirmed else 'NOT CONFIRMED'}")
            self.lnx_exploit = None

    # ---------------------------------------------------------------- loop wrapper
    def choose_action(self, frames, latest):
        G = np.asarray(latest.frame[-1])
        lvl = max(self.level, int(getattr(latest, "levels_completed", 0) or 0))
        if lvl > self.lnx_seen_level:
            self._lnx_record_levelup(lvl, G)
            self.lnx_seen_level = lvl
        self._lnx_exploit_tick(lvl)
        self._lnx_maybe_consult(G, latest)
        act, data = super().choose_action(frames, latest)
        # route the queue-evaluation records (probe_result/changed_px) of OUR probes to their consult
        while self.xm_llm_log and str(self.xm_llm_log[0].get("probe_result", "")).startswith("lnx"):
            rec = self.xm_llm_log.pop(0)
            n = int(re.match(r"lnx(\d+)", rec["probe_result"]).group(1)) - 1
            if 0 <= n < len(self.lnx_log):
                self.lnx_log[n]["outcomes"].append({"tag": rec["probe_result"],
                                                    "changed_px": rec["changed_px"]})
        v = int(act.value) if hasattr(act, "value") else None
        sig = ["c", data.get("x"), data.get("y")] if (v == 6 and data) else ["a", v]
        self.lnx_actions.append([self.xm_step, sig, hash(G.tobytes()) & 0xFFFFFFFF, self.level])
        self.lnx_recent.append((sig, G.copy()))
        if len(self.lnx_recent) > 12:
            self.lnx_recent.pop(0)
        return act, data
