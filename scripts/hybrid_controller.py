"""Proactive-hybrid controller (docs/iv/hybrid-prereg.md).

HybridAgent = frozen ConsAgent substrate + two triggers + packet -> sparse
gpt-oss:120b judgement -> bounded deterministic directive.  The model chooses
WHERE TO LOOK; all evidence, screening, certification and falsification stay
deterministic.  REJECT only deprioritises (sleep), never resolves.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request

import sys
sys.path.insert(0, "src")
sys.path.insert(0, "scripts")

from arc_intervene.cons import (ConsAgent, Done, IVEnv, MockIVEnv,  # noqa: F401
                                HOLD_CAP, STALL_RESET, EXP_TRIES,
                                TRIAL_TARGET)
from scientific_packet import build_packet, gen_candidates

JUDGE_MODEL = "gpt-oss:120b"
CALL_CAP = 10
CALL_COOLDOWN = 60          # min env actions between calls
DIRECTIVE_TTL = 80          # env actions before a directive expires

PROMPT = """You are the scientific decision-maker for a deterministic game-playing agent.
The deterministic system below has assembled ALL currently available evidence and a small
candidate list. Choose the single most promising candidate. Do not invent unobserved
mechanics. Return exactly:
DECISION: <candidate id or OTHER>
GOAL: <one sentence>
WHY: <maximum 3 evidence-grounded sentences>
REJECT: <candidate ids the evidence already rules out, or 'none'>
STOP CONDITION: <observable result that ends this directive>

== EVIDENCE PACKET ==
"""


def call_judge(prompt):
    body = json.dumps({"model": JUDGE_MODEL, "prompt": prompt,
                       "stream": False,
                       "options": {"temperature": 0.0, "num_predict": 2200,
                                   "num_ctx": 8192}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read())
    return d.get("response", ""), round(time.time() - t0, 1), \
        (d.get("prompt_eval_count") or 0) + (d.get("eval_count") or 0)


class HybridAgent(ConsAgent):
    def __init__(self, env, log=print, simple=True):
        super().__init__(env, log=log, simple=simple)
        self.ledger = []
        self.calls = 0
        self.last_call_at = -10**9
        self.directive = None          # {kind,..., until, id}
        self.resets_n = 0
        self._t2_asked = set()

    # ------------------------------------------------------------- trigger core
    def _judge(self, trigger, counterfactual):
        if self.calls >= CALL_CAP or \
                self.steps_seen - self.last_call_at < CALL_COOLDOWN:
            return False
        cands = gen_candidates(self)
        if not cands:
            return False
        packet = build_packet(self, trigger, cands)
        resp, wall, toks = call_judge(PROMPT + packet + "\n\nAnswer now.")
        self.calls += 1
        self.last_call_at = self.steps_seen
        dec = None
        m = re.search(r"DECISION:\s*([A-Za-z0-9_]+)", resp)
        if m:
            did = m.group(1).strip()
            dec = next((c for c in cands if c["id"] == did), None)
        rej = re.search(r"REJECT:\s*([^\n]*)", resp)
        rejected = []
        if rej and "none" not in rej.group(1).lower():
            rejected = [c for c in cands
                        if c["id"] in rej.group(1) and c is not dec]
        entry = {"trigger": trigger, "counterfactual": counterfactual,
                 "candidates": [c["id"] for c in cands],
                 "decision": dec["id"] if dec else "UNPARSED/OTHER",
                 "resp": resp[:900], "actions_at_call": self.steps_seen,
                 "wall_s": wall, "tokens": toks, "outcome": None}
        self.ledger.append(entry)
        self.log(f"  JUDGE call {self.calls}: {entry['decision']} "
                 f"(trigger: {trigger[:60]})")
        for c in rejected:
            d = c["directive"]
            if d["kind"] == "test_opt":
                self._row(d["key"])["sleep"] = 30
        if dec is None:
            return False
        self._apply(dec)
        return True

    def _apply(self, cand):
        d = dict(cand["directive"])
        d["until"] = self.steps_seen + DIRECTIVE_TTL
        d["id"] = cand["id"]
        kind = d["kind"]
        if kind == "reset":
            self.directive = None
            self.reset()
            return
        if kind == "test_opt":
            row = self._row(d["key"])
            row["sleep"] = 0
            row["noatt"] = 0
            if row.get("state") == "unknown":
                row["state"] = "active"
        if kind == "probe_value":
            v = d["value"]
            for k in list(self.exp_tries):
                if len(k) >= 3 and k[2] == v:
                    self.exp_tries[k] = 0
        self.directive = d

    # ------------------------------------------------------------- direction
    def _directive_step(self):
        d = self.directive
        if d is None:
            return False
        if self.steps_seen >= d["until"]:
            self.log(f"  DIRECTIVE {d['id']} expired")
            self.directive = None
            return False
        kind = d["kind"]
        if kind == "test_opt":
            o = self.options.get(d["key"])
            if o is None or o.certified or \
                    self.cands.get(d["key"], {}).get("state") in ("accepted",
                                                                  "rejected"):
                self._finish("resolved")
                return False
            row = self._row(d["key"])
            row["sleep"] = 0
            return False                 # pinned row; normal cycle handles it
        if kind == "cross":
            v = d["value"]
            cells = {c for c in self._cells_with_under(v)}
            if not cells:
                self._finish("gate value absent")
                return False
            p = self.mover_pos()
            if p in cells:
                pass
            r = self.goto_via_modes(cells, 0, [])
            if r is None:
                return True
            if not r:
                return False
            for a, dd in sorted(self.disp().items()):
                q = (self.mover_pos()[0] + dd[0], self.mover_pos()[1] + dd[1])
                if 0 <= q[0] < self.G.shape[0] and 0 <= q[1] < self.G.shape[1] \
                        and self._passable(q, set()):
                    note, _k = self.act(a)
                    break
            self._finish("crossed")
            return True
        if kind == "probe_value":
            return False                 # caps cleared; explore handles it
        return False

    def _finish(self, why):
        if self.directive:
            self.log(f"  DIRECTIVE {self.directive['id']} done: {why}")
            for e in reversed(self.ledger):
                if e["outcome"] is None:
                    e["outcome"] = why
                    break
        self.directive = None

    def _cand_rows(self):
        rows = super()._cand_rows()
        d = self.directive
        if d and d["kind"] == "test_opt":
            rows.sort(key=lambda r: 0 if r[1] == d["key"] else 1)
        return rows

    def reset(self, *a, **kw):
        self.resets_n += 1
        return super().reset(*a, **kw)

    def cycle(self):
        if self._directive_step():
            return True
        return super().cycle()

    def _experiment_step(self):
        r = super()._experiment_step()
        # T2: a candidate hit its trial target without resolution
        for k, n in self.deliberate.items():
            if isinstance(k, tuple) and n == TRIAL_TARGET \
                    and k not in self._t2_asked \
                    and self.cands.get(k, {}).get("state") == "active":
                self._t2_asked.add(k)
                self._judge(f"UNRESOLVED: candidate {k} used its trial "
                            f"target ({TRIAL_TARGET}) without resolution",
                            "deterministic policy: sleep 8 and move on")
                break
        return r

    def run(self):
        if not self.determinism_probe():
            self.log(f"  DIVERGED: {self.diverged}")
            return
        self.reset()
        aids = [i for i in self.env.legal_ids() if i not in (0, 6)]
        for _rep in range(4):
            for a in aids:
                self.act(a)
        stall = 0
        idle = 0
        while True:
            steps0 = self.steps_seen
            progressed = self.cycle()
            if self.steps_seen == steps0:
                idle += 1
                if idle >= STALL_RESET:
                    progressed = False
                    stall = STALL_RESET
            else:
                idle = 0
            if sum(self.deliberate.values()) > self.steps_seen:
                self.accounting_violation = True
                raise RuntimeError("accounting violation: trials > steps")
            stall = 0 if self.new_this_cycle else stall + 1
            if not progressed or stall >= STALL_RESET:
                if self.exp_holds < HOLD_CAP and self._worth_holding():
                    self.exp_holds += 1
                    stall = 0
                    continue
                # T1 STUCK: the voluntary-reset decision point
                if self._judge("STUCK: exploration stalled; the deterministic "
                               "policy is about to voluntarily reset",
                               "deterministic policy: voluntary reset now"):
                    stall = 0
                    idle = 0
                    continue
                rows = self._cand_rows()
                top = rows[0][1] if rows else None
                if top is not None and top == self._reset_cand[0]:
                    n = self._reset_cand[1] + 1
                    self._reset_cand = (top, n)
                    if n >= 2:
                        self._row(top)["sleep"] = 60
                        self._reset_cand = (None, 0)
                else:
                    self._reset_cand = (top, 1)
                self.reset()
                stall = 0
                idle = 0
                if not progressed and self.exp_tries and \
                        all(v >= EXP_TRIES for v in self.exp_tries.values()):
                    for k in self.exp_tries:
                        self.exp_tries[k] -= 1
