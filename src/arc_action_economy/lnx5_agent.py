"""LNX5 (2026-09-06): strategic selector over verified abstractions — iteration 5.

Architectural pivot after ab1-ab4: stop asking the LLM to derive executable
abstractions from raw evidence; put it where four iterations showed value —
STRATEGIC SELECTION.  The loop under test:

  v11 explore-first prelude (unchanged)
  -> deterministic abstraction layer: every action's masked board effect is
     attributed to its state-relative class (click-by-colour, press-by-id);
     classes accumulate success stats, level-up association (window + final
     action credit) and applicability; >=3 uses at >=60% effect rate =>
     CERTIFIED (adapted from the CONS certification bar)
  -> compact MENU: certified options + untested/uncertified candidates +
     explore + policy, each with causal confidence, progress association,
     novelty and cost exposed SEPARATELY
  -> selector chooses next move (ARC_LNX5_SEL): "llm" (gpt-oss:120b),
     "random" (uniform over eligible items), "det" (fixed priority rule)
  -> deterministic execution via the existing probe queue with per-action
     effect verification -> stats/menu update -> next selection sees results.

The ONLY variable between the random and llm arms is strategic selection.
Plain v11 control = ARC_LNX_MODE=off (consults never fire; the abstraction
layer still accumulates, unused).

Reused from CONS: the certification idea (bounded evidence bar), option =
(state-relative identity, entry condition, executable form, stats).  NOT
revived: null store, contrast screen, set windows, twins-coupled executor —
cons.py drives its own env loop and cannot run inside GoalAgent's
frame-per-call cycle without a rewrite; nothing in the selector experiment
needs them.
"""
import json as _json
import os
import re
import urllib.request as _rq

import numpy as np

from .lnx_agent import LNXAgent, LNX_MODE, LNX_URL, LNX_MODEL, LNX_NUM_PREDICT, _llm_generate

LNX5_SEL = os.getenv("ARC_LNX5_SEL", "llm")     # llm | random | det
CERT_N, CERT_RATE = 3, 0.6                       # certification bar (CONS-adapted)
EFFECT_PX = 20                                   # masked-px threshold = "the action did something"
# ---- iteration 6 enrichments (2026-09-06), each independently gated for the quick tests:
LNX5_RICH = os.getenv("ARC_LNX5_RICH", "0") == "1"      # adjacency/role primitives + sequences
LNX5_GRAPH = os.getenv("ARC_LNX5_GRAPH", "0") == "1"    # abstract-state transition memory + frontier/bottleneck notes
LNX5_CADENCE = os.getenv("ARC_LNX5_CADENCE", "0") == "1"  # event-driven consultation trigger

_SCHEMA5 = (
    "You are the STRATEGIC module of a game-playing agent. A deterministic layer explores,\n"
    "measures every action's effect, certifies reusable state-relative options, and executes\n"
    "them safely. You are consulted at decision points with a MENU of verified capabilities and\n"
    "their measured statistics. You decide WHAT should happen next; the deterministic layer\n"
    "decides HOW.\n\n"
    "Read the statistics carefully. 'effect' means the board visibly changed (a mechanism is\n"
    "REAL); 'level-up assoc' means the option's class appeared near actual progress (a mechanism\n"
    "MATTERS). Prefer progress-associated options; test promising candidates to grow the menu;\n"
    "explore when the menu is weak; defer to policy when the deterministic layer is doing well.\n\n"
    "Reply with EXACTLY ONE JSON object and nothing else:\n"
    '{"interpretation": "<at most 2 sentences>",\n'
    ' "decision": {"do": "execute_option", "id": "O1", "times": 1-10}\n'
    '          or {"do": "test_candidate", "id": "K1"}\n'
    '          or {"do": "explore"}\n'
    '          or {"do": "policy"}}'
)


class LNX5Agent(LNXAgent):
    def reset(self, game_id: str):
        super().reset(game_id)
        self.opt = {}                # option key -> stats dict (atomic + rich classes)
        self.lnx5_ids = {}           # menu id -> option key (rebuilt each consult)
        self.lnx5_llm_calls = 0
        self.trans = {}              # (astate, key) -> {astate': count}  (graph memory)
        self.astate_tried = {}       # astate -> set of keys executed there
        self.astate_prog = set()     # astates in which a level-up occurred
        self._shadow = None          # det rule's decision, logged alongside LLM consults
        self.lnx5_cert_seen = 0      # certifications at last consult (cadence trigger)
        self.lnx5_lvl_seen = 0       # level at last consult (cadence trigger)

    # ------------------------------------------------- abstract state (graph memory)
    def _astate(self, g):
        return (self.level, frozenset(int(c) for c in np.unique(self._mask(g))))

    # ------------------------------------------------- deterministic abstraction layer
    def _mask(self, g):
        bc = self._budget_colours()
        if not bc:
            return g
        gm = g.copy()
        for c in bc:
            gm[g == c] = 0
        return gm

    def _key_of(self, sig, g):
        if sig[0] == "c":
            x, y = int(sig[1]), int(sig[2])
            if 0 <= y < g.shape[0] and 0 <= x < g.shape[1]:
                return ("click", int(g[y, x]))
            return None
        return ("press", int(sig[1]))

    def _keys_of(self, sig, g):
        """all state-relative classes this action instantiates (atomic + rich when enabled)."""
        key = self._key_of(sig, g)
        if key is None:
            return []
        keys = [key]
        if LNX5_RICH and key[0] == "click":
            x, y = int(sig[1]), int(sig[2])
            c = key[1]
            n3 = g[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
            neigh = {int(d) for d in np.unique(n3)} - {c}
            keys += [("clickadj", c, d) for d in sorted(neigh)[:4]]
            if int((g == c).sum()) == 1:
                keys.append(("clicklast", c))
            if not (np.count_nonzero(n3 == c) > 1):
                keys.append(("clickiso", c))
        return keys

    def _bump(self, key, eff=None, lu_w=False, lu_f=False):
        o = self.opt.setdefault(key, dict(n=0, succ=0, lu_w=0, lu_f=0))
        if eff is not None:
            o["n"] += 1
            o["succ"] += bool(eff)
        o["lu_w"] += bool(lu_w)
        o["lu_f"] += bool(lu_f)

    def _lnx5_ingest(self, G):
        """attribute the previous action's masked board effect to its state-relative classes;
        record the abstract-state transition when graph memory is enabled."""
        if not self.lnx_recent:
            return
        sig, g0 = self.lnx_recent[-1]
        if g0.shape != G.shape:
            return                                   # level redraw: no effect attribution
        px = int((self._mask(g0) != self._mask(G)).sum())
        for key in self._keys_of(sig, g0):
            self._bump(key, eff=px >= EFFECT_PX)
        if LNX5_GRAPH:
            key = self._key_of(sig, g0)
            a0, a1 = self._astate(g0), self._astate(G)
            self.trans.setdefault((a0, key), {}).setdefault(a1, 0)
            self.trans[(a0, key)][a1] += 1
            self.astate_tried.setdefault(a0, set()).add(key)

    def _lnx_record_levelup(self, lvl, G):
        super()._lnx_record_levelup(lvl, G)
        window = self.lnx_recent[-10:]
        seen = set()
        prev_key = None
        for i, (sig, g) in enumerate(window):
            final = i == len(window) - 1
            for key in self._keys_of(sig, g):
                self._bump(key, lu_w=key not in seen, lu_f=final)
                seen.add(key)
            akey = self._key_of(sig, g)
            if LNX5_RICH and prev_key and akey and final:
                # evidence-derived composition candidate: the pair that closed the level
                self._bump(("seq", prev_key, akey), lu_w=True)
            prev_key = akey
        if LNX5_GRAPH and self.lnx_recent:
            self.astate_prog.add(self._astate(self.lnx_recent[-1][1]))
        if LNX5_RICH:
            for key in list(self.opt):
                if key[0] == "click" and self._certified(key) \
                        and ("drain", key[1]) not in self.opt:
                    self._bump(("drain", key[1]))    # register drain candidate (untested)

    # ------------------------------------------------- menu
    def _certified(self, key):
        o = self.opt.get(key)
        return o and o["n"] >= CERT_N and o["succ"] / o["n"] >= CERT_RATE

    def _adj_cells(self, G, c, d):
        mc = G == c
        md = G == d
        grow = np.zeros_like(md)
        grow[:-1] |= md[1:]; grow[1:] |= md[:-1]
        grow[:, :-1] |= md[:, 1:]; grow[:, 1:] |= md[:, :-1]
        return np.argwhere(mc & grow)

    def _iso_cells(self, G, c):
        mc = G == c
        n = np.zeros(G.shape, dtype=int)
        n[:-1] += mc[1:]; n[1:] += mc[:-1]
        n[:, :-1] += mc[:, 1:]; n[:, 1:] += mc[:, :-1]
        return np.argwhere(mc & (n == 0))

    def _applicable(self, key, G, avail):
        k = key[0]
        if k == "click":
            return 6 in avail and int((G == key[1]).sum()) > 0
        if k == "press":
            return key[1] in avail
        if k == "clickadj":
            return 6 in avail and len(self._adj_cells(G, key[1], key[2])) > 0
        if k == "clicklast":
            return 6 in avail and int((G == key[1]).sum()) == 1
        if k == "clickiso":
            return 6 in avail and len(self._iso_cells(G, key[1])) > 0
        if k == "drain":
            return 6 in avail and int((G == key[1]).sum()) > 0
        if k == "seq":
            return all(self._applicable(sub, G, avail) for sub in key[1:])
        return False

    def _key_name(self, key):
        k = key[0]
        if k == "click":
            return f"click a colour-{key[1]} cell"
        if k == "press":
            return f"press action {key[1]}"
        if k == "clickadj":
            return f"click a colour-{key[1]} cell ADJACENT to colour {key[2]}"
        if k == "clicklast":
            return f"click the LAST remaining colour-{key[1]} cell"
        if k == "clickiso":
            return f"click an ISOLATED colour-{key[1]} cell"
        if k == "drain":
            return f"click colour-{key[1]} cells REPEATEDLY until none respond"
        if k == "seq":
            return f"SEQUENCE: {self._key_name(key[1])} then {self._key_name(key[2])}"
        return str(key)

    def _articulations(self):
        """articulation abstract-states of the undirected transition graph (tiny DFS)."""
        adj = {}
        for (a0, _k), outs in self.trans.items():
            for a1 in outs:
                if a0 != a1:
                    adj.setdefault(a0, set()).add(a1)
                    adj.setdefault(a1, set()).add(a0)
        disc, low, arts, t = {}, {}, set(), [0]

        def dfs(u, parent):
            disc[u] = low[u] = t[0]; t[0] += 1
            children = 0
            for v in adj.get(u, ()):
                if v not in disc:
                    children += 1
                    dfs(v, u)
                    low[u] = min(low[u], low[v])
                    if parent is not None and low[v] >= disc[u]:
                        arts.add(u)
                elif v != parent:
                    low[u] = min(low[u], disc[v])
            if parent is None and children > 1:
                arts.add(u)
        for u in list(adj):
            if u not in disc:
                dfs(u, None)
        return arts

    def _lnx5_menu(self, G, latest):
        avail = [int(getattr(a, "value", a)) for a in (latest.available_actions or [])]
        self.lnx5_ids = {}
        cert, cand = [], []
        keys = set(self.opt)
        keys |= {("click", int(c)) for c in np.unique(G)} if 6 in avail else set()
        keys |= {("press", a) for a in avail if a not in (0, 6)}
        here = self._astate(G) if LNX5_GRAPH else None
        tried_here = self.astate_tried.get(here, set()) if LNX5_GRAPH else set()
        for key in sorted(keys, key=str):
            if not self._applicable(key, G, avail):
                continue
            o = self.opt.get(key, dict(n=0, succ=0, lu_w=0, lu_f=0))
            stat = (f"used {o['n']}, board-effect {o['succ']}/{o['n']}"
                    + (f" ({o['succ'] / o['n']:.0%})" if o["n"] else "")
                    + f"; level-up assoc: in-window {o['lu_w']}, final-action {o['lu_f']}")
            if key[0] == "click":
                stat += f"; {int((G == key[1]).sum())} such cells present"
            if LNX5_GRAPH and self._key_of_menu(key) not in tried_here and o["n"]:
                stat += "; UNTRIED in the current abstract state"
            (cert if self._certified(key) else cand).append((key, o, stat))
        cert.sort(key=lambda t: (-t[1]["lu_f"], -t[1]["lu_w"],
                                 -(t[1]["succ"] / t[1]["n"] if t[1]["n"] else 0)))
        lines = ["MENU (refer to items by id):"]
        if cert:
            lines.append("CERTIFIED OPTIONS (reliable, executable now):")
            for i, (key, o, stat) in enumerate(cert[:8]):
                mid = f"O{i + 1}"
                self.lnx5_ids[mid] = key
                lines.append(f"  {mid} {self._key_name(key)}: {stat}")
        cand.sort(key=lambda t: (t[1]["n"], -t[1]["lu_w"]))     # novel + evidence-derived first
        if cand:
            lines.append("CANDIDATES (uncertified; test_candidate runs a controlled trial):")
            for i, (key, o, stat) in enumerate(cand[:10]):
                mid = f"K{i + 1}"
                self.lnx5_ids[mid] = key
                lines.append(f"  {mid} {self._key_name(key)}: "
                             + ("NEVER TESTED" if not o["n"] else stat))
        if LNX5_GRAPH and here is not None:
            visits = sum(c for (a0, _k), outs in self.trans.items() if a0 == here
                         for c in outs.values())
            lines.append(f"STRUCTURE: current abstract state visited ~{visits} action(s); "
                         f"{len(tried_here)} option classes tried here; "
                         f"{len(self.astate_tried)} abstract states discovered"
                         + ("; a LEVEL-UP has occurred in this abstract state before"
                            if here in self.astate_prog else "")
                         + ("; this state is a BOTTLENECK (it connects otherwise separate "
                            "explored regions)" if here in self._articulations() else "") + ".")
        lines.append("OTHER: explore (forced broad exploration burst) | policy (deterministic "
                     "layer continues its own goal pursuit)")
        lines.append(f"BUDGET: step {self.xm_step}, consultations used {self.lnx_n}.")
        return lines

    @staticmethod
    def _key_of_menu(key):
        """the atomic key whose per-state tried-set governs the UNTRIED-here annotation."""
        return key if key[0] in ("click", "press") else \
            (("click", key[1]) if key[0] in ("clickadj", "clicklast", "clickiso", "drain")
             else key[1])

    def _lnx_packet(self, G, latest):
        return super()._lnx_packet(G, latest) + "\n" + "\n".join(self._lnx5_menu(G, latest))

    # ------------------------------------------------- selectors (THE experimental variable)
    def _eligible(self):
        return list(self.lnx5_ids) + ["explore", "policy"]

    def _det_decision(self):
        """the trivial fixed-priority rule (constant across all enrichment tests)."""
        certs = [(m, self.lnx5_ids[m]) for m in self.lnx5_ids if m.startswith("O")]
        lu = [m for m, k in certs if self.opt[k]["lu_f"] > 0] or \
             [m for m, k in certs if self.opt[k]["lu_w"] > 0]
        cands = [m for m in self.lnx5_ids if m.startswith("K")]
        if lu:
            return {"do": "execute_option", "id": lu[0], "times": 3}
        if cands:
            return {"do": "test_candidate", "id": cands[0]}
        return {"do": "policy"}

    def _lnx_infer(self, packet, G, latest):
        if LNX5_SEL == "random":
            pick = self._eligible()[self.lnx_rng.randint(len(self._eligible()))]
            if pick in ("explore", "policy"):
                d = {"do": pick}
            elif pick.startswith("O"):
                d = {"do": "execute_option", "id": pick, "times": int(self.lnx_rng.randint(1, 6))}
            else:
                d = {"do": "test_candidate", "id": pick}
            return "<random-selector>", {"interpretation": "", "directive": d}
        if LNX5_SEL == "det":
            return "<det-selector>", {"interpretation": "", "directive": self._det_decision()}
        # ---- llm (the det rule's choice is computed and logged as a shadow for every consult)
        self._shadow = self._det_decision()
        self.lnx5_llm_calls += 1
        text = _llm_generate(_SCHEMA5 + "\n\n" + packet + "\n\nJSON:")
        try:
            obj = _json.loads(text)
        except ValueError:
            m = re.search(r"\{.*\}", text, re.S)
            if not m:
                raise ValueError("no JSON object in response")
            obj = _json.loads(m.group(0))
        if not isinstance(obj.get("decision"), dict):
            raise ValueError("missing decision")
        return text, {"interpretation": obj.get("interpretation", ""),
                      "directive": obj["decision"]}

    # ------------------------------------------------- decision -> deterministic execution
    def _lnx_compile(self, directive, G, latest):
        """directive here is a MENU DECISION; legality/entry conditions enforced deterministically."""
        do = directive.get("do")
        if do == "explore":
            self.xm_burst = max(self.xm_burst, 16)
            return []
        if do in ("execute_option", "test_candidate"):
            key = self.lnx5_ids.get(str(directive.get("id", "")))
            avail = [int(getattr(a, "value", a)) for a in (latest.available_actions or [])]
            if key is None or not self._applicable(key, G, avail):
                self.log(f"[lnx5] {self.game} s{self.xm_step} decision id invalid/inapplicable "
                         f"-> policy")
                return []
            try:
                times = max(1, min(10, int(directive.get("times") or 1)))
            except (TypeError, ValueError):
                times = 1
            if do == "test_candidate":
                times = 2                                    # controlled trial closes the loop
            return self._compile_key(key, G, times, do)
        return []                                            # policy

    def _cells_for(self, key, G):
        k = key[0]
        if k in ("click", "drain", "clicklast"):
            return np.argwhere(G == key[1])
        if k == "clickadj":
            return self._adj_cells(G, key[1], key[2])
        if k == "clickiso":
            return self._iso_cells(G, key[1])
        return None

    def _compile_key(self, key, G, times, do):
        tagk = str(key).replace(" ", "")
        if key[0] == "press":
            return [(key[1], None, f"lnx{self.lnx_n} {do} {tagk} #{j}") for j in range(times)]
        if key[0] == "seq":
            probes = []
            for j in range(min(times, 5)):
                for sub in key[1:]:
                    probes += self._compile_key(sub, G, 1, do)
            return [(a, d, f"lnx{self.lnx_n} {do} {tagk} #{j}")
                    for j, (a, d, _t) in enumerate(probes[:10])]
        cells = self._cells_for(key, G)
        if cells is None or not len(cells):
            return []
        if key[0] == "drain":
            times = min(10, len(cells))
        idx = self.lnx_rng.choice(len(cells), size=min(times, len(cells)), replace=False)
        return [(6, {"x": int(cells[i][1]), "y": int(cells[i][0])},
                 f"lnx{self.lnx_n} {do} {tagk} #{j}")
                for j, i in enumerate(np.atleast_1d(idx))]

    # ------------------------------------------------- consultation cadence + shadow logging
    def _lnx_maybe_consult(self, G, latest):
        if LNX5_CADENCE and self.lnx_n > 0:
            lvl = max(self.level, self.lnx_seen_level)
            last_lu = self.lnx_levelups[-1]["step"] if self.lnx_levelups else 0
            certs = sum(1 for k in self.opt if self._certified(k))
            event = (lvl != self.lnx5_lvl_seen                       # a level completed
                     or certs > self.lnx5_cert_seen                  # menu materially changed
                     or self.xm_step - max(self.lnx_last, last_lu) >= 300)   # progress stalled
            if not event:
                return
        n0 = len(self.lnx_log)
        super()._lnx_maybe_consult(G, latest)
        if len(self.lnx_log) > n0:
            self.lnx5_lvl_seen = max(self.level, self.lnx_seen_level)
            self.lnx5_cert_seen = sum(1 for k in self.opt if self._certified(k))
            if self._shadow is not None:
                self.lnx_log[-1]["det_shadow"] = self._shadow
                self._shadow = None

    # ------------------------------------------------- loop
    def choose_action(self, frames, latest):
        G = np.asarray(latest.frame[-1])
        self._lnx5_ingest(G)
        return super().choose_action(frames, latest)
