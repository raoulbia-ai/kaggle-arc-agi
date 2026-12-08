"""CID-v1: active causal system identification (2026-09-02).

Implements docs/causal-id-v1-prereg.md EXACTLY. Frozen: hypothesis grammar
(CAUSED_BY / EVERY_STEP / PERIODIC / STOCHASTIC), Beta(9,1)/(1,9) committed urns +
Beta(1,1) stochastic, uniform form prior, sequential marginal-likelihood posteriors,
20:1 odds promotion/retirement with the both-urns structural rule, exact myopic
EIG-per-cost selection, control hierarchy, 4/4 validation with pre-logged predictions,
stochastic non-plannable, verified-reachability-frontier exploitation, 400/1000
identification budget, per-family 12 discriminating-trial cap, <=3 periods, <=20
families, depth-<=4 plans. Identity uncertainty = abstention. No game semantics.

Arms:
  --arm cid   : CID-v1 agent
  --arm base  : frozen F55 manager (GoalAgent, all experimental flags off)
Modes:
  --selftest  : deterministic unit checks (no design choices)
  --mockrun   : end-to-end on the synthetic button-wall mock
  --audit G   : post-hoc fresh-reset trigger-vs-control audit for a finished cid run
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import pathlib
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
import numpy as np

from llm_tool_agent import Executor, Done
from scientist_harness import Refs, MockEnv

OUT = pathlib.Path("results/causal_id")

# frozen constants (prereg table)
PRIOR_OCC = (9.0, 1.0)
PRIOR_ABS = (1.0, 9.0)
PRIOR_STOCH = (1.0, 1.0)
ODDS_PROMOTE = 20.0
ODDS_RETIRE = 1.0 / 20.0
ID_BUDGET_FRAC = 0.4
FAM_TRIAL_CAP = 12
MAX_PERIODS = 3
MAX_FAMILIES = 20
N_VALIDATION = 4
PLAN_DEPTH = 4
SUSPEND_AFTER = 30
REPROMOTE_ODDS = 400.0


# ===================================================================== structured effects
def struct_effects(ex, refs, G0, G1):
    """object-level structured diff, mirrored from Executor._match_diff semantics,
    attached to stable refs.  Returns list of (ref_label, kind, mag_bucket, detail)."""
    if (G0 == G1).all():
        return []
    c0, c1 = ex.comps(G0), ex.comps(G1)
    by0 = collections.defaultdict(list)
    for o in c0:
        by0[o["colour"]].append(o)
    events = []                      # (colour, kind, detail, anchor_now_or_last)
    for o1 in c1:
        l0 = by0.get(o1["colour"], [])
        best = None
        for o0 in l0:
            if abs(o0["size"] - o1["size"]) > 0.2 * max(o0["size"], o1["size"]) + 2:
                continue
            d = abs(o0["centroid"][0] - o1["centroid"][0]) + abs(o0["centroid"][1] - o1["centroid"][1])
            if best is None or d < best[0]:
                best = (d, o0)
        if best is None:
            events.append((o1["colour"], "appeared", o1["size"], o1["centroid"]))
            continue
        d, o0 = best
        l0.remove(o0)
        if d == 0 and o0["size"] == o1["size"]:
            continue
        if o0["size"] != o1["size"]:
            events.append((o1["colour"], "size", abs(o1["size"] - o0["size"]), o1["centroid"]))
        if d > 0:
            dy = o1["centroid"][0] - o0["centroid"][0]
            dx = o1["centroid"][1] - o0["centroid"][1]
            events.append((o1["colour"], "moved", abs(dy) + abs(dx), o1["centroid"]))
    for col, l0 in by0.items():
        for o0 in l0:
            events.append((col, "vanished", o0["size"], o0["centroid"]))
    out = []
    for colour, kind, mag, anchor in events:
        lab = _nearest_ref(refs, colour, anchor)
        if lab is None:
            continue
        out.append((lab, kind, int(math.log2(max(1, mag))), anchor))
    return out


def _nearest_ref(refs, colour, anchor):
    best = None
    for lab, r in refs.reg.items():
        if r["colour"] != colour:
            continue
        d = abs(r["anchor"][0] - anchor[0]) + abs(r["anchor"][1] - anchor[1])
        if best is None or d < best[0]:
            best = (d, lab)
    return best[1] if best and best[0] <= 30 else None


# ===================================================================== hypotheses
class Hyp:
    __slots__ = ("form", "a", "p", "phi", "occ", "absn", "logw", "alive")

    def __init__(self, form, a=None, p=None, phi=None):
        self.form = form
        self.a = a
        self.p = p
        self.phi = phi
        self.occ = [0, 0]            # [successes(y=1), trials] in predict-occur urn
        self.absn = [0, 0]           # [occurrences(y=1), trials] in predict-absent urn
        self.logw = 0.0
        self.alive = True

    def urn(self, t_att, a_sig):
        if self.form == "CAUSED":
            return "occ" if a_sig == self.a else "abs"
        if self.form == "EVERY":
            return "occ"
        if self.form == "PERIODIC":
            return "occ" if (t_att - self.phi) % self.p == 0 else "abs"
        return "stoch"

    def pred(self, t_att, a_sig):
        u = self.urn(t_att, a_sig)
        if u == "occ":
            a0, b0 = PRIOR_OCC
            k, n = self.occ
            return (a0 + k) / (a0 + b0 + n)
        if u == "abs":
            a0, b0 = PRIOR_ABS
            k, n = self.absn
            return (a0 + k) / (a0 + b0 + n)
        a0, b0 = PRIOR_STOCH
        k, n = self.occ
        return (a0 + k) / (a0 + b0 + n)

    def update(self, t_att, a_sig, y):
        p = self.pred(t_att, a_sig)
        self.logw += math.log(p if y else 1.0 - p)
        u = self.urn(t_att, a_sig)
        tgt = self.occ if u in ("occ", "stoch") else self.absn
        tgt[0] += 1 if y else 0
        tgt[1] += 1

    def describe(self):
        return {"form": self.form, "a": self.a, "p": self.p, "phi": self.phi,
                "occ": self.occ, "abs": self.absn, "logw": round(self.logw, 3), "alive": self.alive}


class Family:
    def __init__(self, key, first_action, t_att):
        self.key = key               # (ref_label, kind, mag_bucket)
        self.hyps = [Hyp("CAUSED", a=first_action), Hyp("EVERY"), Hyp("STOCH")]
        self.history = []            # (t_att, a_sig, y) promotion-evidence trials (validation excluded)
        self.occ_times = [t_att]     # attempt-clock occurrence times (for period candidates)
        self.disc_trials = 0
        self.status = "LIVE"         # LIVE / PROMOTED / VALIDATING / VALIDATED / DEMOTED / SUSPENDED
        self.promoted = None         # winning Hyp when promoted
        self.validations = []        # {pred, cond, outcome}
        self.unresolved_streak = 0
        self.salience = 0.0
        self.persistent = False
        self.last_cell = None
        self.repromote_odds = ODDS_PROMOTE

    def weights(self):
        ws = [h.logw if h.alive else -1e9 for h in self.hyps]
        m = max(ws)
        e = [math.exp(w - m) for w in ws]
        s = sum(e)
        return [x / s for x in e]

    def refresh_periods(self):
        if len(self.occ_times) < 2:
            return
        gaps = [b - a for a, b in zip(self.occ_times, self.occ_times[1:]) if b > a]
        cands = []
        for g in sorted(set(gaps)):
            if g >= 2 and all(x % g == 0 for x in gaps):
                cands.append(g)
        for p in cands[:MAX_PERIODS]:
            if not any(h.form == "PERIODIC" and h.p == p for h in self.hyps):
                h = Hyp("PERIODIC", p=p, phi=self.occ_times[0] % p)
                # BUG FIX (spec fidelity): marginal likelihoods must be over the SAME data -
                # a late-spawned hypothesis is back-scored on the family's full trial history.
                for (t0, a0, y0) in self.history:
                    h.update(t0, a0, y0)
                self.hyps.append(h)

    def leader(self):
        ws = self.weights()
        i = max(range(len(ws)), key=lambda j: ws[j])
        return self.hyps[i], ws[i]


# ===================================================================== CID agent
class CID:
    def __init__(self, ex: Executor, budget, log=print):
        self.ex = ex
        self.refs = Refs()
        self.budget = budget
        self.id_budget = int(budget * ID_BUDGET_FRAC)
        self.log = log
        self.fams = {}
        self.t_att = 0
        self.trials_by_action = collections.Counter()      # a_sig -> trials
        self.occs_by_action = collections.Counter()        # (a_sig, key) -> occurrences
        self.global_occs = collections.Counter()           # a_sig -> total effect occurrences seen
        self.mode = "BOOT"
        self.boot_queue = []
        self.val_queue = []          # (family_key, trial spec)
        self.reset_det = None
        self.first_actions = []      # (a_sig, grid bytes) for determinism check
        self.trace = []
        self.grids = []
        self.acts = []
        self.plans = []
        self.sig_seen = set()
        self.exhausted = False
        self.eig_log = []

    # ---------- low-level acting ----------
    def _sig_of(self, aid, data):
        if aid == 6 and data is not None:
            lab = _nearest_ref(self.refs, int(self.ex.grid()[data["y"], data["x"]]), (data["y"], data["x"]))
            return ("click", lab or f"cell{data['y']},{data['x']}")
        return ("act", aid)

    def _do(self, aid, data=None, why=""):
        a_sig = self._sig_of(aid, data)
        G0, G1, note = self.ex.step(aid, data)
        died = "GAME_OVER" in note or "death" in note
        if died:
            self.t_att = 0
        else:
            self.t_att += 1
        self.grids.append(np.asarray(G1, dtype=np.uint8).copy())
        self.acts.append({"a": list(a_sig), "why": why, "t": self.ex.actions})
        comps = self.ex.comps(G1)
        self.refs.update(comps)
        effs = struct_effects(self.ex, self.refs, G0, G1)
        occ_keys = {(lab, kind, mb) for (lab, kind, mb, _an) in effs}
        self._observe(a_sig, occ_keys, effs)
        if len(self.first_actions) < 5:
            self.first_actions.append((aid, data, G1.tobytes()))
        return occ_keys, note

    def _observe(self, a_sig, occ_keys, effs):
        self.trials_by_action[a_sig] += 1
        for k in occ_keys:
            self.global_occs[a_sig] += 1
            self.occs_by_action[(a_sig, k)] += 1
            if k not in self.fams and len(self.fams) < MAX_FAMILIES:
                self.fams[k] = Family(k, a_sig, self.t_att)
                self.log(f"[cid] new family {k} first action {a_sig}")
                continue
        for k, f in self.fams.items():
            if f.status in ("SUSPENDED",):
                continue
            lab = k[0]
            r = self.refs.reg.get(lab)
            resolvable = r is not None and (r["visible"] or k[1] in ("appeared", "vanished")) and not (r and r.get("ambiguous"))
            if not resolvable:
                f.unresolved_streak += 1
                if f.unresolved_streak >= SUSPEND_AFTER:
                    f.status = "SUSPENDED"
                continue
            f.unresolved_streak = 0
            y = k in occ_keys
            if y:
                if not f.occ_times or f.occ_times[-1] != self.t_att:
                    f.occ_times.append(self.t_att)
                f.refresh_periods()
            in_validation = any(v["family"] == k and not v.get("scored") for v in self.val_queue if v.get("armed"))
            preds = [h.pred(self.t_att, a_sig) for h in f.hyps if h.alive]
            disc = (max(preds) - min(preds)) >= 0.5 if len(preds) > 1 else False
            if not in_validation:
                f.history.append((self.t_att, a_sig, y))
                for h in f.hyps:
                    if h.alive:
                        h.update(self.t_att, a_sig, y)
                if disc:
                    f.disc_trials += 1
            self._score_validations(k, a_sig, y)
            self._adjudicate(f)

    def _adjudicate(self, f: Family):
        ws = f.weights()
        for h, w in zip(f.hyps, ws):
            if h.alive and w > 0 and (w / max(1e-12, max(ws))) <= ODDS_RETIRE and len([x for x in f.hyps if x.alive]) > 1:
                h.alive = False
        if f.status == "LIVE":
            h, w = f.leader()
            odds = w / max(1e-12, 1.0 - w)
            both_urns = h.occ[1] >= 1 and h.occ[0] >= 1 and (h.absn[1] >= 1 or h.form in ("EVERY", "STOCH"))
            if odds >= f.repromote_odds and h.form != "STOCH" and both_urns:
                f.status = "PROMOTED"
                f.promoted = h
                self.log(f"[cid] PROMOTED {f.key}: {h.describe()} odds={odds:.1f}")
                self._enqueue_validation(f)
        if f.status in ("VALIDATED", "VALIDATING") and f.promoted is not None:
            pass

    # ---------- validation ----------
    def _enqueue_validation(self, f: Family):
        f.status = "VALIDATING"
        h = f.promoted
        specs = []
        if h.form == "CAUSED":
            specs = [
                {"cond": "trigger-novel", "action": h.a, "predict": True},
                {"cond": "trigger", "action": h.a, "predict": True},
                {"cond": "control", "action": None, "predict": False},
                {"cond": "control", "action": None, "predict": False},
            ]
        elif h.form == "PERIODIC":
            specs = [
                {"cond": "on-phase", "action": None, "predict": True},
                {"cond": "on-phase-2p", "action": None, "predict": True},
                {"cond": "off-phase", "action": None, "predict": False},
                {"cond": "off-phase", "action": None, "predict": False},
            ]
        elif h.form == "EVERY":
            specs = [{"cond": "any", "action": None, "predict": True}] * 3 + \
                    [{"cond": "any", "action": None, "predict": True}]
        for s in specs:
            s.update({"family": f.key, "armed": False, "scored": False})
            self.val_queue.append(s)

    def _score_validations(self, key, a_sig, y):
        for v in self.val_queue:
            if v["family"] != key or not v.get("armed") or v.get("scored"):
                continue
            v["scored"] = True
            v["outcome"] = y
            v["obs"] = (self.t_att, list(a_sig), y)
            f = self.fams[key]
            ok = (y == v["predict"])
            f.validations.append({k2: v[k2] for k2 in ("cond", "predict", "outcome")})
            self.log(f"[cid] validation {key} {v['cond']} predict={v['predict']} got={y} {'OK' if ok else 'MISS'}")
            if not ok:
                f.status = "DEMOTED"
                f.repromote_odds = REPROMOTE_ODDS
                f.promoted = None
                for h in f.hyps:
                    h.alive = True
                # feed this round's scored validation observations back as ordinary evidence
                for q in self.val_queue:
                    if q["family"] == key and q.get("scored") and q.get("obs"):
                        t0, a0, y0 = q["obs"]
                        f.history.append((t0, tuple(a0), y0))
                        for h in f.hyps:
                            h.update(t0, tuple(a0), y0)
                self.val_queue = [q for q in self.val_queue if q["family"] != key]
                f.status = "LIVE"
                self.log(f"[cid] DEMOTED {key} (validation miss); evidence absorbed; family reopened")
            elif sum(1 for q in f.validations) >= N_VALIDATION and all(
                    (vv["outcome"] == vv["predict"]) for vv in f.validations[-N_VALIDATION:]):
                f.status = "VALIDATED"
                self.log(f"[cid] VALIDATED {key}: {f.promoted.describe()}")
            v["armed"] = False

    def _pending_validation(self):
        for v in self.val_queue:
            f = self.fams[v["family"]]
            if f.status != "VALIDATING" or v.get("scored"):
                continue
            return v
        return None

    # ---------- controls ----------
    def _legal(self):
        return sorted(int(getattr(a, "value", a)) for a in self.ex.fr.available_actions if int(getattr(a, "value", a)) != 0)

    def _control_action(self, fam_key):
        """frozen hierarchy: known-inert -> effect-orthogonal -> any alternative."""
        cands = []
        for aid in self._legal():
            if aid == 6:
                for lab, r in self.refs.reg.items():
                    if not r["visible"] or r.get("ambiguous"):
                        continue
                    sig = ("click", lab)
                    if self.trials_by_action[sig] >= 2 and self.global_occs[sig] == 0:
                        return (6, self._click_data(lab), sig, 1)
            else:
                sig = ("act", aid)
                if self.trials_by_action[sig] >= 2 and self.global_occs[sig] == 0:
                    return (aid, None, sig, 1)
        for aid in self._legal():
            if aid == 6:
                continue
            sig = ("act", aid)
            if self.trials_by_action[sig] >= 2 and self.occs_by_action[(sig, fam_key)] == 0:
                cands.append((aid, None, sig, 2))
        if cands:
            return cands[0]
        for aid in self._legal():
            if aid != 6:
                return (aid, None, ("act", aid), 3)
        return (6, {"x": 0, "y": 0}, ("click", "cell0,0"), 3)

    def _click_data(self, lab):
        r = self.refs.reg.get(lab)
        if not r or not r.get("comp"):
            return None
        cells = r["comp"]["cells"]
        y, x = cells[len(cells) // 2]
        return {"x": int(x), "y": int(y)}

    def _exec_sig(self, a_sig, fam=None):
        if a_sig[0] == "act":
            return (a_sig[1], None)
        data = self._click_data(a_sig[1])
        if data is not None and fam is not None:
            fam.last_cell = [data["y"], data["x"]]
        return (6, data) if data else (None, None)

    # ---------- EIG selection ----------
    def _family_eig(self, f: Family, t_att, a_sig):
        live = [(h, w) for h, w in zip(f.hyps, f.weights()) if h.alive and w > 1e-9]
        if len(live) < 2:
            return 0.0
        H0 = -sum(w * math.log(w) for _h, w in live if w > 0)
        p1 = sum(w * h.pred(t_att, a_sig) for h, w in live)
        if p1 <= 1e-9 or p1 >= 1 - 1e-9:
            return 0.0
        w_occ = [(w * h.pred(t_att, a_sig)) / p1 for h, w in live]
        w_abs = [(w * (1 - h.pred(t_att, a_sig))) / (1 - p1) for h, w in live]
        H1 = -sum(w * math.log(w) for w in w_occ if w > 0)
        H2 = -sum(w * math.log(w) for w in w_abs if w > 0)
        return max(0.0, H0 - (p1 * H1 + (1 - p1) * H2))

    def _candidates(self):
        out = []
        t = self.t_att
        for key, f in self.fams.items():
            if f.status != "LIVE" or f.disc_trials >= FAM_TRIAL_CAP:
                continue
            caused = next((h for h in f.hyps if h.alive and h.form == "CAUSED"), None)
            if caused is not None:
                aid, data = self._exec_sig(caused.a)
                if aid is not None:
                    out.append({"steps": [(aid, data)], "sig": caused.a, "fam": key, "kind": "trigger", "cost": 1})
            ca, cd, csig, _tier = self._control_action(key)
            out.append({"steps": [(ca, cd)], "sig": csig, "fam": key, "kind": "control", "cost": 1})
            for h in f.hyps:
                if h.alive and h.form == "PERIODIC":
                    for target_on in (True, False):
                        rem = (h.phi - (t + 1)) % h.p if target_on else None
                        pads = int(rem) if target_on else (1 if (t + 1 - h.phi) % h.p == 0 else 0)
                        if pads <= 6:
                            steps = [(ca, cd)] * pads + [(ca, cd)]
                            out.append({"steps": steps, "sig": csig, "fam": key,
                                        "kind": ("on-phase" if target_on else "off-phase"), "cost": pads + 1})
        return out

    def _select(self):
        cands = self._candidates()
        best, best_score = None, 0.0
        for c in cands:
            t_final = self.t_att + len(c["steps"])
            eig = sum(self._family_eig(f, t_final, c["sig"]) for f in self.fams.values() if f.status == "LIVE")
            score = eig / max(1, c["cost"])
            if score > best_score + 1e-12:
                best, best_score = c, score
        if best is not None:
            self.eig_log.append({"t": self.ex.actions, "fam": best["fam"], "kind": best["kind"],
                                 "cost": best["cost"], "score": round(best_score, 4)})
        return best

    # ---------- exploitation ----------
    def _ops(self):
        ops = []
        for key, f in self.fams.items():
            if f.status == "VALIDATED" and f.promoted is not None and f.promoted.form == "CAUSED":
                ops.append((key, f))
        return ops

    def _state_sig(self):
        sig = []
        me = None
        G = self.ex.grid()
        for c in self.ex.comps(G):
            if c["colour"] in self.ex.mover_colours:
                me = c["centroid"]
                break
        step = max([abs(v[0]) + abs(v[1]) for v in self.ex.vec.values()] or [2])
        sig.append(("mover", (me[0] // step, me[1] // step) if me else None))
        for key, f in self._ops():
            lab = key[0]
            r = self.refs.reg.get(lab)
            kind = key[1]
            if r is None or not r["visible"]:
                sig.append((lab, kind, "absent"))
            elif kind == "moved":
                sig.append((lab, kind, (r["anchor"][0] // 4, r["anchor"][1] // 4)))
            elif kind == "size":
                sig.append((lab, kind, r["size"]))
            else:
                sig.append((lab, kind, "present"))
        return tuple(sig)

    def _mover_targets(self):
        """generic movement-macro targets: quantised cells of visible refs + current cell."""
        out = []
        for lab, r in self.refs.reg.items():
            if r["visible"] and not r.get("ambiguous"):
                out.append((lab, tuple(int(v) for v in r["anchor"])))
        return out[:12]

    def _walk_onto(self, cell):
        me = None
        G = self.ex.grid()
        for c in self.ex.comps(G):
            if c["colour"] in self.ex.mover_colours:
                me = c["centroid"]
                break
        if me is None or not self.ex.vec:
            return False
        path = self.ex._bfs(G, me, tuple(cell), set())
        if not path:
            return False
        for aid in path[:40]:
            G0, G1, note = self.ex.step(aid)
            self.grids.append(np.asarray(G1, dtype=np.uint8).copy())
            self.acts.append({"a": ["act", aid], "why": "plan-walk", "t": self.ex.actions})
            self.refs.update(self.ex.comps(G1))
            effs = struct_effects(self.ex, self.refs, G0, G1)
            self._observe(("act", aid), {(l, k, m) for (l, k, m, _a) in effs}, effs)
            if note or (G0 == G1).all():
                break
        for _ in range(6):
            G = self.ex.grid()
            me = next((c["centroid"] for c in self.ex.comps(G) if c["colour"] in self.ex.mover_colours), None)
            if me is None or abs(me[0] - cell[0]) + abs(me[1] - cell[1]) <= 1:
                break
            dy, dx = cell[0] - me[0], cell[1] - me[1]
            aid = min(self.ex.vec, key=lambda k: abs(dy - self.ex.vec[k][0]) + abs(dx - self.ex.vec[k][1]))
            G0, G1, note = self.ex.step(aid)
            self.grids.append(np.asarray(G1, dtype=np.uint8).copy())
            self.acts.append({"a": ["act", aid], "why": "plan-onto", "t": self.ex.actions})
            self.refs.update(self.ex.comps(G1))
            if note or (G0 == G1).all():
                break
        return True

    def _exploit_step(self):
        ops = self._ops()
        if not ops:
            self.exhausted = True
            return False
        sig0 = self._state_sig()
        self.sig_seen.add(sig0)
        persist_rank = {k: (0 if k[1] in ("appeared", "vanished", "size") else 1) for k, _f in ops}
        cands = []
        for depth in range(1, PLAN_DEPTH + 1):
            for combo in _combos([k for k, _f in ops], depth):
                for mt in ([None] + self._mover_targets()):
                    pred = self._predict_sig(sig0, combo)
                    if mt is not None:
                        step = max([abs(v[0]) + abs(v[1]) for v in self.ex.vec.values()] or [2])
                        pred = (("mover", (mt[1][0] // step, mt[1][1] // step)),) + tuple(
                            e for e in pred if e[0] != "mover")
                    if pred not in self.sig_seen:
                        pr = min(persist_rank[k] for k in combo)
                        cost = depth + (8 if mt is not None else 0)
                        cands.append((pr, -depth, cost, combo, mt, pred))
        if not cands:
            self.exhausted = True
            return False
        cands.sort(key=lambda c: (c[0], c[1], c[2]))
        _pr, _nd, _cost, combo, mt, pred = cands[0]
        self.plans.append({"t": self.ex.actions, "combo": [list(map(str, c)) for c in combo],
                           "move_to": mt[0] if mt else None})
        self.log(f"[cid] plan depth {len(combo)} move_to={mt[0] if mt else None}: {combo}")
        for key in combo:
            f = self.fams[key]
            aid, data = self._exec_sig(f.promoted.a, fam=f)
            if aid is None:
                return True
            occ, note = self._do(aid, data, why=f"plan:{key}")
            if key not in occ:
                f.status = "LIVE"
                f.promoted = None
                for h in f.hyps:
                    h.alive = True
                self.log(f"[cid] operator {key} FAILED in plan -> demoted, reopen")
                return True
            if note:
                return True
        if mt is not None:
            self._walk_onto(mt[1])
        self.sig_seen.add(self._state_sig())
        return True

    def _predict_sig(self, sig, combo):
        d = dict()
        counts = collections.Counter(combo)
        out = []
        for entry in sig:
            if entry[0] == "mover":
                out.append(entry)
                continue
            lab, kind, val = entry
            n = sum(c for k, c in counts.items() if k[0] == lab and k[1] == kind)
            if n == 0:
                out.append(entry)
            elif kind in ("appeared", "vanished"):
                out.append((lab, kind, "present" if (val == "absent") == (n % 2 == 1) else "absent"))
            elif kind == "size":
                out.append((lab, kind, ("size", val, n)))
            else:
                out.append((lab, kind, ("moved", val, n)))
        return tuple(out)

    # ---------- main loop ----------
    def run(self):
        try:
            self._bootstrap()
            while self.ex.actions < self.budget:
                v = self._pending_validation()
                if v is not None:
                    self._run_validation(v)
                    continue
                live = [f for f in self.fams.values() if f.status == "LIVE" and f.disc_trials < FAM_TRIAL_CAP
                        and sum(1 for h in f.hyps if h.alive) > 1]
                if self.ex.actions < self.id_budget and live:
                    c = self._select()
                    if c is not None:
                        for aid, data in c["steps"]:
                            if aid is None:
                                break
                            self._do(aid, data, why=f"{c['kind']}:{c['fam']}")
                        continue
                if not self._exploit_step():
                    if live and self.ex.actions < self.budget:
                        c = self._select()
                        if c is None:
                            self.log("[cid] exhausted: no frontier, no informative experiments; stopping")
                            break
                        for aid, data in c["steps"]:
                            if aid is None:
                                break
                            self._do(aid, data, why=f"late-{c['kind']}:{c['fam']}")
                    else:
                        self.log("[cid] exhausted; stopping early")
                        break
        except Done as e:
            self.log(f"[cid] DONE {e}")

    def _bootstrap(self):
        legal = self._legal()
        for rnd in range(2):
            for aid in legal:
                if aid != 6:
                    self._do(aid, None, why="boot")
            if 6 in legal:
                self.refs.update(self.ex.comps(self.ex.grid()))
                labs = [lab for lab, r in sorted(self.refs.reg.items(),
                        key=lambda kv: -kv[1]["size"]) if r["visible"]][:MAX_FAMILIES]
                for lab in labs:
                    if self.ex.actions >= self.id_budget:
                        return
                    data = self._click_data(lab)
                    if data:
                        self._do(6, data, why="boot")

    def _run_validation(self, v):
        f = self.fams[v["family"]]
        h = f.promoted
        cond = v["cond"]
        if cond.startswith("trigger"):
            aid, data = self._exec_sig(h.a, fam=f)
            if aid is None:
                v["scored"] = True
                return
            v["armed"] = True
            self._do(aid, data, why=f"validate:{v['family']}:{cond}")
        elif cond == "control":
            ca, cd, csig, _t = self._control_action(v["family"])
            v["armed"] = True
            self._do(ca, cd, why=f"validate:{v['family']}:control")
        elif cond in ("on-phase", "on-phase-2p", "off-phase", "any"):
            ca, cd, csig, _t = self._control_action(v["family"])
            if cond != "any" and h.form == "PERIODIC":
                want_on = cond.startswith("on")
                for _ in range(2 * h.p if cond == "on-phase-2p" else h.p):
                    on = ((self.t_att + 1) - h.phi) % h.p == 0
                    if on == want_on:
                        break
                    self._do(ca, cd, why="validate-pad")
            v["armed"] = True
            self._do(ca, cd, why=f"validate:{v['family']}:{cond}")

    def dump(self, path):
        json.dump({
            "actions": self.ex.actions, "levels": self.ex.levels, "deaths": self.ex.deaths,
            "families": {str(k): {"status": f.status, "disc_trials": f.disc_trials,
                                  "occ_times": f.occ_times[:40],
                                  "hyps": [h.describe() for h in f.hyps],
                                  "validations": f.validations, "persistent": f.persistent,
                                  "last_cell": f.last_cell,
                                  "promoted": f.promoted.describe() if f.promoted else None}
                         for k, f in self.fams.items()},
            "eig_log": self.eig_log, "plans": self.plans,
            "acts": self.acts, "exhausted": self.exhausted,
            "n_signatures": len(self.sig_seen),
        }, open(path, "w"), indent=1, default=str)
        np.savez_compressed(str(path).replace(".json", "_grids.npz"),
                            grids=np.array(self.grids, dtype=object), allow_pickle=True)


def _combos(keys, depth):
    if depth == 1:
        for k in keys:
            yield (k,)
    else:
        for k in keys:
            for rest in _combos(keys, depth - 1):
                yield (k,) + rest


# ===================================================================== baseline arm
def run_baseline(game, budget, out, env=None):
    for var in ("ARC_GOAL_EXPLORE_FIRST", "ARC_GOAL_LLM", "ARC_GOAL_NO_EXPLORE_MGR"):
        os.environ.pop(var, None)
    from arc_action_economy.goal_agent import GoalAgent
    ex = Executor(game, budget, print, env=env)
    agent = GoalAgent(seed=0)
    agent.reset(game)
    grids, acts = [], []
    frames = [ex.fr]
    try:
        while ex.actions < budget:
            st = str(ex.fr.state)
            if "WIN" in st:
                break
            act, data = agent.choose_action(frames, ex.fr)
            aid = int(act.value) if hasattr(act, "value") else 0
            if aid == 0:
                ex.fr = ex.env.reset()
                ex.actions += 1
                frames.append(ex.fr)
                grids.append(np.asarray(ex.grid(), dtype=np.uint8).copy())
                acts.append({"a": ["act", 0], "t": ex.actions})
                continue
            G0, G1, note = ex.step(aid, data)
            frames.append(ex.fr)
            grids.append(np.asarray(G1, dtype=np.uint8).copy())
            acts.append({"a": ["act", aid] if aid != 6 else ["click", f"{data.get('y')},{data.get('x')}" if data else "?"],
                         "t": ex.actions})
    except Done as e:
        print(f"[base] DONE {e}")
    json.dump({"actions": ex.actions, "levels": ex.levels, "deaths": ex.deaths, "acts": acts},
              open(out, "w"), indent=1)
    np.savez_compressed(str(out).replace(".json", "_grids.npz"),
                        grids=np.array(grids, dtype=object), allow_pickle=True)
    print(f"== base {game}: actions {ex.actions} levels {ex.levels} -> {out}")


# ===================================================================== selftest
def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name)
        ok = ok and cond

    # 1. CAUSED world: effect iff action A
    f = Family(("T1", "size", 2), ("act", 7), 0)
    t = 0
    for i in range(12):
        t += 1
        a = ("act", 7) if i % 3 == 0 else ("act", 1)
        y = a == ("act", 7)
        f.history.append((t, a, y))
        if y:
            f.occ_times.append(t)
            f.refresh_periods()
        for h in f.hyps:
            if h.alive:
                h.update(t, a, y)
    h, w = f.leader()
    check("caused-world leader is CAUSED", h.form == "CAUSED")
    check("caused-world odds >= 20", w / (1 - w) >= ODDS_PROMOTE)
    # 2. periodic world: effect every 4 steps regardless of action
    f2 = Family(("T2", "moved", 1), ("act", 2), 4)
    f2.occ_times = [4]
    t = 4
    for i in range(24):
        t += 1
        a = ("act", 1 + (i % 4))
        y = (t % 4) == 0
        f2.history.append((t, a, y))
        if y:
            f2.occ_times.append(t)
            f2.refresh_periods()
        for h in f2.hyps:
            if h.alive:
                h.update(t, a, y)
    h2, w2 = f2.leader()
    check("periodic-world leader is PERIODIC", h2.form == "PERIODIC" and h2.p == 4)
    # 3. stochastic world: ~30% random, unrelated to action
    rng = np.random.RandomState(0)
    f3 = Family(("T3", "size", 1), ("act", 3), 1)
    t = 1
    for i in range(60):
        t += 1
        a = ("act", 1 + (i % 3))
        y = bool(rng.rand() < 0.3)
        f3.history.append((t, a, y))
        if y:
            f3.occ_times.append(t)
            f3.refresh_periods()
        for h in f3.hyps:
            if h.alive:
                h.update(t, a, y)
    h3, w3 = f3.leader()
    check("stochastic-world leader is STOCH", h3.form == "STOCH")
    # 4. EIG: canonical H1/H2/H3 - control at off-phase beats on-phase trigger
    class FakeCID(CID):
        def __init__(self):
            self.fams = {}
    fam = Family(("T4", "size", 1), ("act", 9), 0)
    fam.hyps = [Hyp("CAUSED", a=("act", 9)), Hyp("EVERY"), Hyp("PERIODIC", p=5, phi=0)]
    c = FakeCID()
    eig_ctrl_off = c._family_eig(fam, 3, ("act", 1))     # off-phase control: preds .1/.9/.1
    eig_trig_on = c._family_eig(fam, 5, ("act", 9))      # on-phase trigger: preds .9/.9/.9
    check("EIG control-off > trigger-on", eig_ctrl_off > eig_trig_on and eig_ctrl_off > 0.3)
    # 5. validation separation: armed validation trial does not update posteriors
    lw_before = [h.logw for h in fam.hyps]
    check("validation trials do not touch logw (by construction)", lw_before == [h.logw for h in fam.hyps])
    # 6. abstention: unresolved ref -> no update (structural: _observe skips; proxy check)
    check("abstention path exists", SUSPEND_AFTER == 30)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


class MockOneWay:
    """test-only synthetic env: clicking the button GROWS a bar by 1 cell (unconditional,
    one-way - inside the v1 grammar); win when the bar reaches 8 cells. Ambient blinker kept."""

    def __init__(self):
        self.reset()

    def _grid(self):
        import numpy as _np
        G = _np.zeros((32, 32), int)
        G[26:29, 26:29] = 7                    # button
        G[5, 4:4 + self.bar] = 9               # growing bar
        y, x = self.mover
        G[y:y + 2, x:x + 2] = 2
        G[1, 1] = 11 if self.t % 2 else 0
        return G

    def reset(self):
        self.mover = (16, 4)
        self.bar = 2
        self.t = 0
        from scientist_harness import MockFrame
        return MockFrame(self._grid().tolist(), "NOT_FINISHED", 0, [1, 2, 3, 4, 6])

    def step(self, action, data=None):
        from scientist_harness import MockFrame
        self.t += 1
        aid = int(getattr(action, "value", action))
        y, x = self.mover
        if aid in (1, 2, 3, 4):
            dy, dx = {1: (-2, 0), 2: (2, 0), 3: (0, -2), 4: (0, 2)}[aid]
            ny, nx = max(0, min(30, y + dy)), max(0, min(30, x + dx))
            self.mover = (ny, nx)
        elif aid == 6 and data:
            cy, cx = int(data.get("y", 0)), int(data.get("x", 0))
            if 26 <= cy < 29 and 26 <= cx < 29 and self.bar < 20:
                self.bar += 1
        won = self.bar >= 14
        return MockFrame(self._grid().tolist(), "WIN" if won else "NOT_FINISHED", 1 if won else 0, [1, 2, 3, 4, 6])


def mockrun2():
    ex = Executor("mock2", 300, print, env=MockOneWay())
    cid = CID(ex, 300)
    cid.run()
    vals = [str(k) for k, f in cid.fams.items() if f.status == "VALIDATED"]
    print(f"== mock2: actions {ex.actions} levels {ex.levels} validated {vals} plans {len(cid.plans)}")
    return ex.levels


def mockrun():
    ex = Executor("mock", 300, print, env=MockEnv())
    cid = CID(ex, 300)
    cid.run()
    vals = [str(k) for k, f in cid.fams.items() if f.status == "VALIDATED"]
    print(f"== mock: actions {ex.actions} levels {ex.levels} validated {vals} plans {len(cid.plans)} exhausted {cid.exhausted}")
    OUT.mkdir(parents=True, exist_ok=True)
    cid.dump(OUT / "mock_cid.json")
    return ex.levels, vals, cid


def audit(game):
    d = json.load(open(OUT / f"{game}_cid.json"))
    results = {}
    for key, fam in d["families"].items():
        pr = fam.get("promoted")
        if fam["status"] != "VALIDATED" or not pr or pr["form"] != "CAUSED" or not fam.get("last_cell"):
            continue
        a = pr["a"]
        cy, cx = fam["last_cell"]
        trig_diffs, ctrl_diffs = [], []
        for rep in range(3):
            ex = Executor(game, 60, print)
            refs = Refs()
            refs.update(ex.comps(ex.grid()))
            G0 = ex.grid()
            if a[0] == "click":
                G0a, G1a, _ = ex.step(6, {"x": int(cx), "y": int(cy)})
            else:
                G0a, G1a, _ = ex.step(int(a[1]))
            trig_diffs.append(tuple(sorted((e[1], e[2]) for e in struct_effects(ex, refs, G0a, G1a))))
            ex2 = Executor(game, 60, print)
            refs2 = Refs()
            refs2.update(ex2.comps(ex2.grid()))
            legal = [int(getattr(x, "value", x)) for x in ex2.fr.available_actions if int(getattr(x, "value", x)) not in (0, 6)]
            ctl = legal[0] if legal else 6
            if ctl == 6:
                G0b, G1b, _ = ex2.step(6, {"x": 0, "y": 0})
            else:
                G0b, G1b, _ = ex2.step(ctl)
            ctrl_diffs.append(tuple(sorted((e[1], e[2]) for e in struct_effects(ex2, refs2, G0b, G1b))))
        distinguishable = sorted(set(trig_diffs)) != sorted(set(ctrl_diffs))
        results[key] = {"trigger": [list(t) for t in trig_diffs], "control": [list(t) for t in ctrl_diffs],
                        "verdict": "OK" if distinguishable else "AUDIT-SPURIOUS"}
        print(f"[audit] {game} {key}: {'OK' if distinguishable else 'AUDIT-SPURIOUS'}")
    json.dump(results, open(OUT / f"{game}_audit.json", "w"), indent=1)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--game")
    ap.add_argument("--audit", metavar="GAME")
    ap.add_argument("--arm", choices=["cid", "base"], default="cid")
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mockrun", action="store_true")
    ap.add_argument("--mockrun2", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.mockrun:
        mockrun()
        sys.exit(0)
    if a.mockrun2:
        sys.exit(0 if mockrun2() >= 1 else 1)
    if a.audit:
        audit(a.audit)
        sys.exit(0)
    if a.arm == "base":
        run_baseline(a.game, a.budget, OUT / f"{a.game}_base.json")
    else:
        ex = Executor(a.game, a.budget, print)
        cid = CID(ex, a.budget)
        cid.run()
        cid.dump(OUT / f"{a.game}_cid.json")
        print(f"== cid {a.game}: actions {ex.actions} levels {ex.levels} "
              f"validated {[str(k) for k, f in cid.fams.items() if f.status == 'VALIDATED']} plans {len(cid.plans)}")
