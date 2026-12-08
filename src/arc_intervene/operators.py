"""IV-1 scoped operators (design-spec section 4), event-level.

An operator is (action, EVENT, condition): "in states satisfying C, action a causes
event e (relative to the state's control rollout)".  Learning is per-event and binary
(the event occurred or it did not), which makes composite perception artifacts (object
merges, multi-part diffs) separable: each real regularity gets its own rule even when
the full effect SET at a state mixes several.

Deterministic env => a single twin pair proves presence at a state; the learned object
is SCOPE.  Conditions are C1 (one atom) or C2 (conjunction of two atoms) over generic
state features, mirroring the v1 phase-A vocabulary.  A late-discovered event is
back-filled over the family's whole observation history (the v1 back-scoring lesson).
Adoption bars and the permutation control are the frozen prereg constants.
"""
from __future__ import annotations

import random

# frozen prereg constants (docs/iv/prereg.md)
N_MIN_SIDE = 8            # tested states per condition side (also the 'always' bar)
N_PERM = 200              # label permutations
P_PERM = 0.05             # adoption requires perm p < this
N_VALIDATION = 4          # withheld sequential predictions, all correct
MAX_DEMOTIONS = 6         # then SUSPENDED (ensemble discrimination makes true demotions rare)
NOSEP_CAP = 20            # states without any perfect separator -> UNSEPARATED

from .twins import comps, bg_colour, ReplayDivergence


def features(G, prefix):
    """Generic numeric state descriptors: per colour, object count, pixel count,
    centroids of the two largest objects.  STATE FUNCTIONS ONLY - no trajectory
    features (prefix length, last action): a condition must mean the same thing at a
    state regardless of the route taken to it, or the operator is incoherent.
    No game knowledge."""
    f = {}
    seen = {}
    for o in comps(G):
        c = o["colour"]
        f[f"n{c}"] = f.get(f"n{c}", 0) + 1
        f[f"px{c}"] = f.get(f"px{c}", 0) + o["size"]
        k = seen.get(c, 0)
        if k == 0:
            f[f"cy{c}"], f[f"cx{c}"] = o["centroid"]
        elif k == 1:
            f[f"cy{c}b"], f[f"cx{c}b"] = o["centroid"]
        seen[c] = k + 1
    f["bg"] = bg_colour(G)
    # IV-2 neighbour atoms: for each SINGLETON small object (<=4 px, one object of its
    # colour), the colour of the four cells around its centroid.  Directional blocking
    # ("the cell above is background / wall / object") becomes a C1 condition -
    # min-distance atoms cannot express direction (F65 follow-up).
    import numpy as _np
    Ga = _np.asarray(G)
    H, W = Ga.shape
    for c, k in seen.items():
        if k == 1 and f.get(f"px{c}", 99) <= 4:
            cy, cx = f[f"cy{c}"], f[f"cx{c}"]
            for name, (dy, dx) in (("u", (-1, 0)), ("d", (1, 0)),
                                   ("l", (0, -1)), ("r", (0, 1))):
                y, x = cy + dy, cx + dx
                f[f"n{name}{c}"] = int(Ga[y, x]) if 0 <= y < H and 0 <= x < W else -1
    # IV-2 relational atoms: min Manhattan distance between colour masks (px-capped).
    # A visible clock is already a colour-presence feature; adjacency needs distances -
    # without them, adjacency-gated mechanisms are inexpressible (F65).
    import numpy as _np
    masks = {}
    for c in sorted(seen):
        cells = _np.argwhere(_np.asarray(G) == c)
        if 0 < len(cells) <= 64:
            masks[c] = cells
    cols = sorted(masks)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            ya, xa = masks[a][:, 0][:, None], masks[a][:, 1][:, None]
            yb, xb = masks[b][:, 0][None, :], masks[b][:, 1][None, :]
            f[f"d{a}_{b}"] = int((_np.abs(ya - yb) + _np.abs(xa - xb)).min())
    return f


def _fkeys(rows):
    ks = set()
    for f in rows:
        ks |= set(f)
    return sorted(ks)


def _fval(f, k):
    if k in f:
        return f[k]
    if k[0] == "d" and "_" in k[1:]:
        return 99          # absent colour: FAR, never "adjacent" (default-0 collides
    return 0               # with the meaningful end of the distance scale)


def build_atoms(feats):
    """Boolean atoms over the rows as ((feat, op, value), bitmask).  Both polarities,
    so conjunctions need no flips."""
    n = len(feats)
    full = (1 << n) - 1
    atoms = []
    for k in _fkeys(feats):
        vals = [_fval(f, k) for f in feats]
        if all(isinstance(v, (int, float)) for v in vals):
            order = sorted(set(vals))
            for i in range(len(order) - 1):
                thr = (order[i] + order[i + 1]) / 2.0
                m = 0
                for j, v in enumerate(vals):
                    if v <= thr:
                        m |= 1 << j
                atoms.append(((k, "<=", thr), m))
                atoms.append(((k, ">", thr), m ^ full))
        else:
            for u in sorted(set(map(str, vals))):
                m = 0
                for j, v in enumerate(vals):
                    if str(v) == u:
                        m |= 1 << j
                atoms.append(((k, "==", u), m))
                atoms.append(((k, "!=", u), m ^ full))
    return atoms


SEP_CAP = 64


def fit_seps(atoms, labels, cap=SEP_CAP):
    """ALL (up to cap) conjunctions (C1 then C2) of atoms whose truth set EXACTLY equals
    the label-1 set (deterministic env: imperfect rules are wrong).  Tied separators are
    indistinguishable on this data; the caller discriminates them experimentally."""
    L = 0
    for j, y in enumerate(labels):
        if y:
            L |= 1 << j
    sup = [(d, m) for d, m in atoms if m & L == L]
    out = []
    seen_masks = set()
    for d, m in sup:
        if m == L:
            out.append((d,))
            if len(out) >= cap:
                return out
    for i in range(len(sup)):
        mi = sup[i][1]
        for j in range(i + 1, len(sup)):
            mm = mi & sup[j][1]
            if mm == L and (sup[i][0], sup[j][0]) not in seen_masks:
                out.append((sup[i][0], sup[j][0]))
                if len(out) >= cap:
                    return out
    return out


def fit_sep(atoms, labels):
    seps = fit_seps(atoms, labels, cap=1)
    return seps[0] if seps else None


def fit_sound(atoms, labels, min_cover):
    """Best SOUND conjunction (C1 then C2): zero false positives, maximum coverage of
    the label-1 set, at least min_cover covered.  A sufficient-condition rule - it
    abstains outside its conjunction - which is exactly what exploitation needs when
    the full precondition exceeds C2."""
    L = 0
    for j, y in enumerate(labels):
        if y:
            L |= 1 << j
    if L == 0:
        return None
    best = None
    near = []                 # low-false-positive C2 candidates for the greedy 3rd atom

    def consider(desc, m):
        nonlocal best
        cov = bin(m & L).count("1")
        if cov < min_cover:
            return
        fp = bin(m & ~L).count("1")
        if fp == 0 and (best is None or cov > best[0]):
            best = (cov, desc)
        elif 0 < fp <= 4:
            near.append((fp, -cov, desc, m))
    for d, m in atoms:
        consider((d,), m)
    touching = [(d, m) for d, m in atoms if m & L]
    for i in range(len(touching)):
        di, mi = touching[i]
        for j in range(i + 1, len(touching)):
            consider((di, touching[j][0]), mi & touching[j][1])
    if best is not None:
        return best[1]
    # greedy C3: the true sufficient condition may need three atoms (e.g. adjacency AND
    # phase window AND destination-free); add one atom to a near-miss C2
    near.sort()
    for fp, negcov, desc, m in near[:40]:
        for d3, m3 in atoms:
            mm = m & m3
            cov = bin(mm & L).count("1")
            if cov >= min_cover and mm & ~L == 0 and (best is None or cov > best[0]):
                best = (cov, desc + (d3,))
    return best[1] if best else None


def permutation_sound(feats, labels, min_cover, seed=0):
    """Chance that shuffled labels admit ANY sound conjunction at the same coverage bar."""
    atoms = build_atoms(feats)
    rng = random.Random(seed)
    lab = list(labels)
    hits = 0
    for _ in range(N_PERM):
        rng.shuffle(lab)
        if fit_sound(atoms, lab, min_cover) is not None:
            hits += 1
    return hits / N_PERM


def rule_predict_side(sep, f):
    for (k, op, v) in sep:
        x = _fval(f, k)
        ok = (x <= v) if op == "<=" else (x > v) if op == ">" else \
             (str(x) == v) if op == "==" else (str(x) != v)
        if not ok:
            return 0
    return 1


def permutation_p(feats, labels, seed=0):
    """Fraction of label shuffles for which the SAME rule space (C1+C2 over the same
    atoms) contains a perfect rule (the F63 control; adoption needs < P_PERM)."""
    atoms = build_atoms(feats)
    rng = random.Random(seed)
    lab = list(labels)
    hits = 0
    for _ in range(N_PERM):
        rng.shuffle(lab)
        if fit_sep(atoms, lab) is not None:
            hits += 1
    return hits / N_PERM


class EventFamily:
    """Binary occurrence of one event under one action, across states."""

    def __init__(self, action_sig, event):
        self.action_sig = action_sig
        self.event = event
        self.obs = {}                # state_key -> (feats, present: bool)
        self.status = "LEARNING"     # LEARNING/CANDIDATE/VALIDATED/UNSEPARATED/SUSPENDED
        self.rule = None             # ('always',) | ('cond', sep)
        self.pool = []               # tied perfect separators awaiting discrimination
        self.request = None          # ('side', sep, want)
        self.val_log = []
        self.demotions = 0
        self.perm_p = None
        self.derived = False         # pad-inversion rules: evidence lives in the mirrored
        self._fitted_n = -1          # copies; the pad cannot observe its own effects

    def add(self, state_key, feats, present):
        if self.derived:
            return                   # self-reference blindness: diff(pad, pad) is empty
        if state_key in self.obs:
            if self.obs[state_key][1] != present:
                raise ReplayDivergence(
                    f"contradictory event record {self.event} for {self.action_sig}")
            return
        self.obs[state_key] = (feats, present)
        if self.status in ("VALIDATED", "CANDIDATE"):
            pred = self.predict(feats)
            if pred is not None and pred != present:
                self.demote()

    def demote(self):
        self.demotions += 1
        self.status = "SUSPENDED" if self.demotions >= MAX_DEMOTIONS else "LEARNING"
        self.rule = None
        self.pool = []
        self._fitted_n = -1

    def reopen(self):
        """Absorbed a discriminating observation: refit from scratch, no demotion."""
        self.status = "LEARNING"
        self.rule = None
        self.pool = []
        self._fitted_n = -1
        self.try_fit()

    def try_fit(self):
        if self.status in ("VALIDATED", "SUSPENDED", "CANDIDATE", "REATTRIBUTED"):
            return
        rows = list(self.obs.items())
        if len(rows) < 2 or len(rows) == self._fitted_n:
            return
        self._fitted_n = len(rows)
        labels = [1 if p else 0 for _, (_, p) in rows]
        n1 = sum(labels)
        if n1 == len(labels):
            if len(rows) >= N_MIN_SIDE:
                self.rule = ("always",)
                self.status = "CANDIDATE"
            return
        if n1 == 0:
            return                                   # event never occurs any more here
        feats = [f for _, (f, _) in rows]
        seps = fit_seps(build_atoms(feats), labels)
        if not seps:
            if self.event[0] == "REWARD" and self.event[1] == "+":
                atoms2 = build_atoms(feats)
                sound = fit_sound(atoms2, labels, N_MIN_SIDE)
                if sound is not None:
                    p = permutation_sound(feats, labels, N_MIN_SIDE)
                    self.perm_p = p
                    if p < P_PERM:
                        self.rule = ("sound", sound)
                        self.status = "CANDIDATE"
                        self.request = None
                        return
                # positive-reward mechanisms never go UNSEPARATED: keep a low-cover
                # probe conjunction as a standing request so the demand system keeps
                # supplying near-miss positive states
                weak = sound or fit_sound(atoms2, labels, 3)
                if weak is not None:
                    self.request = ("side", weak, 1)
                    self.request_seps = [weak]
                return
            if len(rows) >= NOSEP_CAP:
                self.status = "UNSEPARATED"
            self.request = None
            return
        if min(n1, len(labels) - n1) < N_MIN_SIDE:
            self.request = ("side", seps[0], 1 if n1 < len(labels) - n1 else 0)
            self.request_seps = seps[:8]     # construction may need a different phrasing
            return
        p = permutation_p(feats, labels)
        self.perm_p = p
        if p < P_PERM:
            self.pool = seps
            self.rule = ("cond", seps[0])
            self.status = "CANDIDATE"
            self.request = None

    def predict(self, feats):
        """CANDIDATE: unanimous vote of the tied separators, else abstain (drives
        experimental discrimination).  VALIDATED: the adopted rule alone IS the
        operator - it acts; a misprediction demotes and discrimination resumes.
        'sound' rules are sufficient conditions: True inside, ABSTAIN outside."""
        if self.rule is None:
            return None
        if self.rule[0] == "sound":
            return True if rule_predict_side(self.rule[1], feats) else None
        if self.rule[0] == "always":
            return True
        if self.status == "VALIDATED":
            return bool(rule_predict_side(self.rule[1], feats))
        votes = {rule_predict_side(s, feats) for s in (self.pool or [self.rule[1]])}
        return bool(votes.pop()) if len(votes) == 1 else None

    def disagree(self, feats):
        """True where the tied separators split - the maximally informative states."""
        if self.rule is None or self.rule[0] != "cond" or len(self.pool) < 2:
            return False
        votes = {rule_predict_side(s, feats) for s in self.pool}
        return len(votes) > 1

    def describe(self):
        d = {"event": [str(x) for x in self.event], "status": self.status,
             "n_states": len(self.obs), "n_present": sum(1 for _, p in self.obs.values() if p),
             "demotions": self.demotions, "perm_p": self.perm_p,
             "n_tied": len(self.pool), "val": self.val_log}
        if self.rule:
            d["rule"] = {"kind": self.rule[0]}
            if self.rule[0] in ("cond", "sound"):
                d["rule"]["sep"] = [list(a) for a in self.rule[1]]
        return d


def invert_event(e):
    """Mirror an effect event across the reference: diff(x, pad) containing e for every
    x means the PAD causes the inverse.  appeared<->vanished; moved negates its vector;
    TERMINAL and size events cannot be inverted (return None)."""
    if e[1] == "appeared":
        return (e[0], "vanished", e[2])
    if e[1] == "vanished":
        return (e[0], "appeared", e[2])
    if e[1] == "moved" and len(e) == 4:
        return (e[0], "moved", -e[2], -e[3])
    return None


class ActionFamily:
    """All twin evidence for one action signature; spawns per-event families."""

    def __init__(self, sig):
        self.sig = sig
        self.obs = {}                # state_key -> (feats, frozenset of events)
        self.events = {}             # event -> EventFamily

    def add(self, state_key, feats, effect):
        if effect is None:
            return
        fx = frozenset(e for e in effect if e[0] != "AT")
        if state_key in self.obs:
            if self.obs[state_key][1] != fx:
                raise ReplayDivergence(f"contradictory observation for {self.sig}")
            return
        self.obs[state_key] = (feats, fx)
        for e in fx:
            if e not in self.events:
                ef = EventFamily(self.sig, e)
                for k, (f0, fx0) in self.obs.items():      # back-fill full history
                    if k != state_key:
                        ef.add(k, f0, e in fx0)
                self.events[e] = ef
        for e, ef in self.events.items():
            ef.add(state_key, feats, e in fx)

    def drop_level(self, level):
        """Discard the current level's evidence (pad re-election): rebuild events."""
        keep = {k: v for k, v in self.obs.items() if k[0] != level}
        self.obs = {}
        self.events = {}
        for k, (f, fx) in keep.items():
            self.add(k, f, tuple(fx))

    def try_fit(self):
        for ef in self.events.values():
            ef.try_fit()

    def requests(self):
        return [ef.request for ef in self.events.values() if ef.request]

    def inert(self):
        return len(self.obs) >= N_MIN_SIDE and all(not fx for _, fx in self.obs.values())

    def describe(self):
        return {"sig": list(self.sig), "n_states": len(self.obs), "inert": self.inert(),
                "events": {" ".join(map(str, e)): ef.describe()
                           for e, ef in self.events.items()}}
