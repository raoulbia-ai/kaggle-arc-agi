"""IV-1 per-level control loop (design-spec section 6).

The unit of experimentation is a FULL TWIN FAMILY at one state (all action signatures
share the state's replay cost).  Effects are measured against the state's MODAL rollout
class - the environment's default future there - so no global inert action needs to be
assumed; the padding action is elected from the modal class at screening and DEMOTED
(with the level's evidence discarded) if a later state shows it active.  States come
from a growing prefix pool; selection is boundary-targeted when an event family asks
for one side of a candidate condition, novelty-first otherwise.  Levels are won inside
twins (a LEVELUP terminal advances the real game) - exploration and play are the same
actions.
"""
from __future__ import annotations

import collections
import json
import pathlib

from .twins import IVEnv, TwinLab, rollout_effect, Done, ReplayDivergence
from .twins import comps, bg_colour
from .operators import ActionFamily, features, rule_predict_side
from .validate import validation_targets, run_validation

H_DEFAULT = 3
H_ESCALATED = 10
MAX_SAME_HASH = 3         # untargeted hidden-state probes per identical grid
MAX_CLICK_COLOURS = 6


class IV1:
    def __init__(self, env: IVEnv, log=print):
        self.env = env
        self.lab = TwinLab(env)
        self.log = log
        self.fams = {}               # sig -> ActionFamily; GLOBAL: operators transfer
        self.records = []            # across levels as accumulated scope evidence
        self.diverged = None
        self._new_level()

    # ------------------------------------------------------------ level state
    def _new_level(self):
        self.pool = {}               # prefix (current level) -> feats
        self.hashes = collections.Counter()
        self.pool_hash = {}
        self.tested = set()
        # the pad CARRIES ACROSS LEVELS (same game, same mechanics until proven
        # otherwise); demotion logic re-elects it if the new level shows it active
        if not hasattr(self, "pad"):
            self.pad = None
        self.pad_banned = set()
        self.h_by_sig = {}
        self.cov_done = set()        # IV-2 scheduler: satisfied (colour, residue) contexts
        self.demand_fail = {}        # IV-2 scheduler: demand key -> (attempts, sig, pool size)
        self.demand_served = {}      # IV-2 scheduler: fair queueing within a priority class
        self.exploit_tried = set()   # IV-2: (level, rule-set) chains already attempted
        self.min_hits = collections.Counter()  # IV-3: sig -> family runs at the ambient
        self.min_runs = 0                      # floor (least-disturbing first frame)
        if not hasattr(self, "options"):
            self.options = {}          # IV-4: (sig, event) -> Option (persists levels)
            self.composite_seen = set()
            self.comp_log = []
        self.comp_attempts = 0         # per level
        self.level_at = self.env.levels

    def _archive_level(self):
        self.records.append({"level": self.level_at, "states_tested": len(self.tested)})

    def _fam(self, sig):
        if sig not in self.fams:
            self.fams[sig] = ActionFamily(sig)
        return self.fams[sig]

    def _h(self, sig):
        return self.h_by_sig.get(sig, H_DEFAULT)

    # ------------------------------------------------------------ action alphabet
    def action_sigs(self, G):
        ids = [i for i in self.env.legal_ids() if i not in (0, 6)]
        sigs = [("a", i) for i in ids]
        if 6 in self.env.legal_ids():
            px = collections.Counter()
            bg = bg_colour(G)
            for o in comps(G):
                px[o["colour"]] += o["size"]
            colours = [c for c, _ in sorted(px.items(), key=lambda kv: kv[1])
                       if c != bg][:MAX_CLICK_COLOURS]
            sigs += [("c", c) for c in colours] + [("c", "bg")]
        return sigs

    # ------------------------------------------------------------ experimentation
    def family_run(self, prefix):
        """Run the full twin family at one state; effects vs the modal rollout class;
        record per-event evidence; grow the pool.  Returns '' | 'LEVELUP' | 'REPAD'."""
        if self.env.levels != self.level_at:
            return "LEVELUP"          # a nested caller leveled up: no stale-key records
        G = self.lab.state_grid(prefix)
        feats = features(G, prefix)
        sigs = self.action_sigs(G)
        pad = self.pad or sigs[0]
        rollouts = {}
        for sig in sigs:
            ro = self.lab.twin(prefix, sig, self._h(sig), pad)
            if self.env.levels != self.level_at:
                # record the win itself as evidence before abandoning the family
                self._fam(sig).add((self.level_at, prefix), feats,
                                   (("TERMINAL", "LEVELUP", "none"),))
                self.log(f"  LEVEL UP during twin {sig} at prefix len {len(prefix)} "
                         f"(actions {self.env.actions})")
                return "LEVELUP"
            rollouts[sig] = ro
        # modal rollout class = the state's default future
        classes = collections.defaultdict(list)
        for sig in sigs:
            if rollouts[sig].terminal != "NO-TARGET":
                classes[rollouts[sig].key()].append(sig)
        if not classes:
            self.tested.add(prefix)
            return ""
        modal = max(classes.values(), key=lambda v: (len(v), self.pad in v))
        diffs = {sg: int((rollouts[sg].grids[0] != G).sum()) for sg in rollouts
                 if rollouts[sg].terminal != "NO-TARGET" and rollouts[sg].grids}
        if diffs:
            floor = min(diffs.values())
            self.min_runs += 1
            for sg, dv in diffs.items():
                if dv == floor:
                    self.min_hits[sg] += 1
        if self.pad is None:
            if len(modal) == 1:
                # every rollout distinct: the modal class is arbitrary.  The inert
                # action is the one whose first frame disturbs the state least
                # (ambient-only change) - a cheap, game-agnostic discriminator.
                self.pad = min((s for s in rollouts
                                if rollouts[s].terminal == "" and rollouts[s].grids),
                               key=lambda s: (int((rollouts[s].grids[0] != G).sum()),
                                              s[0] != "a", repr(s)))
            else:
                acts = [s2 for s2 in modal if s2[0] == "a"] or list(modal)
                self.pad = min(acts, key=repr)
            self.log(f"  pad for level {self.level_at}: {self.pad}")
        elif self.min_runs >= 12 and len(self.pad_banned) < 4:
            # IV-3: demote by ACTIVITY FRACTION - how often a sig's first frame sits at
            # the ambient floor (the least-disturbing rollout of the family).  Immune to
            # singleton-modal ties; a pad blocked only at the screening cell gets caught.
            def frac(sg):
                return self.min_hits[sg] / self.min_runs
            def resolvable(sg):
                if sg[0] != "c" or sg[1] == "bg":
                    return True
                fs = list(self.pool.values())
                return not fs or sum(1 for f in fs
                                     if f.get(f"px{sg[1]}", 0) > 0) >= 0.9 * len(fs)
            if frac(self.pad) < 0.7:
                banned = self.pad_banned | {self.pad}
                cands = [sg for sg in self.min_hits if sg not in banned
                         and frac(sg) > frac(self.pad) + 0.15 and resolvable(sg)]
                if cands:
                    def kind_rank(sg):
                        return 0 if sg[0] == "a" else (1 if sg[1] == "bg" else 2)
                    new_pad = min(cands, key=lambda sg: (kind_rank(sg), -frac(sg), repr(sg)))
                    self.log(f"  PAD DEMOTED (activity {frac(self.pad):.2f}) at prefix "
                             f"len {len(prefix)}: {self.pad} -> {new_pad} "
                             f"(activity-floor {frac(new_pad):.2f})")
                    for fam in self.fams.values():
                        fam.drop_level(self.level_at)
                    lvl = self.level_at
                    self._new_level()
                    self.level_at = lvl
                    self.pad = new_pad
                    self.pad_banned = banned
                    self.lab.cache.clear()
                    return "REPAD"
        # effects are ALWAYS measured against the pad twin at the same horizon - the one
        # reference every code path shares (validation uses the same), so a state's
        # event record can never depend on which path observed it
        effs = {}
        for sig, ro in rollouts.items():
            if ro.terminal == "NO-TARGET":
                continue
            ro_ref = rollouts.get(self.pad) if self._h(sig) == self._h(self.pad) else None
            if ro_ref is None:
                ro_ref = self.lab.twin(prefix, self.pad, self._h(sig), pad)
                if self.env.levels != self.level_at:
                    return "LEVELUP"
            if ro_ref.terminal == "NO-TARGET":
                continue
            eff = rollout_effect(ro, ro_ref)
            # h escalation: silent at default horizon on the screening state only
            if eff == () and prefix == () and self._h(sig) == H_DEFAULT and sig != self.pad:
                self.h_by_sig[sig] = H_ESCALATED
                ro2 = self.lab.twin(prefix, sig, H_ESCALATED, pad)
                if self.env.levels != self.level_at:
                    return "LEVELUP"
                ref2 = self.lab.twin(prefix, self.pad, H_ESCALATED, pad)
                if self.env.levels != self.level_at:
                    return "LEVELUP"
                eff = rollout_effect(ro2, ref2)
                if eff == ():
                    self.h_by_sig.pop(sig, None)
                else:
                    ro = ro2
            effs[sig] = (frozenset(e for e in eff if e[0] != "AT"), ro)
        from .twins import click_sig_cell as _csc
        if self.pad is not None and self.pad[0] == "c" and self.pad[1] != "bg" \
                and _csc(G, self.pad[1]) is None:
            self.tested.add(prefix)
            return ""                 # click-pad colour absent: no reference here
        pro0 = rollouts.get(self.pad)
        if pro0 is not None and pro0.terminal == "NO-TARGET":
            self.tested.add(prefix)
            return ""                 # no reference at this state: record nothing
        # records are RAW pair-diffs vs the pad - immutable, identical no matter which
        # subset of actions runs at a state.  Pad-caused effects (visible as the same
        # event mirrored on most actions) are handled by a DERIVED analysis over fully
        # tested states (_refresh_pad_view), never by editing records.
        key = (self.level_at, prefix)
        for sig, (fx, ro) in effs.items():
            if sig == self.pad:
                continue
            self._fam(sig).add(key, feats, tuple(sorted(fx, key=repr)))
            if (fx or False) and not ro.terminal and ro.grids:
                child = prefix + (sig,)
                if child not in self.pool:
                    self.pool[child] = features(ro.grids[0], child)
                    self.pool_hash[child] = hash(ro.grids[0].tobytes())
        pro = rollouts.get(self.pad)
        if pro is not None and not pro.terminal and pro.grids:
            child = prefix + (self.pad,)
            if child not in self.pool:
                self.pool[child] = features(pro.grids[0], child)
                self.pool_hash[child] = hash(pro.grids[0].tobytes())
        self.tested.add(prefix)
        self.pool.setdefault(prefix, feats)
        self.pool_hash.setdefault(prefix, hash(G.tobytes()))
        from .transport import mover_colour, dkey
        mv = mover_colour(self.fams, G)
        if mv is not None:
            for k in feats:
                if k.startswith("d") and "_" in k[1:] and feats[k] <= 1:
                    try:
                        a, b = (int(x) for x in k[1:].split("_"))
                    except ValueError:
                        continue
                    if mv in (a, b):
                        self.cov_done.add((b if a == mv else a, len(prefix) % 4))
        return ""

    def pair_run(self, prefix, sig):
        """Targeted evidence: ONE action's twin pair at a state (~2 rollouts instead of
        a full family).  Records the same raw pair-diff semantics as family_run."""
        if self.env.levels != self.level_at or sig == self.pad or self.pad is None:
            return "SKIP"
        G = self.lab.state_grid(prefix)
        feats = features(G, prefix)
        h = self._h(sig)
        ro = self.lab.twin(prefix, sig, h, self.pad)
        if self.env.levels != self.level_at:
            self._fam(sig).add((self.level_at, prefix), feats,
                               (("TERMINAL", "LEVELUP", "none"),))
            return "LEVELUP"
        if ro.terminal == "NO-TARGET":
            return "SKIP"
        ro_pad = self.lab.twin(prefix, self.pad, h, self.pad)
        if self.env.levels != self.level_at:
            return "LEVELUP"
        if ro_pad.terminal == "NO-TARGET":
            return "SKIP"             # no reference at this state
        fx = frozenset(e for e in rollout_effect(ro, ro_pad) if e[0] != "AT")
        self._fam(sig).add((self.level_at, prefix), feats, tuple(sorted(fx, key=repr)))
        self.pool.setdefault(prefix, feats)
        self.pool_hash.setdefault(prefix, hash(G.tobytes()))
        return ""

    def _refresh_pad_view(self):
        """Derived pad rules: over FULLY tested states only (every sig recorded, so the
        judgement can never flip), an event present in >= 2/3 of non-pad records is the
        pad acting - the inverted event becomes the pad family's observation."""
        from .operators import invert_event
        if self.pad is None:
            return
        padfam = self._fam(self.pad)
        non_pad = [f for s, f in self.fams.items() if s != self.pad]
        for prefix in self.tested:
            key = (self.level_at, prefix)
            if key in padfam.obs:
                continue
            recs = [f.obs[key] for f in non_pad if key in f.obs]
            if len(recs) < 3:
                continue
            feats = recs[0][0]
            counts = collections.Counter(e for _, fx in recs for e in fx)
            need = max(2, (2 * len(recs) + 2) // 3)
            mirror = sorted((invert_event(e) for e, n in counts.items()
                             if n >= need and invert_event(e) is not None), key=repr)
            padfam.add(key, feats, tuple(mirror))

    def floor_colour(self, mover, ops):
        """The walkable colour, OBSERVED: what a cell shows after the mover vacates it.
        One recorded move suffices (cached per level); frequency-bg as fallback."""
        if getattr(self, "_floor", None) is not None and self._floor[0] == self.level_at:
            return self._floor[1]
        from .transport import mover_pos
        floor = None
        try:
            G0 = self.lab.state_grid(())
            p0 = mover_pos(G0, mover)
            if p0 is not None and ops:
                for sig in sorted(ops, key=repr):
                    G1 = self.lab.state_grid((sig,))
                    p1 = mover_pos(G1, mover)
                    if p1 is not None and p1 != p0:
                        floor = int(G1[p0[0], p0[1]])
                        break
        except Exception:
            floor = None
        self._floor = (self.level_at, floor)
        return floor

    def delay_units(self, ops):
        """Safe in-place delay actions: the PAD first when its measured activity
        fraction says it is truly inert (waiting is the ideal delay), then any other
        globally-inert action.  Geometric wall-pushes remain the fallback inside
        delay_steps - but a push into the chain's own target is self-defeating, so a
        real inert unit must come first whenever one exists."""
        from .transport import inert_sigs
        units = []
        if self.pad is not None and self.min_runs >= 8 and \
                self.min_hits[self.pad] / self.min_runs >= 0.95:
            units.append(self.pad)
        units += [u for u in inert_sigs(self.fams, self.pad, ops) if u not in units]
        return units

    # ------------------------------------------------------------ state selection
    def _select_state(self):
        """Unified scheduler (scheduler.py): one demand queue, one supply mechanism."""
        from .scheduler import select
        return select(self)

    @staticmethod
    def _push_dir_of(sep, mover, tc):
        """Infer the push direction encoded in a rule's neighbour atoms:
        'cell below object tc is occupied' (nd{tc}>x) means the pusher stands below ->
        push UP; 'cell above player is tc' (nu{mover}==tc-ish) means object above ->
        push UP; symmetric for the other sides.  None if no directional atom."""
        opp = {"u": (1, 0), "d": (-1, 0), "l": (0, 1), "r": (0, -1)}   # side -> push dir
        for (k, op, v) in sep:
            for side, vec in opp.items():
                if k == f"n{side}{tc}" and op in (">", ">="):
                    return vec          # pusher stands on that side: push away from it
                if k == f"n{side}{mover}":
                    return (-vec[0], -vec[1])   # object on the player's side: push toward
        return None

    @staticmethod
    def _aim(G, tc, direction, bg):
        """Fires needed to push object tc along `direction` onto the first SMALL
        object in line (a candidate receptor) - else a bounded shove (8)."""
        import numpy as np
        Ga = np.asarray(G)
        ys, xs = np.where(Ga == tc)
        if not len(ys):
            return 8
        y, x = int(ys[0]), int(xs[0])
        H, W = Ga.shape
        for k in range(1, max(H, W)):
            ny, nx = y + direction[0] * k, x + direction[1] * k
            if not (0 <= ny < H and 0 <= nx < W):
                break
            c = int(Ga[ny, nx])
            if c != bg and c != tc:
                if int((Ga == c).sum()) <= 8:
                    return k                          # receptor at distance k
                break                                 # big colour (wall-ish): stop
        return 8

    def _try_exploit(self):
        """Chain validated contextual interventions in ONE real trajectory: transport to
        each rule's target object, delay until the rule's condition holds on the ACTUAL
        grid, fire.  At most one attempt per (level, rule-set)."""
        from .transport import (mover_colour, move_ops, bfs_steps, delay_steps,
                                inert_sigs, adjacent_cells, mover_pos, push_plan)
        from .twins import click_sig_cell
        try:
            mover = mover_colour(self.fams, self.lab.state_grid(()))
        except Exception:
            mover = mover_colour(self.fams)
        if mover is None:
            return
        ops = move_ops(self.fams, mover)
        if len(ops) < 2:
            return
        rules = []
        for sig, fam in self.fams.items():
            for ef in fam.events.values():
                if ef.status not in ("VALIDATED", "CANDIDATE") or not ef.rule \
                        or ef.rule[0] != "cond":
                    continue
                e = ef.event
                if e[0] == mover and e[1] == "moved":
                    continue
                from .operators import invert_event
                inv = invert_event(ef.event)
                padfam = self.fams.get(self.pad)
                if sig != self.pad and inv is not None and padfam is not None and \
                        any(pe.event == inv and pe.rule == ef.rule
                            for pe in padfam.events.values()):
                    continue          # mirrored copy: the pad rule owns this mechanism
                tc = None
                if ef.event[0] == "REWARD" and len(ef.event) > 3:
                    others = [c for c in ef.event[3] if c != mover]
                    sep_txt = repr(ef.rule[1])
                    named = [c for c in others
                             if f"d{min(mover, c)}_{max(mover, c)}" in sep_txt
                             or f"u{c}'" in sep_txt or f"d{c}'" in sep_txt
                             or f"l{c}'" in sep_txt or f"r{c}'" in sep_txt]
                    tc = named[0] if named else (others[0] if others else None)
                if tc is None:
                    for (k, _op, _v) in ef.rule[1]:
                        if k.startswith("d") and "_" in k[1:]:
                            a, b = (int(x) for x in k[1:].split("_"))
                            if mover in (a, b):
                                tc = b if a == mover else a
                if tc is not None:
                    rules.append((sig, ef, tc))
        if not rules:
            return
        key = (self.level_at, getattr(self, "_round", 0) // 15,
               tuple(sorted((repr(s), repr(ef.event), ef.status, repr(ef.rule))
                            for s, ef, _ in rules)))
        if key in self.exploit_tried:
            return
        self.exploit_tried.add(key)
        self.log(f"  EXPLOIT CHAIN: {len(rules)} contextual rule(s), "
                 f"targets {sorted({tc for _, _, tc in rules})}")
        self.env.reset()
        self.lab._sync_level()
        # phase 1 (IV-3 conversion): grouped Sokoban push-plans.  Rules whose direction
        # is decodable form, per object, a set of push moves; route the object onto each
        # candidate receptor (any small object) via push_plan and execute segmentwise.
        import numpy as np
        by_tc = {}
        for sig, ef, tc in rules:
            if ef.event[0] == "REWARD" and ef.event[1] == "+" and ef.rule:
                d = self._push_dir_of(ef.rule[1], mover, tc)
                if d is not None:
                    by_tc.setdefault(tc, {})[d] = (sig, ef)
        floor0 = self.floor_colour(mover, ops)
        for tc in sorted(by_tc):
            if self.env.levels != self.level_at:
                return
            dirs = by_tc[tc]
            G = self.env.grid()
            fl = floor0 if floor0 is not None else bg_colour(G)
            Ga = np.asarray(G)
            receptors = []
            for c in sorted({int(v) for v in np.unique(Ga)}):
                if c in (fl, mover, tc):
                    continue
                px = int((Ga == c).sum())
                if 0 < px <= 8:
                    ys, xs = np.where(Ga == c)
                    receptors.append((int(ys[0]), int(xs[0])))
            opos0 = mover_pos(G, tc)
            receptors.sort(key=lambda cel: abs(cel[0] - opos0[0]) + abs(cel[1] - opos0[1])
                           if opos0 else 0)
            plan = None
            for cel in receptors[:4]:
                plan = push_plan(G, fl, mover, list(dirs), tc, cel)
                if plan:
                    break
            if not plan:
                self.log(f"    push-plan: no route for target {tc} "
                         f"(dirs {sorted(dirs)}, {len(receptors)} receptors)")
                continue
            self.log(f"    PUSH PLAN target {tc}: {plan}")
            ok = True
            for d, count in plan:
                if not ok:
                    break
                sig, ef = dirs[d]
                for _k in range(count):
                    G = self.env.grid()
                    opos = mover_pos(G, tc)
                    if opos is None:
                        ok = False; break
                    behind = (opos[0] - d[0], opos[1] - d[1])
                    steps = bfs_steps(G, mover, ops, tc, goal_cells={behind}, floor=fl)
                    if steps is None:
                        ok = False; break
                    for s2 in steps:
                        _G, note = self.env.act(s2, None)
                        if note == "DEATH" or self.env.levels != self.level_at:
                            return
                    pushed = False
                    for _attempt in range(6):
                        feats = features(self.env.grid(), ())
                        if ef.predict(feats) is True:
                            _G, note = self.env.act(sig, None)
                            self.log(f"    plan-push {sig} {d} on {tc} -> {note or 'ok'}")
                            if note == "DEATH" or self.env.levels != self.level_at:
                                return
                            npos = mover_pos(self.env.grid(), tc)
                            pushed = npos is not None and npos != opos
                            break
                        iu = self.delay_units(ops)
                        delay = delay_steps(self.env.grid(), feats, mover, ops, 1, iu,
                                            floor=fl) \
                            or delay_steps(self.env.grid(), feats, mover, ops, 2, iu,
                                           floor=fl)
                        if delay is None:
                            break
                        for s2 in delay:
                            _G, note = self.env.act(s2, None)
                            if note == "DEATH" or self.env.levels != self.level_at:
                                return
                    if not pushed:
                        ok = False; break
        # phase 2: generic per-rule chain for everything else
        planned = {id(ef) for m in by_tc.values() for _s, ef in m.values()}
        rules = [r for r in rules if id(r[1]) not in planned]
        for sig, ef, tc in sorted(rules, key=lambda r: (repr(r[2]), repr(r[0]))):
            if self.env.levels != self.level_at:
                return
            greedy = ef.event[0] == "REWARD" and ef.event[1] == "+"
            fired = False
            cells_tried = 0
            G = self.env.grid()
            floor = self.floor_colour(mover, ops)
            bgc = floor if floor is not None else bg_colour(G)
            pdir = self._push_dir_of(ef.rule[1], mover, tc) if greedy and ef.rule else None
            want_fires = self._aim(G, tc, pdir, bgc) if pdir else (8 if greedy else 1)
            cand_cells = []
            if pdir is not None:
                opos = mover_pos(G, tc)
                if opos is not None:
                    back = (opos[0] - pdir[0], opos[1] - pdir[1])
                    if 0 <= back[0] < G.shape[0] and 0 <= back[1] < G.shape[1] \
                            and int(G[back[0], back[1]]) == bgc:
                        cand_cells = [back]           # stand behind, push forward
            if not cand_cells:
                cand_cells = sorted(adjacent_cells(G, tc, mover_pos(G, mover),
                                                   floor=floor))
            for cell in cand_cells:
                if fired or cells_tried >= 3 or self.env.levels != self.level_at:
                    break
                steps = bfs_steps(self.env.grid(), mover, ops, tc, goal_cells={cell},
                                  floor=floor)
                if steps is None:
                    continue
                cells_tried += 1
                for s2 in steps:
                    cell2 = click_sig_cell(self.env.grid(), s2[1]) if s2[0] == "c" else None
                    _G, note = self.env.act(s2, cell2)
                    if note == "DEATH" or self.env.levels != self.level_at:
                        return
                # fire loop: delay until side-1, fire; aimed pushes repeat exactly to
                # the receptor (else bounded greed) with window re-delays between
                fires = 0
                for _attempt in range(6 + 2 * want_fires):
                    feats = features(self.env.grid(), ())
                    pred = ef.predict(feats)
                    if pred is True:
                        cellf = click_sig_cell(self.env.grid(), sig[1]) if sig[0] == "c" else None
                        _G, note = self.env.act(sig, cellf)
                        fires += 1
                        fired = True
                        self.log(f"    fired {sig} at target {tc} -> {note or 'ok'} "
                                 f"(fire {fires}/{want_fires})")
                        if note == "DEATH" or self.env.levels != self.level_at:
                            return
                        if fires >= want_fires:
                            break
                        continue
                    iu = self.delay_units(ops)
                    delay = delay_steps(self.env.grid(), feats, mover, ops, 1, iu,
                                        floor=floor) \
                        or delay_steps(self.env.grid(), feats, mover, ops, 2, iu,
                                       floor=floor)
                    if delay is None:
                        break
                    for s2 in delay:
                        _G, note = self.env.act(s2, None)
                        if note == "DEATH" or self.env.levels != self.level_at:
                            return
                if not fired:
                    self.log(f"    chain SKIP {sig} at target {tc} via {cell}: "
                             f"pred not achieved")

    def _events_of(self, state_key, sig, event=None):
        """Observed event set for one action at one state.  Cheap path: one twin pair.
        Mirror-stripping can only REMOVE an event from the full record, so a pair-diff
        'absent' is always consistent with the family pipeline; a pair-diff 'present'
        for the queried event is confirmed by the full family run (which records
        everything mirror-consistently) before being returned."""
        level, prefix = state_key
        if level != self.level_at or self.env.levels != self.level_at or self.pad is None:
            return None
        fam = self.fams.get(sig)
        rec = fam.obs.get(state_key) if fam else None
        if rec:
            return rec[1]
        if sig != self.pad:
            h = self._h(sig)
            ro = self.lab.twin(prefix, sig, h, self.pad)
            if self.env.levels != self.level_at or ro.terminal == "NO-TARGET":
                return None if self.env.levels != self.level_at else frozenset()
            ro_pad = self.lab.twin(prefix, self.pad, h, self.pad)
            if self.env.levels != self.level_at or ro_pad.terminal == "NO-TARGET":
                return None
            fx = frozenset(e for e in rollout_effect(ro, ro_pad) if e[0] != "AT")
            if event is not None and event not in fx:
                return fx                              # cheap 'absent' is authoritative
        if prefix not in self.tested:
            note = self.family_run(prefix)
            if note:
                return None
        if sig == self.pad:
            self._refresh_pad_view()
        fam = self.fams.get(sig)
        rec = fam.obs.get(state_key) if fam else None
        return rec[1] if rec else None

    # ------------------------------------------------------------ main loop
    def run(self):
        try:
            while True:
                if self.env.levels != self.level_at:
                    self._archive_level()
                    self._new_level()
                sel = self._select_state()
                if sel is None:
                    if () not in self.tested:
                        sel = ("family", None, ())
                    else:
                        # BUGFIX (v4 gate): an empty queue is not completion.  Relief:
                        # grow the pool with ALL children of the deepest tested states
                        # (not only effective ones) and keep going until budget; stop
                        # only when relief itself adds nothing three times running.
                        added = 0
                        for pfx in sorted(self.tested, key=len, reverse=True)[:3]:
                            try:
                                G = self.lab.state_grid(pfx)
                            except ReplayDivergence:
                                continue
                            for sig in self.action_sigs(G):
                                child = pfx + (sig,)
                                if child not in self.pool and child not in self.tested \
                                        and len(child) < 60:
                                    try:
                                        Gc = self.lab.state_grid(child)
                                    except (ReplayDivergence, Done):
                                        raise
                                    except Exception:
                                        continue
                                    self.pool[child] = features(Gc, child)
                                    self.pool_hash[child] = hash(Gc.tobytes())
                                    added += 1
                            if added >= 8:
                                break
                        if added == 0 and any(p not in self.tested for p in self.pool):
                            # untested states exist but are duplicate-hash-capped:
                            # probing same-looking states IS hidden-state exploration -
                            # raise the cap instead of stopping
                            self.hash_cap = getattr(self, "hash_cap", MAX_SAME_HASH) + 3
                            if self.hash_cap <= 60:
                                self.log(f"  starvation relief: hash cap -> {self.hash_cap}")
                                added = 1
                        self._starve = getattr(self, "_starve", 0) + 1 if added == 0 else 0
                        if self._starve >= 3:
                            self.log("  pool exhausted; relief added nothing x3; stopping")
                            break
                        continue
                mode, psig, state = sel
                note = self.pair_run(state, psig) if mode == "pair" \
                    else self.family_run(state)
                if note in ("LEVELUP", "REPAD"):
                    continue
                if state in self.pool_hash:
                    self.hashes[self.pool_hash[state]] += 1
                self._refresh_pad_view()
                for fam in self.fams.values():
                    fam.try_fit()
                stop = False
                for fam in list(self.fams.values()):
                    for ef in list(fam.events.values()):
                        if ef.status != "CANDIDATE":
                            continue
                        # IV-3 causal-falsification probe: 'always' and positive-REWARD
                        # rules get one extended-horizon retest at a known side-1 state
                        # BEFORE validation may begin (recorded in val_log)
                        needs_null = (ef.rule and (ef.rule[0] == "always"
                                      or (ef.event[0] == "REWARD" and ef.event[1] == "+")))
                        if needs_null and not getattr(ef, "null_done", False):
                            pos_states = [k for k, (f0, pr) in ef.obs.items() if pr
                                          and k[0] == self.level_at]
                            if pos_states:
                                k0 = min(pos_states, key=lambda k: len(k[1]))
                                try:
                                    ro = self.lab.twin(k0[1], fam.sig, H_ESCALATED, self.pad)
                                    rp = self.lab.twin(k0[1], self.pad, H_ESCALATED, self.pad)
                                    if self.env.levels != self.level_at:
                                        break
                                    fx = frozenset(e for e in rollout_effect(ro, rp)
                                                   if e[0] != "AT")
                                    ef.val_log.append({"null_probe": str(k0),
                                                       "still_present": ef.event in fx})
                                except ReplayDivergence:
                                    pass
                            ef.null_done = True
                        keyed_pool = {(self.level_at, p): f for p, f in self.pool.items()}
                        # discriminate tied separators first: test a state where the
                        # ensemble disagrees (eliminates separators without demotion)
                        dis = [(k, f) for k, f in keyed_pool.items()
                               if k not in ef.obs and ef.disagree(f)]
                        if dis:
                            k, f = min(dis, key=lambda x: (len(x[0][1]), repr(x[0])))
                            fx = self._events_of(k, fam.sig, ef.event)
                            if self.env.levels != self.level_at:
                                stop = True
                                break
                            if fx is not None:
                                ef.add(k, f, ef.event in fx)
                                ef.reopen()
                            continue
                        run_validation(ef, validation_targets(ef, keyed_pool),
                                       lambda k, s=fam.sig, e=ef.event:
                                       self._events_of(k, s, e), self.log)
                        if self.env.levels != self.level_at:
                            stop = True
                            break
                    if stop:
                        break
                if not stop:
                    self._try_exploit()
                    self._comp_round = getattr(self, "_comp_round", 0) + 1
                    if self._comp_round % 15 == 0:
                        from .composer import composition_run
                        composition_run(self)
        except Done as e:
            self.log(f"  DONE: {e} at action {self.env.actions}, levels {self.env.levels}")
        except ReplayDivergence as e:
            self.diverged = str(e)
            self.log(f"  REPLAY DIVERGENCE: {e} - game excluded per prereg")
        self._archive_level()
        return self.result()

    # ------------------------------------------------------------ reporting
    def result(self):
        fam_dump = {str(s): f.describe() for s, f in self.fams.items()}
        validated, conditional = [], []
        for s, d in fam_dump.items():
            for ev, ed in d["events"].items():
                if ed["status"] == "VALIDATED":
                    validated.append({"sig": d["sig"], "event": ev,
                                      "rule": ed.get("rule", {}),
                                      "perm_p": ed.get("perm_p")})
                    if ed.get("rule", {}).get("kind") == "cond":
                        conditional.append({"sig": d["sig"], "event": ev})
        return {
            "options": [o.describe() for o in getattr(self, "options", {}).values()],
            "compositions": getattr(self, "comp_log", []),
            "actions": self.env.actions,
            "levels": self.env.levels,
            "deaths": self.env.deaths,
            "diverged": self.diverged,
            "replays": self.lab.replays,
            "replay_verified_frames": self.lab.replay_verified_frames,
            "validated_n": len(validated),
            "conditional_n": len(conditional),
            "validated": validated,
            "families": fam_dump,
            "levels_detail": self.records,
        }


def run_game(game, budget, log=print, env=None, out=None):
    from .twins import MockIVEnv
    ive = MockIVEnv(env, budget) if env is not None else IVEnv(game, budget)
    ive.reset()
    agent = IV1(ive, log=log)
    res = agent.run()
    if out:
        pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(out).write_text(json.dumps(res, indent=1, default=str))
    return res
