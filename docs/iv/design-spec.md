# IV-1 design spec — intervention-first mechanism learning via twin rollouts

*2026-09-02. New line, new package (`src/arc_intervene/`). The v1 tree
(`src/arc_action_economy/`, existing `scripts/`) is frozen (journal 2026-09-02,
tag `research-close-f63`). Status: DRAFT — awaiting user review. No implementation
before approval; prereg (`docs/iv/prereg.md`) frozen before the first real-game run.*

## 1. Premise and lineage

v1's closed lines share one diagnosis chain: too little **targeted** interaction data →
unreliable mechanism learning (F63: 84% permutation FDR at n=1–5/side) → too few
trustworthy operators (F62: zero validated CAUSED operators) → nothing for the planner
to exploit. Every major v1 failure was a **causal-attribution** failure on observational
data (F56 unconsumed discovery, F59 agency masking, F60 same-colour miscredit, F62 empty
unconditional slice).

IV-1 inverts the epistemology. ARC-AGI-3 is (per F49) deterministic under RESET: replaying
an identical action sequence reproduces identical frames. That makes a **controlled
experiment** available at fixed cost: replay a prefix, vary exactly one action, diff the
futures. Attribution is then by intervention — by construction, not by colour/ambient
heuristics.

What is inherited from v1 (copied into the new package, never imported from the frozen
tree): the Bayesian hypothesis bookkeeping, validation-queue discipline, and exploitation
frontier from `scripts/causal_id.py`; the permutation-control requirement from
`scripts/cid_phase_a.py`; grid structural-diff utilities. What is discarded: ambient
denoising, colour-level agency rules, next-frame-only effect windows, passive trace
fitting.

## 2. The determinism assumption (load-bearing; tested first)

Everything below assumes strict per-game determinism: same level, same action sequence
from RESET ⇒ byte-identical frame sequence. F49 established this where it was tested,
not universally.

**Preflight (per game, before any learning):** RESET; execute a fixed 60-action script;
record all frames; RESET; re-execute; byte-compare. PASS = identical everywhere.
Any game that fails is **excluded from IV-1** (recorded, not worked around — no
statistical-determinism fallback in this iteration). Preflight table committed before
any learning run.

## 3. Data primitive: twin rollouts

Definitions:
- **Prefix** `P`: an action sequence executed from RESET (level start).
- **Twin** `T(P, a, h)`: RESET → replay `P` → execute action `a` → execute `h` steps of a
  fixed **padding action** `p̂` (a known-inert action for this game once one is
  identified; before that, the game's cheapest legal action, held constant across all
  twins of a state) → record frames `f_{L+1} … f_{L+1+h}`.
- **Twin family at state s(P)**: the set `{T(P, a_i, h)}` over candidate actions, all
  sharing prefix and padding.

**Attribution rule:** for twins `T(P, a, h)` and `T(P, b, h)`, any frame difference at
any aligned step is caused by the choice `a` vs `b` at step L+1 — including delayed and
multi-step consequences (the whole future divergence is attributable, because everything
else is identical by determinism). Autonomous dynamics (timers, drifters) are identical
across twins and cancel in the diff. This solves, by construction, the F60 dilemma
(controlled + autonomous same-colour motion) and F59 agency masking.

**Action equivalence classes:** within a twin family, actions with byte-identical futures
are effect-equivalent at that state. The largest class at early states is the inert
class → supplies `p̂` and the control arm. This replaces v1's "no true no-op" problem:
controls are discovered, not assumed.

**Cost model (honest accounting — every RESET, replay and padding step counts):**
one twin costs `1 + L + 1 + h` actions. A family of k actions at one state costs
`k(L + 2 + h)`. Consequences, fixed as policy:
- experiment blocks concentrate near level start (small L) early;
- L grows only along prefixes the planner already values (reaching new contexts);
- h small by default (h=3) and escalated (h=10) only for candidates whose h=3 diff is
  empty but which change on longer horizons in screening.

## 4. What is learned: scoped operators

An **operator** is `(action class, context class C, effect E)`: "in states satisfying C,
action a causes structural effect E". Because the environment is deterministic, a single
twin pair is *proof* of the effect at that exact state; the learning problem is **scope**
(for which states does it hold), not noise. Consequences:

- A counterexample is never noise: it means C is wrong. Response = **boundary-targeted
  refinement**: propose separating features (the frozen v1 atom families, train-only),
  then *schedule twins* on both sides of each proposed boundary — vary context via prefix,
  hold action fixed — until one separator reaches the pre-registered bar or all are
  refuted. This is the acquisition loop F63 proved cannot be replaced by retrospective
  fitting.
- Scope adoption bar (prereg): a condition is adopted only with ≥ n_min tested states per
  side, zero counterexamples on the adopted rule, and survival of the label-permutation
  control (the F63 instrument, now applied *before* adoption, with data volumes chosen to
  make it passable).
- Validation stays withheld-and-sequential (F62's validator discipline): a scoped operator
  is VALIDATED only after passing fresh predictions on states not used to induce the scope;
  demotion absorbs the validation observations (v1 livelock fix retained).
- Cross-level transfer of operators is a hypothesis to re-validate cheaply at each new
  level, never an assumption.

## 5. Planner

The CID-v1 exploitation frontier, consuming VALIDATED operators only: rank by structural
depth (levels > score-tab > unlock chains > movement), chain with movement macros, abort
plans on operator contradiction (the F62 abort semantics, which worked). New: the planner
also *serves the learner* — prefix construction to reach requested contexts is a planning
call, so exploration and exploitation share one machinery.

## 6. Control loop (per level)

1. Preflight passed (game-level, once).
2. **Screening block**: twin family over all legal action classes at the start state
   (small k × small cost) → effect-equivalence classes, inert class, candidate effects.
3. Loop under budget: pick highest-value experiment (EIG-style, as CID-v1) OR execute a
   plan when a validated chain reaches structural depth; on plan abort, feed the
   contradiction back as a counterexample (→ refinement scheduling).
4. On level win: keep operator store as transfer hypotheses; re-screen cheaply.

## 7. Evaluation protocol (honesty section)

- **Contamination declared**: all 25 public games were touched by v1 lines (dev-6 ∪
  F53-audit-7 ∪ F61-5 {ar25, g50t, ka59, lp85, vc33} ∪ F62-6 ∪ m0r0/LoRA). For IV-1 they
  are at best *architecture-naive* (none was used to design IV-1). No public game may be
  called clean; the only clean test is the hidden set, which requires a fresh, explicit
  user approval to touch.
- **Dev set** (adaptation allowed, declared): dc22, re86, tu93 — well-instrumented in v1,
  known mechanism forms (state-conditioned levers, navigation, channel gating).
- **Frozen comparison games** (no adaptation after prereg): chosen in prereg from the
  remaining 22.
- **Arms at matched TOTAL action budget** (experiments, resets and padding all count):
  IV-1 vs v0-capped vs frozen F55 manager (625b485, flags off), ≥2 seeds where the agent
  is stochastic (IV-1 aims to be deterministic given the game; then 1 run suffices and is
  stated as such).

## 8. Mocks (built and passing before any real-game action)

1. **MockOneWay** (ported from causal_id.py): the full discover→validate→plan→WIN chain.
2. **F60-dilemma mock**: controlled mover + autonomous same-colour drifter. v1 colour
   rules provably cannot attribute it; twin diffs must. Regression-gates the primitive.
3. **Conditional-toggle mock** (the F62 coverage gap): action effect gated on a state
   predicate. The scope learner must induce the condition via boundary-targeted twins and
   pass the permutation control.
4. **Nondeterministic mock**: preflight must FAIL it (excludes the game) — tests the
   exclusion path.

## 9. Package layout

```
src/arc_intervene/
  twins.py        # RESET/replay/vary/diff primitive, cost accounting, alignment
  operators.py    # scoped operators, equivalence classes, refinement scheduling
  validate.py     # withheld sequential validation + permutation control (from v1, adapted)
  planner.py      # frontier + prefix-construction service (from v1, adapted)
  loop.py         # per-level control loop, budgets
  mocks.py        # the four mocks
scripts/iv_eval.py     # runner (adapted copy of play_eval patterns; play_eval untouched)
scripts/iv_preflight.py
docs/iv/design-spec.md (this file), prereg.md, findings under docs/findings.md as F64+
```

## 10. Non-goals of IV-1

No LLM in the loop (may be a later iteration's proposer; F58's propose-inside-verifier
shape is the template if ever revived). No LoRA/prediction. No vocabulary growth on the
frozen GoalAgent. No submission. No reopening of any gate-closed line.

## 11. Known risks (stated in advance)

- **RESET cost may dominate**: if levels require long prefixes before anything interesting
  is reachable, k(L+2+h) explodes. Mitigation is the budget policy (§3); if it still
  dominates, that is a *result* (interventional learning unaffordable at ARC action
  budgets), reported against the prereg gate, not tuned away.
- **Determinism may fail on many games** → small usable set; also a result.
- **Scope induction may still be data-starved** even with targeting (conditions on
  unobservable state). The permutation control bounds the damage: we report "no scoped
  operator adoptable at the bar" rather than adopt mirages.
- The strongest contrary case to the whole design: v1's failures were not *data* failures
  but *representation* failures (the atom language cannot express the true conditions);
  targeted data volume will not fix an inexpressive language. IV-1's answer: the
  conditional-toggle mock bounds this from below, and refinement exhaustion (§4) makes
  the inexpressivity outcome observable rather than silent.
