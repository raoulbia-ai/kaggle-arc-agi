# Phase ABST preregistration — induced control-state abstraction (2026-09-03)

Committed BEFORE implementation. User decision: "OPEN ONE STATE-ABSTRACTION
BREAKTHROUGH PHASE" — the FINAL agent-research phase. V7 has already been
independently authored before this implementation exists; it must not be
received until the architecture freeze.

## Hypothesis (frozen)

An agent that induces a compact factorised control state from interaction
traces — occupancy-masked cell variables plus the avatar's own colour as a mode
variable, with episode-boundary-tagged transition statistics separating
in-episode dynamics from reset restoration — and that keys experiments and
plans over (control state, region) instead of raw observations, will solve a
new blind environment efficiently where V6's raw-state agent failed.

## Evidence base (V6 trace audit, results/iv/heldout6_trace.*)

- 1,335 visited raw valuations over a ~12-state true control space.
- Load-bearing write at (2,5): within-episode 8->9 x52, 9->8 x0; all 50
  reversions were resets — invisible to the option ledger (avatar-occupancy
  transitions are transit-filtered) and misclassified "reversible" by the
  analyst (F67-class error).
- Exit cell (7,10): ZERO attempted steps in 8,000 actions despite distance-1
  adjacency — per-raw-valuation duplicate keys permanently outranked it.

## Architecture commitments (frozen)

1. Control variable = occupancy-masked per-cell value (under-value), qualifying
   when its masked history has >1 value and is not autonomous; plus Z_avatar
   (the mover entity's colour; the mover is tracked as an entity, its colour a
   first-class variable); plus movable-object positions. No semantic
   predicates (no key/door/switch/seal/exit/inventory/etc.).
2. Every transition tagged b in {action, reset, levelup, gameover}. Persistence
   classification uses b=action statistics ONLY; reset restoration is a
   separate map. Reset-restored persistence must be structurally impossible to
   confuse with in-episode reversibility.
3. state identity = (control valuation, region of mover under current
   mode-conditioned passability); experiments and option evidence keyed by it,
   never by raw grid or mover cell.
4. Operator classes: touch (move into a colour from a side), visit (enter +
   depart; departure-revealed writes), fire (non-movement aid). Passability
   learned per (avatar mode, cell value).
5. Options: empirically certified (>=3 successes; >=80% when attempts>=5),
   reqs learned over control variables only; planner consumes reproducible
   transitions without causal explanations (V5 lesson retained); one-way
   (unreverted) edges are spend-deliberately priced.
6. Single progress drive: expand the reliably controllable abstract state
   space (certify options; reach unvisited (cs, region) nodes; levelup/reward
   chains first). No raw novelty objective.
7. Cross-episode: RESET/GAME_OVER clear episode state, never learned
   knowledge; LEVELUP retains colour-level operator knowledge (reverified
   cheaply) and retires cell-level bindings that no longer match.
8. LLM: NONE in the gated experiment.
9. Disposition: ctrl.py stays frozen (V6 artifact); abst.py is the new
   iteration; twins/transport primitives reused where load-bearing.

## Pre-freeze bars (ALL must pass before requesting V7; exact, frozen)

Legacy gates (unchanged criteria): OneWay WIN; CondToggle WIN (20 levels);
TwoLatch WIN; AdjPhase WIN; PushPhase >=1 level; NonDet divergence detected.

New invariant gates (synthetic, authored now, generic mechanics):
- G1 ResetRestore: game with one reset-restored persistent variable and one
  in-episode reversible variable. WIN required; classification 100% correct
  (persistent+reset-restored vs reversible), asserted programmatically.
- G2 PosFlood: large arena, tiny control space. WIN; visited abstract control
  states <= raw distinct grids / 10; duplicate experiments on
  control-equivalent states <= 20% of experiments.
- G3 ModeGate: avatar-colour mode chain, mode-conditioned passability,
  visit-written persistent prerequisite, conditioned exit. WIN <= 3,000
  actions; >=2 distinct abstract options compose in the winning trajectory.
- G4 DecoyPersist: irrelevant permanent decoration present. WIN (decoy must
  not absorb the drive).
- G5 Reuse: after RESET, a previously established persistent prerequisite is
  deliberately re-established via known options (no rediscovery from scratch:
  reconstruction episode uses < 1/2 the actions of the discovery episode).
- Certification: every load-bearing option certifies in <= 10 deliberate
  trials on all gates.

V6 diagnostic replay (bookkeeping only, no tuning, no action-count claims):
feeding the frozen V6 trace through the new representation must classify the
(2,5) variable persistent-in-episode + reset-restored (NOT reversible) and
yield <= 134 abstract control states (>=10x reduction vs 1,335).

## V7 gate (frozen now, before receipt)

Budget: 8,000 actions. Protocol: commitment hash logged pre-run; source
sealed; report frozen pre-reveal; one run; bugfix rerun only for a violation
of this frozen spec (all gates must re-pass after any bugfix).

- GO: WIN <= 8,000 AND >=2 distinct abstract control transitions deliberately
  composed in the winning trajectory (planner log) AND visited abstract
  control states <= 100 AND re-executed-prefix fraction <= 20% of steps.
  Stretch mark: WIN <= 4,000.
- PROMISING: no win, but ALL of: every persistence/reversibility claim in the
  frozen report correct against ground truth; >=2 abstract options composed
  into a previously-unreached control state; visited abstract control states
  <= 100; re-executed-prefix fraction <= 20%.
- NO-GO: anything else. A wrong persistence/reversibility claim in the frozen
  report is NO-GO regardless of other outcomes (the analyst bar is part of
  the gate).

## Absolute terminal rule (binding)

V7 ends agent research regardless of outcome. No V7-specific patch, no V8, no
threshold relaxation, no new variable type added because V7 exposed it, no
second blind benchmark. Win: bank it. Fail: bank it. Then consolidation and
writing. V5/V6 are contaminated: never rerun, never tuned against; V6 is used
only as the frozen diagnostic replay defined above.
