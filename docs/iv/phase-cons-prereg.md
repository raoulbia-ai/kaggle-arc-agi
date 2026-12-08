# Phase CONS preregistration — consistency, remote effects, goal composition (2026-09-04)

Committed BEFORE implementation. User mandate (V9 grading message): continue
from the sharpened V9 problem statement — "the evidence is often already
present; the system still needs better consistency-based rule selection and
better discovery of remote action→state effects before planning can exploit
it." New iteration `cons.py` copy-extended from `contr.py` (which stays the
frozen V9 artifact); `actv.py`/`abst.py`/`ctrl.py` untouched.

## Root hypothesis (frozen)

Four bounded repairs, each targeting a V9-graded failure, suffice to convert
already-present evidence into a deliberate win on V9-class structure:
(1) hypotheses screened for global consistency against retained negatives
adopt correct conjunctions at zero extra action cost; (2) remote-effect
actuator discovery (validated in V9's own trace at 426/426 attribution)
turns "autonomous" mode variables into producers; (3) frontier composition
through accepted/conditional options reaches unvisited control states
without any reward signal; (4) set-valued windows make two-value autonomous
gates expressible. V9 evidence for each: the (1,1)=8 adoption had stored
in-context refuting nulls; the 6-tile→(1,2) relation was in the actu table
with 100% share and C-ACT merely disabled; zero novel-state compositions
were attempted in 8,000 calls; gate 13's (1,1)∈{2,3} was inexpressible.

## Mechanism commitments (frozen; exactly four changes + config)

1. **CONS-SCREEN (consistency-checked contrast selection).** At hypothesis
   selection, any candidate (single or pair) is REJECTED without trials if
   any stored negative for the same signature (C-NEG null store or the
   option's fail contexts) has a context SATISFYING the candidate. Singles
   all screened out → the minimal consistent pair from the same S/F evidence
   (also screened; hard max 2 variables unchanged). Screening is
   memory-only: zero environment cost. Screen-rejected hypotheses are
   recorded (`screened` counter + resolved map) and never trialled.
2. **CONS-ACT (remote actuators in the canonical config).** The C-ACT
   replication machinery (unchanged triggers: ≥80% signature share, <2
   interaction-free changes, control-relevant, ≤3 replications, promotion →
   producer edges + `actuated`) runs in the canonical configuration. The
   V9-slowness risk sat in the full scheduler, not C-ACT; the canonical
   config remains the simple contrast core (queue 1, converse-first accept
   with the SCREEN) + C-ACT.
3. **CONS-GOAL (goal-directed frontier composition).** The frontier stage
   may compose chains (depth ≤3) through certified AND accepted-affordance
   options — including establishing their conditions and any persistent
   prerequisite — to reach an (abstract control state, region) not in
   `visited_abs`; a persistent write standing plus an unvisited region
   behind a conditional gate is a valid frontier target. Bounded: at most
   one frontier-composition attempt per cycle; blocked targets get
   experiment-style caps (no unbounded replay).
4. **CONS-SET (set-valued entry conditions).** `entry_cond` may return
   (var, {v1,v2}) — the smallest value set (|S| ≤ 2) covering ≥2 successes
   with ≥2 failures outside S and in-context failure rate ≤20% (thresholds
   unchanged); `_passable`, routing and waiting treat membership. Single
   values stay preferred when sufficient (smallest S wins).

No other changes: perception, masking, classes, req(), certification bar,
executor, accounting invariants, watchdogs, budgets all carried verbatim
from frozen CONTR. LLM: NONE. No game-specific predicates.

## Analyst invariant added (process, not code)

Every "autonomous" classification claimed in any future blind report gets an
interaction-attribution converse check (share of changes on
interaction-steps vs walk-steps), not only far/rate. (V9 analyst errors:
"6-tiles inert", "(1,2) autonomous".)

## Synthetic suite (authored now; generic mechanics)

- U1 RemoteToggle: a rare tile toggles a far mode variable; a mode-gated
  passage guards the target. WIN requires deliberate toggle→cross; the
  actuator must be discovered and promoted.
- U2 ScreenConjunction (V9 replica): device writes iff (phase=P AND
  mode=M); passive play stores refuting nulls for every single; the pair
  must be adopted with ZERO trials wasted on screened singles.
- U3 SetWindow: passage enterable during a two-value autonomous window;
  WIN requires adopted set-valued condition + waiting.
- U4 ChainLevel (V9 level-1 replica): toggle mode → mode gate → conjunction
  MARK → window gate → toggle back → LATCH (needs MARK ∧ other mode) →
  exit. WIN required — the composition test.
- U5 guards: FalseCorr (no false context), TrueAutonomous (no invented
  actuator), an irrelevant persistent decoy (bounded trials).

## Quantitative bars (frozen)

- N1 U1: WIN; actuator promoted with ≤3 deliberate replications; the toggle
  producer appears in the winning chain.
- N2 U2: WIN; adopted device condition equals the true pair; ZERO deliberate
  trials on screen-rejected singles; ≤6 deliberate trials total for the
  device; `screened ≥ 1`.
- N3 U3: WIN; set-valued condition adopted with both converses (failures
  outside S, successes inside); exploited by wait-routing ≥1.
- N4 U4: WIN ≤ 8,000; winning chain contains ≥3 distinct non-MOVE
  operators including the actuator toggle and a conditioned write; ≥1
  frontier composition into a previously-unvisited abstract state logged.
- N5 U5: FalseCorr WIN with zero false promotions (converse mechanism);
  TrueAutonomous WIN with zero actuators invented; decoy ≤4 deliberate
  trials.
- N6 efficiency on U1–U4: deliberate-experiment steps ≤25%; re-execution
  <20% on each WIN; zero accounting violations; duplicates on resolved
  hypotheses = 0.
- N7 regression: full CONTR gate suite (C1–C9 semantics) + the 17 ABST
  gates + ACTV B-criteria re-pass with the new canonical agent (actuator
  clause per the C-ACT-on config: T3 actuator bar in its full-mode form).
- N8 V9 diagnostic replay (bookkeeping only, one run, after implementation
  is final; V9 is revealed evidence, never rerun for actions): the actu
  table attributes (1,2) changes to the colour-6 signature at ≥80% share
  with <2 interaction-free changes; CONS-SCREEN rejects ((1,1),8) for the
  (3,7) device against stored nulls and its surviving minimal hypothesis is
  the pair; gate-13 set-window ((1,1),{2,3}) is adoptable from the stored
  entry observations.

## Stop rule (binding)

One implementation pass with synthetic-suite debugging. Abort and report if
any bar stays unmet, if U2/U5 admit a false promotion, or if any mechanism
needs exhaustive enumeration. This phase requests NO blind game; a future
V10 blind gate requires a further frozen preregistration on top of this one.
