# Phase ACTV preregistration — active controllability (2026-09-03)

Committed BEFORE implementation. User mandate: new phase attacking the two
V7-established blockers — (1) targeted rare-event experimentation, (2)
control-state-dependent reachability — while retaining every capability the
V1–V7 line demonstrated. V7 is banked evidence, never patched or rerun.

## Root hypothesis (frozen)

The agent usually already induces the discriminating control variable; it fails
because it neither deliberately gathers evidence around rare high-value
transitions (V7: 2 masked seal-writes, condition unlearned though (1,1)
predicted it perfectly) nor lets reachability depend on control state (V7:
gate passability separable by (1,1), inexpressible in per-(mode,value)
passability). Making certification ACTIVE and passability CONDITIONAL turns
the existing compact control model into an efficient unfamiliar-game solver.

## Why genuinely new

- vs F54/F55 novelty exploration: experiments are planner-coupled (chosen
  because their result changes what the agent can do), not novelty-driven.
- vs F62/F63 causal EIG: no broad retrospective conjunction search; hypotheses
  only around observed transitions, over already-induced variables, single
  variable first, prospective confirmation mandatory, negatives counted.
- vs phase CTRL: certification stops being passive-chance; an uncertain
  candidate creates an active confirmation obligation with context
  establishment, instead of cooldown-and-hope.
- vs phase ABST: the compact state is retained unchanged; what is added is a
  candidate ledger + conditional edges + reset opportunity cost, i.e.
  planner-directed active certification over the ABST representation.

## Architecture commitments (frozen)

1. New agent `actv.py` extends the frozen ABST representation verbatim
   (perception, masking, boundary-tagged stats, options, composer, navigation);
   `abst.py`/`ctrl.py` untouched as V7/V6 artifacts.
2. CANDIDATE LEDGER: every observed-but-uncertified option with >=1 success is
   a candidate {enabling-context hypothesis, deliberate trials, successes,
   failures}. Hypothesis space bounded: ONE induced variable first; a pair only
   if no single variable discriminates AND >=3 successes support it; hypotheses
   only from succ/fail contexts of actual transitions (no free conjunctions).
3. ACTIVE CONFIRMATION: establish the hypothesised context deliberately
   (producers for controllable variables, extended wait <=40 ticks for
   autonomous ones), approach, fire, count the trial. Falsification: >=3
   in-context deliberate failures drop the hypothesis (next candidate variable
   or unexplained + long sleep). Promotion: the option's UNCHANGED certification
   bar (>=3 successes, >=80% at >=5 fires) - thresholds are not lowered; data
   gets better.
4. EXPERIMENT VALUE = impact x uncertainty / cost. impact: 3 levelup/reward;
   2 if the outcome unlocks an unvisited control state or its variable appears
   in any req/edge condition; 1 otherwise; decayed 4x when >=4 trials show no
   downstream reference (decoy). uncertainty: 1/(1 + deliberate_failures/4),
   zero once certified/falsified. cost: 1 + route/10 (+2 if waiting needed).
5. CONDITIONAL REACHABILITY: per target value, entry observations (control
   context, success) recorded on every entry/blocked attempt; enabling context
   adopted when >=2 successes share one variable's value AND >=2 failures
   differ AND in-context failure rate <=20%; refuted and dropped when
   in-context failures exceed 20%. `_passable` consults adopted conditions;
   navigation gains a context-switch retry (generalising the mode-switch
   retry): if goals become reachable under a producible condition, produce it,
   then route.
6. RESET OPPORTUNITY COST: a voluntary (stall) reset is deferred while (a) a
   candidate with value above threshold is executable this episode (bounded
   holds per episode), or (b) a persistent variable referenced by any
   req/condition is currently set. Forced resets (GAME_OVER) unchanged.
7. EXPERIMENT MEMORY: the candidate ledger and adopted conditions persist
   across resets; after reset the agent re-establishes the required context
   deliberately rather than rediscovering it.
8. COMPOSITION PRESERVED: the composer/executor is untouched; newly certified
   conditional options become planner-consumable immediately (producers).
9. LLM: NONE.
10. No game-specific predicates anywhere.

## Synthetic suite (generic mechanics, authored now)

- T1a RareCondToggle: device write gated on a bumpable toggle; win needs
  toggle -> write -> target chain (composition).
- T1b RareCondClock: device write gated on a slow autonomous clock phase
  (rare passive coincidence; waiting required).
- T2 FalseCorr: device write driven by a hidden modulo counter; visible decoy
  toggle correlates by chance passively; prospective trials must falsify.
- T3 CondPassage: a passage cell enterable only under a toggle state; target
  behind it.
- T4 PrereqReconstruct: T1b with a short episode timeout forcing resets
  mid-confirmation; certification must span episodes via experiment memory.
- T6 DecoyRare: T3 plus a rare decoy write with no downstream references.

## Quantitative bars (ALL must pass before any blind request; frozen)

- B1 T1a: WIN; the gated option certified within <=10 deliberate trials of its
  first observed success; composition depth >=2 in the winning chain.
- B2 T1b: WIN; certified <=10 deliberate trials.
- B3 T2: WIN; ZERO adopted false enabling contexts (ledger inspected).
- B4 T3: WIN; entry condition adopted with <=6 targeted in-context attempts.
- B5 T4: WIN; certification spans >=2 episodes, <=10 deliberate trials total.
- B6 T6: WIN; decoy candidate receives <=6 deliberate trials.
- B7 efficiency: re-executed known-prefix actions <20% on each of T1a/T1b/T3/T4.
- B8 regression: ALL 17 phase-ABST gates pass with the NEW agent (legacy 6 +
  G1-G5), including ModeGate composition depth >=2.
- B9 V7 diagnostic replay (bookkeeping only, one run, after implementation is
  final): the candidate ledger contains the seal-write option with hypothesis
  ((1,1)=2); the conditional-reachability store adopts (1,1)=2 for the gate-10
  value; the seal-write candidate ranks top-2 by experiment value. No action
  optimisation on V7; no task-completion claims.

## Stop rule (binding)

One implementation pass with synthetic-suite debugging. Abort WITHOUT any
blind evaluation if any bar remains unmet, if T2 admits a false context, if
composition regresses, if reset replay stays >=25% on the new tests, or if any
game-specific predicate is needed. This phase does NOT request a blind game;
a future blind environment requires a further frozen preregistration on top of
this one.
