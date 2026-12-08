# Phase CONTR preregistration — bounded contrastive affordances (2026-09-03)

Committed BEFORE implementation. User mandate: a bounded mechanism-design pass
on exactly three post-V8 opportunities — negative-evidence memory, contrastive
experiment generation, actuator/affordance discovery — building on the frozen
ACTV agent (`actv.py` stays the V8 artifact; new iteration `contr.py`).
Guiding requirement: MORE INFORMATIVE PER EXPERIMENT, not more experiments.
One informative contrast triggers one cheap discriminating experiment; nothing
requires exhaustive object × state × action sweeps.

## Root hypothesis (frozen)

A small number of matched contrasts (same interaction, different compact
control context, different outcome) identifies useful conditional transitions
and actuators far more efficiently than broad exploration or in-context-only
confirmation. V8 evidence: the (2,7) condition was fully determined by one
null-visit/write pair the agent itself produced, 8 calls apart, and was lost
because negative evidence predating an option is discarded; and V8/ACTV's
in-context-only trials structurally cannot falsify false contexts (T2/B3
artifact coupling), whereas a single CONVERSE trial can.

## Why it differs from ACTV (and does not repeat V8)

- ACTV formed hypotheses only from contexts attached to an EXISTING option;
  CONTR retains filtered pre-option negative evidence, so the first success
  immediately yields a contrast-derived hypothesis.
- ACTV confirmed only in-context (unfalsifiable for always-eventually-succeeds
  devices); CONTR's first deliberate trial is the CONVERSE (establish the
  failure-side context, fire, expect null) — false contexts are rejected by
  one out-of-context success, and a converse success also feeds succ_ctx so
  the frozen `req()` conjunction self-cleans.
- V8's livelock class is excluded by construction: a trial exists only if an
  environment interaction attempt occurred; no-attempt launches are not
  progress; resets are never trials; accounting asserts halt the run on
  violation.
- V8's "autonomous" misread class gets a cheap discriminator: intervention
  replay of the suspected preceding interaction before autonomy is exploited.

## Architecture commitments (frozen; scope per mandate §23)

Only these change vs ACTV: negative-evidence retention, contrast detection,
actuator hypotheses, targeted experiment scheduling, affordance promotion
(incl. a wait-based routing retry for autonomous enabling conditions —
exploitation of an adopted affordance, identified as V8 gap #3), and
safety/accounting. Perception, masking, boundary-tagged stats, classes,
options, certification thresholds, composer/executor, `req()` and the
abstraction are retained verbatim. LLM: NONE. No game-specific predicates.

### C-NEG negative-evidence schema (exact)

`nulls[sig]` with `sig = (kind, tval, cell)` (kind ∈ {visit, touch};
tval = pre-interaction masked value; cell = target cell). Value:
`{"ctxs": OrderedDict{fctx -> [count, last_call]}, "n": int}` where
`fctx = frozenset(control_valuation.items())` over induced variables + Z at
the interaction. Caps: ≤8 distinct contexts per sig (LRU), ≤48 sigs (LRU).
Interest filter (all generic): record a null interaction iff the target value
is non-background (≠0 and ≠ the border colour) AND (the value occupies ≤4
cells on the current grid OR the cell has vstats history OR the value has
entry observations). Blocked-entry negatives stay in the existing
`entry_obs`. Nothing else is retained; movement nulls into background/wall
are never stored.

### C-CON contrast rule (exact)

On a success of option o with pre-context S: for o's sig, scan stored null
contexts F (most recent first); D(F) = {v : S(v) ≠ F(v)}. Take F* minimising
|D|, tie → most recent. |D(F*)| = 1 → hypothesis (v, S(v)). |D(F*)| = 2 →
pair hypothesis ONLY if no 1-var contrast exists across all stored F AND
(o.successes ≥ 2 OR two stored F's agree on the same 2-var diff). |D| > 2 →
no hypothesis from that F. Hard maximum context complexity: 2 variables.
At most ONE active hypothesis + ONE runner-up per candidate (runner-up = the
best single-var alternative from a different F, kept only when evidence is
genuinely ambiguous, i.e. two 1-var contrasts name different variables).

### C-EXP discriminating trial protocol (exact)

Per candidate, trials alternate, cheapest-first:
1. CONVERSE: establish v = F-side value (producer, or bounded wait ≤ EXT_WAIT
   for autonomous v), fire once (with the frozen retry budget), expect null.
2. CONFIRM: establish v = S-side value, fire, expect the effect.
A trial is counted ONLY when the operator was actually attempted
(`o.attempts` increased). Accept when prospective evidence reaches ≥1 clean
converse-null AND ≥1 prospective confirm-success with zero contradictions
(2 trials typical, 3 with establishment retry). Reject the hypothesis
immediately on a converse-success (contrast broken — the succ lands in
succ_ctx and cleans `req()`), or on 2 in-context nulls; then promote the
runner-up (once) or mark the candidate UNKNOWN. Budgets: target ≤6, hard cap
10 deliberate trials per candidate mechanism; at the cap → UNKNOWN, value → 0,
long sleep; revisit only if it becomes load-bearing for the only credible
route (planner justification: its variable appears in a blocked plan's
req/entry chain).

### C-ACT actuator rule (exact)

Track `pre_int` = signature of the interaction attempted at each step. On an
act-boundary change of induced variable z (not attributed to the avatar's own
cell), `actu[z][pre_int] += 1`; changes with no preceding interaction match
count to `actu[z][None]`. Replication trigger — ALL of: (a) z is
control-relevant (z appears in any entry condition, req, or active
hypothesis, OR z is persistent-classed, OR z's value gates a currently
blocked route); (b) one signature holds ≥80% of z's act changes; (c)
`actu[z][None] < 2` (≥2 interaction-free changes establish autonomy by
counterexample — never replicate, this is the T4 guard). Replication: ≤3
deliberate trials of "execute I, observe z within 1 step". Promote on ≥2
reproductions: expose `advance(z)` by registering the observed z-transition
as a D-outcome on I's option, making it a planner-consumable producer for z.
Autonomy is only EXPLOITED (waited on) after either promotion fails or the
None-counterexample holds.

### C-SCHED queue, ranking, budgets (exact)

- Queue: ≤3 active unresolved mechanism candidates globally (by value;
  lower-valued ones archived with sleep), 1 executing + 1 backup.
- Value = impact × uncertainty / cost. impact: 3 levelup/reward; 2 if the
  outcome writes a variable referenced by any req/entry/hypothesis or unlocks
  an unvisited abstract state or is a persistent write; 1 if the target is a
  unique unexplained object (value on ≤2 cells, no known effect); 0.4
  otherwise (below VAL_MIN → pure curiosity never schedules). uncertainty: 1
  until accepted/rejected/UNKNOWN (then 0), halved per prior contradiction.
  cost = 1 + route_len/10 + 2·(wait needed) + 3·(reset needed).
- Global cap: deliberate-experiment env steps ≤25% of total env steps;
  when exceeded, experiment scheduling pauses until the ratio re-enters.
- Duplicate suppression: `resolved[(sig, v, val)] = outcome`; never retest
  unless contradicted passively or it becomes load-bearing with support
  below minimum; suppressed duplicates are counted and reported.

### C-RESET progress preservation (exact)

Before any voluntary reset: hold (≤3/episode, as ACTV) if a top candidate is
executable in-episode or referenced persistent progress is standing. Contrast
trials prefer in-episode execution (cost formula ×3 for reset-needing
designs). New guard: if the same candidate has motivated 2 consecutive
voluntary resets without new evidence, it is parked (long sleep). Forced
resets (GAME_OVER) unchanged; a reset is NEVER a trial.

### C-ACCT accounting invariants (exact, enforced)

1. A trial record = (call index, sig, hypothesis, established context,
   outcome) is appended ONLY when the operator attempt count increased.
2. At every result assembly: `sum(deliberate trials) ≤ total env steps`,
   else `accounting_violation` is set and the run HALTS.
3. No-attempt launches are not trials and not progress; ≥3 consecutive
   no-attempt launches park the candidate.
4. Watchdog: >40 consecutive scheduler cycles without an env interaction
   forces explore-or-reset; the V8 zero-action spin is structurally
   impossible (no-attempt returns non-progress).

## Synthetic falsification suite (authored now, generic mechanics)

- T1 CleanContrast: device write null pre-toggle, success post-toggle; the
  null PRECEDES the first success and any option.
- T2 FalseContrast: hidden modulo-3 device; toggle correlates by chance; the
  converse trial must reject the false hypothesis and `req()` must stay clean.
- T3 Actuator: a phase variable advances ONLY when a specific tile is
  touched (looks clock-like); a gate needs a specific phase; win requires
  deliberately advancing it.
- T4 TrueAutonomous: a genuinely time-driven phase variable gates a passage;
  no actuator may be invented; the wait-based routing retry must exploit it.
- T5 Conjunction: device fires iff two toggles both set; single-variable
  contrasts fail; escalate to the pair only after singles fail with support.
- T6 ExpensiveIrrelevant: a costly rare mechanism with no downstream
  references vs a cheap relevant path; the decoy gets ≤4 deliberate trials.
- T7 PersistentProgress: certification requires a standing persistent
  prerequisite; the reset guard must not destroy it.
- T8 AccountingLivelock (V8 replica): a device observed once, then its
  region is sealed for the rest of the run + one forced GAME_OVER; zero
  phantom trials, ≤2 consecutive resets for it, exploration continues, WIN
  via the other route.

## Quantitative bars (frozen before implementation)

- C1 T1: WIN; condition resolved in ≤4 deliberate trials; composition depth
  ≥2 in the winning chain using the discovered condition.
- C2 T2: WIN; ZERO false promotions; false hypothesis rejected in ≤4
  deliberate trials; device `req()` contains no toggle variable at end.
- C3 T3: WIN; actuator identified with ≤3 deliberate confirmations after the
  first relevant state change; `advance(z)` used in the winning chain.
- C4 T4: WIN; ZERO actuators invented; passage exploited via wait-routing.
- C5 T5: WIN; pair adopted only after single-variable rejection; total ≤10
  deliberate trials for the mechanism.
- C6 T6: WIN; decoy ≤4 deliberate trials.
- C7 T7: WIN; the persistent prerequisite never voluntarily reset away while
  referenced (0 violations).
- C8 T8: WIN; phantom trials = 0 (asserted); ≤2 consecutive resets for the
  sealed candidate; ≥90% of env calls after the seal are steps, not resets.
- C9 efficiency, on T1–T8: median deliberate trials per resolved one-variable
  condition ≤4; deliberate-experiment steps ≤25% of env steps; duplicate
  deliberate tests <10%; known-prefix re-execution <20% on each WIN;
  `sum(trials) ≤ steps` everywhere (accounting assert never fires).
- C10 regression: ALL 17 phase-ABST gates pass with the new agent, plus ACTV
  synthetics T1a/T1b/T3/T4/T6 (B1, B2, B4, B5, B6, B7 criteria) pass, plus
  FalseCorr (old B3) passes BY MECHANISM (converse trial observed in the
  trace, not schedule luck: the device option's ledger shows a deliberate
  out-of-context trial before certification, and no false req at end).
- C11 baseline comparison: the same suite run with the scheduler reduced to
  "first success/failure contrast + one one-variable converse retry + stop"
  (queue of 1, no runner-up, no actuator replication, no pair escalation).
  The full mechanism is adopted only where it beats this baseline on the
  bars the baseline fails; otherwise the simple rule is recommended.

Numbers move only with strong implementation evidence, refrozen before any
evaluation, and any change is recorded in the journal with its reason.

## Stop rule (binding)

One implementation pass with synthetic-suite debugging. Abort and report
NO-GO if: any bar remains unmet; T2 or T5 admits a false promotion; the
mechanism needs exhaustive enumeration anywhere; or accounting asserts fire
on the final gated runs. This phase requests NO blind game; any future blind
gate needs a further frozen preregistration on top of this one. Deliverable:
the mandated report (central mechanism, schemas, rules, budgets, T1–T8
results, efficiency, baseline comparison, one final recommendation).
