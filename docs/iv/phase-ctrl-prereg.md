# Phase CTRL preregistration — controllability-first option graph (2026-09-03)

Committed BEFORE implementation. User approval: "approved" (2026-09-03), on the
judgement pass following V5 GO CONFIRMED.

## Hypothesis (falsifiable, frozen)

An agent that compiles each empirically reproduced transition into an option
(recorded program + precondition signature + reversibility), represents world
state as the valuation of the persistent variables those options control, and
directs behaviour toward unvisited abstract valuations, will solve a
V5-difficulty independently authored blind game in under 4,000 environment
calls — ≥10× less than V5's 39,968 — without weakening the report-tier causal
bar.

## Evidence base (from V5 trace decomposition, results/iv/heldout5_trace.*)

- 88% of steps (33,851/38,348) re-executed already-seen prefixes.
- 99.7% of device toggles (4,809/4,824) were re-demonstrations past the 5th.
- All components individually controllable by call 7,420 (18% of run); winning
  8-state combination first visited at call 32,525 (81%).
- Option ledger 0/21 certified despite hundreds of reproductions: causal-context
  matching gated planning; empirical controllability was never planner knowledge.

## Architecture (frozen commitments)

Central abstraction: EMPIRICALLY CONTROLLABLE OPTION = (precondition signature,
recorded program incl. transport, outcome variable transition, reproducibility
stats, cost, reversibility). Abstract state = valuation of discovered persistent
variables (+ mover region). Unifying drive: controllability-frontier expansion
(add options/variables; visit unvisited valuations). Reset only when the current
abstract state has no untried outgoing edge and no reverse program reaches one.
Certification for PLANNING = k>=3 reproductions (>=80% when attempts>=5);
causal validation remains report-bearing only. Deterministic execution;
falsification and evidence status never delegated to an LLM (no LLM in this
phase's gate; LLM-goal-proposal is a later ablation at most).

Disposition of existing machinery: RETAIN transport (BFS primitives),
determinism checks, prereg discipline; DEMOTE twins/EventFamily to non-gating;
BYPASS scheduler demand queues; REMOVE composer template-executor, hash caps,
starvation relief (in the new agent path only — the frozen IV-4 agent stays
intact for the record).

## Gates (in order; no blind action before all pass)

1. Implementation-correctness mock gates (existing mock suite, new agent):
   OneWay WIN, CondToggle WIN, TwoLatch WIN, AdjPhase WIN, PushPhase >=1 level,
   NonDet divergence detected and recorded. Efficiency on mocks is a sanity
   signal, NOT a gate.
2. ARCHITECTURE FREEZE commit recorded before V6 bundle receipt.
3. V6 blind gate: independently authored game (author told only the interface
   contract and target difficulty "V5-class, different mechanics", NOT the
   architecture); commitment hash logged pre-run; budget 8,000 calls; blind
   report frozen pre-reveal; one implementation + bugfix-only rerun allowance
   (any bugfix must leave mock gates passing, verified before rerun).

## Success bar (frozen verbatim)

- GO: V6 WIN in <=8,000 calls with >=80% of ground-truth device transitions
  certified controllable in <=10 trials each (stretch: WIN <4,000 = the 10x
  mark vs V5's 39,968).
- PROMISING: no win but >=2 options composed into a novel abstract state within
  budget AND re-execution overhead <=18% of steps (>=5x less than V5's 88%).
- NO-GO: anything else.

## Rabbit-hole stop (binding, terminal)

One implementation pass + bugfix-only rerun. On NO-GO or on
PROMISING-without-GO, the agent research line closes permanently; the project
returns to writing with V5 as its terminal positive result. No second blind
game, no threshold tuning, no alternative abstraction retry. Hard ceiling: if
the phase has not reached its frozen V6 run within its first implementation
iteration, stop and write. V5 is contaminated: never re-run, never tuned
against; its ground truth informs nothing in this implementation beyond the
cost-decomposition numbers above (which are trace-derived, not source-derived).
