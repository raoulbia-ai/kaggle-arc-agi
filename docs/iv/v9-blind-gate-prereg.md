# V9 blind gate preregistration — phase CONTR (2026-09-03)

Committed BEFORE any V9 bundle exists on this machine. Frozen agent: phase
CONTR at its freeze commit, configuration `ContrAgent(simple=True)` — the
C11-recommended simple contrast rule (queue of 1, no runner-up, no pair
escalation, no actuator replication, accept on converse-null), with the
shared substrate: filtered pre-option negative-evidence store, converse-first
discriminating trials, accounting invariants/watchdogs, wait-based routing
for autonomous enabling conditions. All bars C1–C9 and the full C10
regression pass IN THIS CONFIGURATION (C3's actuator-mechanism clause is
discharged by the full-mode run and re-scoped in simple mode to the
capability itself: WIN with the phase-advance in the winning chain and zero
C-ACT trials — recorded openly, not silently). No agent, threshold,
representation, experiment-policy, or planner changes after bundle receipt.

## Why a new game is required

V5–V8 are all contaminated: V5/V6/V7 as before; V8's frozen trace was the
direct diagnostic basis for the CONTR design (the null-visit/write pair, the
livelock, the wait-routing gap were all read off it). None may be rerun,
replayed for actions, or used for grading this phase.

## Capability brief for the independent author (ALL the author may know)

- Test whether the agent can learn a RARE CONTEXT-CONDITIONED transition from
  minimal matched evidence: an interaction that fails (null) under one
  observable context and succeeds under another, where retaining the early
  negative observation and running one or two targeted trials suffices —
  encountered too rarely for brute repetition to work within budget.
- Also test CONTROL-STATE-DEPENDENT passability, including a passage gated by
  an autonomous (time-driven) variable whose open window must be deliberately
  awaited, and require the learned pieces to be COMPOSED into a multi-step
  win across levels.
- Difficulty class: V5–V8-like (small deterministic colour grid; single or
  mode-typed avatar allowed; levels allowed; reward optional).
- Interface contract: `MyGame().reset()/step(action_id)`; observation fields
  `.state`, `.levels_completed`, `.frame[0]`, `.available_actions`; action
  ids drawn from {1,2,3,4}; deterministic reset with a self-test printing
  `reset_determinism_selftest: PASS`; bundle = game file + README +
  COMMITMENT.txt with SHA-256 of a private ground-truth file.
- The author must NOT know: the negative-evidence store or its interest
  filter, the contrast rule, trial protocol or thresholds, acceptance/
  rejection rules, wait-routing details, reset policy, or any other
  implementation detail.

## Protocol (frozen)

1. Commitment hash logged in the runner and a commit BEFORE the run.
2. Source sealed: never opened/read/grepped; only the README-instructed
   self-test executed; interaction via the public interface through a
   recording pass-through.
3. Budget: **8,000 actions**. One run.
4. Bugfix rerun ONLY for a violation of the frozen specification (bars C1–C10
   must re-pass in the frozen simple configuration after any bugfix; no
   V9-informed changes of any kind). If no repair re-passes the bars, run 1
   stands.
5. Blind report frozen and committed BEFORE any ground-truth access, with
   converse checks stated for every persistence/reversibility/conditionality
   claim; any wrong such claim in the frozen report is NO-GO regardless.
6. Accounting attestation in the report: zero phantom trials
   (`sum(deliberate trials) ≤ steps`, every trial tied to an executed
   attempt), reset/step split, and the accounting-violation flag.

## Gates (frozen verbatim)

- **GO**: WIN ≤ 8,000 actions AND ≥2 distinct abstract control transitions
  deliberately composed in the winning trajectory (planner chain log) AND
  visited abstract control states ≤ 100 AND re-executed-prefix fraction
  ≤ 20% AND every load-bearing conditioned transition used in the win
  resolved (accepted or exploited) within ≤ 10 deliberate trials from its
  first observed success (trial log inspected; ≤ 6 is the design target) AND
  zero accounting violations. Stretch mark: WIN ≤ 4,000.
- **PROMISING**: no win, but ALL of: every persistence/reversibility/
  enabling-condition claim in the frozen report correct against ground
  truth; ≥1 rare conditioned transition prospectively resolved by contrast
  (≤10 deliberate trials) OR ≥1 state-conditional passability rule adopted
  and exploited by routing (wait-routing included); ≥2 options composed into
  a previously-unreached control state; abstract states ≤ 100; re-execution
  ≤ 20%; env steps ≥ 85% of env calls; zero accounting violations.
- **NO-GO**: anything else. Any wrong persistence/reversibility/condition
  claim in the frozen report is NO-GO regardless of other outcomes.

## Terminal rule (binding)

V9 ends this phase regardless of outcome: no V9-specific patch, no V10, no
threshold relaxation, no second blind benchmark to rescue a result. Win or
lose, the result is banked, graded against ground truth after the report
freeze, and the project returns to consolidation/writing. Any further agent
research would require a fresh explicit user mandate with a new
preregistration.
