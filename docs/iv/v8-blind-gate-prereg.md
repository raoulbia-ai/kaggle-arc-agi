# V8 blind gate preregistration — phase ACTV (2026-09-03)

Committed BEFORE any V8 bundle exists on this machine. Frozen agent: phase
ACTV at `6159f2e` (prereg `a13be5e`; all bars B1–B9 PASS; built on frozen ABST
`6a3b906`; `abst.py`/`ctrl.py` untouched artifacts). No agent, threshold,
representation, experiment-policy, or planner changes after bundle receipt.

## Why a new game is required

V5, V6 and V7 are all contaminated: V5/V6 graded and revealed; V7's frozen
trace was used as this phase's diagnostic replay (bar B9) and its failure
analysis motivated the architecture. None may be rerun, replayed for actions,
or used for grading this phase.

## Capability brief for the independent author (ALL the author may know)

- Test whether the agent can EFFICIENTLY certify rare, context-conditioned
  transitions (a useful transition whose success depends on the value of some
  other observable state, encountered rarely by undirected play) and exploit
  CONTROL-STATE-DEPENDENT passability (a passage/edge available only under
  some state), composed into a multi-step win.
- Difficulty class: V5–V7-like (small grid, deterministic, colour cells,
  single or mode-typed avatar allowed, levels allowed, reward optional).
- Interface contract: `MyGame().reset()/step(action_id)`; observation fields
  `.state`, `.levels_completed`, `.frame[0]`, `.available_actions`; action ids
  drawn from {1,2,3,4}; deterministic reset with a self-test printing
  `reset_determinism_selftest: PASS`; bundle = game file + README +
  COMMITMENT.txt with SHA-256 of a private ground-truth file.
- The author must NOT know: candidate-ledger mechanics, hypothesis bounds,
  certification thresholds, entry-condition adoption rules, reset policy,
  or any other implementation detail.

## Protocol (frozen)

1. Commitment hash logged in the runner and a commit BEFORE the run.
2. Source sealed: never opened/read/grepped; only the README-instructed
   self-test executed; interaction via the public interface through a
   recording pass-through.
3. Budget: **8,000 actions** (comparable to V6/V7). One run.
4. Bugfix rerun ONLY for a violation of the frozen specification (bars B1–B8
   must re-pass after any bugfix; no V8-informed changes of any kind).
5. Blind report frozen and committed BEFORE any ground-truth access, with
   converse checks stated for every persistence/reversibility/conditionality
   claim (the analyst bar below applies to these claims).

## Gates (frozen verbatim)

- **GO**: WIN ≤ 8,000 actions AND ≥2 distinct abstract control transitions
  deliberately composed in the winning trajectory (planner chain log) AND
  visited abstract control states ≤ 100 AND re-executed-prefix fraction ≤ 20%
  AND every load-bearing conditioned transition used in the win was certified
  through ≤ 10 deliberate trials from its first observed success (ledger
  inspected). Stretch mark: WIN ≤ 4,000.
- **PROMISING**: no win, but ALL of: every persistence/reversibility/
  enabling-condition claim in the frozen report correct against ground truth;
  ≥1 rare conditioned transition actively certified (≤10 deliberate trials)
  OR ≥1 state-conditional passability rule adopted and exploited by routing;
  ≥2 options composed into a previously-unreached control state; abstract
  states ≤ 100; re-execution ≤ 20%.
- **NO-GO**: anything else. Any wrong persistence/reversibility/condition
  claim in the frozen report is NO-GO regardless of other outcomes.

## Terminal rule (binding)

V8 ends this phase regardless of outcome: no V8-specific patch, no V9, no
threshold relaxation, no second blind benchmark to rescue a result. Win or
lose, the result is banked, graded against ground truth after the report
freeze, and the project returns to consolidation/writing. Any further agent
research would require a fresh explicit user mandate with a new
preregistration.
