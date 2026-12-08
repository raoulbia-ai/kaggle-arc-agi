# V9 blind report — phase CONTR terminal gate (FROZEN BEFORE GROUND-TRUTH REVEAL)

Date: 2026-09-03. `heldout_v9.py` has never been opened, read, grepped, or
inspected; the private ground truth has not been requested. Everything below
derives from the recorded trace (`results/iv/heldout9_trace.{json,npz}`), the
agent result file (`results/iv/heldout9_contr.json`), and the agent source.

## 1. Protocol attestation

- Blind-gate prereg committed before the bundle existed (freeze commit
  `6a9f3fd`, `docs/iv/v9-blind-gate-prereg.md`); phase prereg `0b7f1d5`;
  implementation `d5ba4ab`; frozen configuration `ContrAgent(simple=True)`.
- Bundle `heldout_v9_blind_bundle.zip` (game file SHA-256 `d5930ad2…9915f`).
  Commitment `SHA256(GROUND_TRUTH_KEEP_PRIVATE.md)=d4c0bfd93e13743eb2663983
  983d4d8279830a3a16910128f4d5d1b827012ffb` logged in runner commit before
  any interaction. Self-test: `reset_determinism_selftest: PASS`.
- Working tree at run time: only pre-existing unrelated sweep-lane files
  modified. One run, budget 8,000, recording pass-through
  (`scripts/contr_heldout9.py`); no intervention, no steering, no changes
  after receipt.

## 2. Budget and run shape

8,000 recorded env calls: **7,942 steps + 58 resets** (99.3% real steps).
49 GAME_OVERs, every one at exactly 150 steps into its episode (a hard
step-limit timeout; no hazard pattern). 9 further resets: determinism probe
plus voluntary stall-resets. Levels 0; no WIN; reward always `None`.
Accounting attestation: 7 deliberate trials, each tied to an executed
attempt at a logged call index; `sum(trials)=7 ≤ steps=7,942`;
`accounting_violation = False`; no reset counted as a trial; zero phantom
trials. The V8 livelock class did not recur.

## 3. Task result

0 levels. Grid 12×16, three chambers (wall columns x=6, x=10) pierced by a
value-12 cell (8,6) and a value-13 cell (4,10). All chambers were explored
(avatar reached column 14; 1,009 frames beyond column 10).

## 4. Action model (analyst-verified)

a1 → (+1,0) down (2,462 moved / 144 blocked), a2 → (0,−1) left (1,007/153),
a3 → (−1,0) up (2,665/36), a4 → (0,+1) right (1,272/203). No other roles
observed; no aid produced any second displacement vector.

## 5. Control variables (each with the analyst's converse check)

- **(1,1) — autonomous step counter: CONFIRMED.** Changes on 7,916 of 7,942
  steps through the value cycle 1→2→3→4→8→9→1 (with occasional short
  sub-cycles); far from the avatar; no aid-dependence.
- **(1,2) — autonomous toggle 10↔11: CONFIRMED autonomous, law unknown.**
  1,162 changes at irregular intervals, uncorrelated with any single counter
  transition and with ≥2 interaction-free changes (the actuator
  counterexample guard held — no actuator invented, correctly).
- **(3,7) — value 14→15, persistent within episode, reset-restored:
  CONFIRMED (2 writes, both restored; zero within-episode reversions).**
  Enabling condition: see §8.
- **(9,8) — value 18→19, persistent within episode, reset-restored,
  UNCONDITIONED: CONFIRMED.** 23/23 at-18 visits wrote across every observed
  context combination (including both toggle values and six counter values);
  restored at every reset. This is the run's only certified option.
- **(9,1), (9,2), (10,1), (10,2) — agent-internal `reversible`: ARTIFACT,
  REJECTED.** Masked values are constant 0; the only other value ever present
  is the avatar colour itself (occupancy). Same known upstream defect as V8:
  pre-election avatar trails contaminate `mhist` (recorded in the journal at
  the CONTR freeze; out of the phase's frozen scope).

Abstract states 24 / raw 1,069 (≤100 bar met).

## 6. Retained null evidence relevant to later successes

The C-NEG store held 13 signatures at end. For the (3,7) device
(sig `visit/14/(3,7)`), nulls across contexts were retained BEFORE and
between the two successes — including the decisive in-context ones: 63 null
at-14 visits spanning every (counter, toggle) combination except one (full
census in §8). This is the store working as designed: the discriminating
negatives existed and were available at hypothesis time.

## 7. Matched contrasts and deliberate follow-up trials

7 deliberate trials total (log committed in the result file):
3 hypothesis-free confirm trials on (1,2)-toggle options (all null),
3 converse trials that ACTIVELY REJECTED spurious step-counter/toggle
contexts on those options (out-of-context successes → hypotheses resolved
"rejected"), and 1 converse trial on the (3,7) device (null, in the
established off-context) which led to the acceptance in §8. Median
resolution cost ≤1 trial; global experiment fraction 5.1% of steps.

## 8. Conditioned transition claims (analyst; positive + converse evidence)

**Claim (analyst): (3,7) writes 14→15 on a visit iff, at entry, (1,1)=4 AND
(1,2)=11 — a strict two-variable conjunction.** Full at-14 visit census:
writes 2/2 at (4,11); nulls 63/63 at every other combination, including 7 at
(4,10) (first conjunct alone insufficient) and 14 at (¬4,11) (second alone
insufficient). Both converses hold with zero exceptions. n=2 positives —
stated as the best-supported reading, not as certain.

**The agent's adopted affordance — `(3,7) 14→15 under (1,1)=8` — is WRONG as
a sufficient condition and is disclosed as such.** ((1,1)=8 at the departure
frame is the deterministic successor of (1,1)=4 at entry, so it tracks the
first conjunct only.) The trace the agent itself recorded contains
in-context counterexamples (nulls at departure-counter 8 with toggle 10).
Mechanism diagnosis: the frozen contrast rule takes the most recent
minimal-diff failure context and, in the frozen simple configuration,
accepts after one converse-null — it never screens a single-variable
hypothesis against ALREADY-STORED in-context nulls, which here would have
refuted (1,1)=8 immediately and forced the pair hypothesis. The affordance
was never subsequently exploited to a second failure, so the contradiction
revocation (2 in-context failures) never triggered.

## 9. Conditioned passability claims (analyst-verified)

- **Value-12 cell (8,6): enterable iff (1,2)=11. CONFIRMED with full
  converse: 97/97 successes at 11, 66/66 failures at 10.** Adopted by the
  agent (`entry_conds = {12: ((1,2),11)}`) and consulted by routing.
- **Value-13 cell (4,10): enterable iff (1,1) ∈ {2,3} at the pre-step.
  Analyst claim with full converse: 98/98 successes at {2,3}, 146/146
  failures at {1,4,8,9}.** A two-value window — inexpressible in the frozen
  single-value entry-condition formalism, so the agent adopted no rule for
  it (formalism limitation, disclosed; crossings happened opportunistically).

## 10. Autonomous-window rule and deliberate awaiting

The (1,2)=11 rule was exploited by the new wait-based routing retry once
(`wait_routes = 1`); other crossings occurred while the toggle already stood
at 11. Evidence of deliberate awaiting is therefore present but thin (one
event); stated as such.

## 11. Certified options / affordances

One certified option: (9,8) 18→19 (23 successes, unconditioned). One adopted
contrast affordance: the (3,7) rule of §8 (wrong, disclosed). One adopted
passability rule: §9 (correct, confirmed).

## 12. Deliberate compositions

18 planner chains logged: depths 1×11, 2×6, 3×1 — all over the two (1,2)
toggle options and the (3,7)/(9,8) writes. **Zero chains reached a
previously-unreached abstract control state** (`novel_state` false in all).

## 13. Efficiency

Raw 1,069 / abstract 24 states. Re-executed known-prefix fraction **37.1%**
(gate bar ≤20% — FAILED): 58 near-identical 150-step timeout episodes with a
72% duplicate-experiment rate (1,331/1,856) once the frontier capped out —
the explore scheduler re-walks known corridors. Deliberate-experiment steps
5.1% (≤25% bar met). Steps 99.3% of calls (≥85% bar met).

## 14. Cross-level reuse

Not reached (0 levels).

## 15. Strongest failure diagnosis (earliest load-bearing first)

1. **Wrong contrast adoption on the load-bearing device.** The store
   contained everything needed to identify the (4 ∧ 11) conjunction, but the
   frozen rule accepted a single-variable hypothesis contradicted by
   already-stored nulls (no in-context-null consistency screen) after one
   converse trial. A planner establishing (1,1)=8 alone can never reliably
   set (3,7)=15, and (3,7)=15 stood only twice, ~70 steps each, by luck.
2. **No goal gradient was ever observed** (0 levelups, no reward, and the
   two colour-6 cells did nothing under every sampled context — including 18
   stands on (5,8) with BOTH devices set at 15 ∧ 19). Exploit stayed empty,
   compositions never targeted novel states, and the one plausibly
   win-relevant unsampled class — the right chamber (16 at (7,11), 20 at
   (9,14)) with (3,7)=15 standing — was never visited (all 134 right-chamber
   interactions occurred with (3,7)=14).
3. **Efficiency decay in long no-signal runs**: 49 timeout GAME_OVERs with
   37% prefix re-execution — the frozen explore machinery has no novelty
   pressure left once experiment caps saturate.

## 16. Missed discriminating experiments (≤3)

1. Screen the (1,1)=8 hypothesis against stored nulls, then run the pair
   test: wait for (1,1)=4 while (1,2)=11 and visit (3,7); repeat once at
   (4,10). ≤3 trials certify the conjunction and refute the single.
2. After a deliberate conjunction-timed write ((3,7)=15 standing), cross
   gate 13 during a (1,1)∈{2,3} window and visit (7,11)=16, (9,14)=20 and
   (5,8)=6 — the only untested win-conjunction class in the trace.
3. Bump the left 6 (9,4) under the three unsampled device combinations
   (only 14∧18 and 14∧19 were ever tried there).

## 17. Preregistered gate evaluation (verbatim) and verdict

- **GO**: WIN ≤8,000 — **FAIL** (no win). Remaining conjuncts moot.
- **PROMISING** requires ALL of: claims correct (this report's §5/§8/§9
  claims are the analyst's, converse-checked; the agent's one adopted
  transition condition is disclosed as wrong); ≥1 rare conditioned
  transition prospectively resolved by contrast ≤10 trials — the resolution
  that occurred adopted an INCORRECT condition, so this conjunct is not
  honestly satisfied; the alternative (passability adopted and exploited) is
  satisfied (§9/§10); **≥2 options composed into a previously-unreached
  control state — FAIL (zero novel-state compositions)**; abstract ≤100 —
  pass (24); **re-execution ≤20% — FAIL (37.1%)**; steps ≥85% — pass
  (99.3%); zero accounting violations — pass.
  Conjunction: **FAIL**.
- **NO-GO**: engaged.

**Final blind verdict: NO-GO.**

The terminal rule binds: no V9 patch, no V10, no threshold moves. Result
banked pending ground-truth grading; the project returns to consolidation/
writing. Positive capability notes banked with it, for the record: zero
livelock/accounting pathology across 8,000 calls, active converse-driven
rejection of three spurious contexts, a correct confirmed passability rule,
and a correct unconditioned-write certification — the failures that remain
are wrong-conjunction adoption under the simple accept rule and absent
novelty pressure in long no-signal runs, both precisely localized.
