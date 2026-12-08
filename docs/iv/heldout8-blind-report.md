# V8 blind report — phase ACTV terminal gate (FROZEN BEFORE GROUND-TRUTH REVEAL)

Date: 2026-09-03. Status at freeze: the game source `heldout_v8.py` has never
been opened, read, grepped, inspected, or decompiled; the private ground truth
has not been requested or seen. Everything below derives from the recorded
trace (`results/iv/heldout8_trace.{json,npz}`), the agent's result file
(`results/iv/heldout8_actv.json`), the sanctioned bookkeeping-only replay
(`replay_bookkeeping`, the B9 tool), and the agent's own source code.

## 1. Protocol attestation

- Blind-gate prereg `e028d14` committed BEFORE the bundle existed; phase
  prereg `a13be5e`; frozen implementation `6159f2e`; journal freeze `ba9e1af`.
- Bundle `heldout_v8_blind_bundle.zip` (game file SHA-256
  `bddad358d870273e95c30734cc76514b2ae30babb7eda595401c37a9b4da8d12`).
  COMMITMENT.txt verified equal to the user-supplied commitment
  `cd0c0d70a5e8dd3c2257f1ce02210298db5a492b5fc58162ef9db25f394000f2`,
  logged in runner commit `92a35dc` BEFORE any interaction.
- README self-test executed (only permitted direct execution):
  `reset_determinism_selftest: PASS`.
- Working tree at run time: only two pre-existing unrelated sweep-lane files
  modified (`results/logs/objarms_bp35_s1_it3.log`,
  `results/poc/objarms_bp35_s1_t232r3r_res_Qwen2.5-3B_it3.json`) plus
  untracked V7 trace artifacts; no `src/`, `scripts/`, or `docs/` changes.
- One run, frozen budget 8,000, via recording pass-through
  (`scripts/actv_heldout8.py`). No manual intervention, no steering.

## 2. Budget and run shape

- 8,000 recorded env calls: **648 steps + 7,352 resets**. (The runner's
  internal counter printed 8,001 — off-by-one at the budget stop; the trace
  is authoritative.)
- Episodes with steps: 2 determinism-probe episodes (8 steps each), then 6
  exploratory episodes of 122, 93, 112, 118, 57 and 130 steps.
- 1 GAME_OVER, at call 656 (end of the 130-step episode; cause not
  determined — single event, no hazard pattern established).
- **After call 656 the agent issued 7,343 consecutive `reset()` calls with
  zero interposed steps** (91.8% of the budget). See §12: this is an
  implementation livelock, a violation of the frozen specification.
- Levels completed: 0. WIN: no. Reward: none observed (all `None`).

## 3. Task result

No level completed; no WIN; the right-hand chamber (columns ≥11, containing
the colour-6 cell at (8,13)) was never entered (max avatar column: 10).

## 4. Action model (analyst-verified from trace)

Avatar = the unique colour-7 entity (single instance in all analysable
frames). Displacements, counted over all steps with unambiguous avatar
position: a1 → (0,+1) right (131 moved / 27 blocked), a2 → (−1,0) up
(179/10), a3 → (0,−1) left (124/10), a4 → (+1,0) down (158/9). No other
action roles observed. Converse: no aid produced any displacement other than
its single vector.

## 5. Induced control state

Grid 11×15, wall colour 5; three chambers (columns 1–4, 6–9, 11–13)
separated by wall columns x=5 and x=10, pierced by a value-10 cell at (7,5)
and a value-11 cell at (3,10).

Agent-internal variables and classes, each with the analyst's independent
occupancy-masked converse check:

- **(1,1) — class `autonomous`: CONFIRMED.** Values {1,2,4} plus transient
  flickers to 7; action-boundary cycle 1→2→4→1 (52 changes, 52/52 at
  Manhattan distance ≥3 from the avatar; no aid-dependence). It behaves as a
  slow phase variable ("clock" hereafter, as a label only).
- **(2,7) — class `persistent+reset-restored`: SUPPORTED, n=1 (low
  evidence).** One action-boundary write 8→9 revealed at call 644; zero
  within-episode reversions afterwards (12 steps observed); restored to 8 at
  the following reset (1 of 1 resets). Single event: the class is the best
  reading of the evidence, not an established regularity.
- **(8,8) — class `persistent+reset-restored`: SUPPORTED, n=1 (low
  evidence).** One write 12→15 revealed at call 618; zero within-episode
  reversions (38 steps observed); restored to 12 at the following reset
  (1 of 1).
- **(7,2), (7,3), (8,2), (8,3) — agent-internal class `reversible`:
  ARTIFACT, REJECTED by the analyst.** The recorded transition pairs at these
  cells are (0,7)/(7,0) and (3,7)/(7,3) — they involve the avatar colour 7
  itself. Independent masked replay of the trace shows **zero** non-avatar
  value transitions at these cells (their masked values are constant: 0, 0,
  0, 3). These are avatar entry/exit events leaked into cell-variable
  statistics; the plausible cause (stated as hypothesis, not established) is
  the (1,1)→7 flicker breaking unique-avatar identification on some frames.
  These four cells are claimed NOT to be state variables.

Abstract states: 5 visited in the live run (11 under the bookkeeping replay's
counting); raw states 139. Both ≪ the 100 bar.

## 6. Rare conditioned transitions (candidate ledger)

Two candidates, both visit-writes, both observed exactly once, neither
certified, neither ever re-attempted:

| candidate | first observed | context at event | deliberate attempts executed |
|---|---|---|---|
| (8,8) 12→15 | call 618 (avatar occupied (8,8) at clock=1, write revealed on departure) | (1,1)=1 | 0 |
| (2,7) 8→9 | call 644 (occupied at clock=2, revealed on departure) | (1,1)=2 | 0 |

Ledger state (bookkeeping replay): both candidates ranked at experiment value
2.0 with **hypothesis `None`** — no enabling-context hypothesis could form.

**Central evidentiary finding.** The trace CONTAINS a perfect discriminating
pair for (2,7): a null visit at calls 636–637 (entered at value 8, clock=4,
departure revealed 8 — no write) followed by the writing visit at 643–644
(clock=2). One success and one failure context differing in a single induced
variable. The hypothesis ((1,1)=2) was derivable from evidence the agent
itself gathered — and was lost, because the null visit preceded the option's
creation and pre-success negative evidence is not retained (note_fail
attaches only to already-existing options). The condition stayed unlearnable
in principle, not merely unlearned.

The deliberate counters in the result file read ~146,865 and ~146,863. These
are NOT trials: they count experiment *launches* inside the livelock (§12);
the options' attempt counters are 0. No deliberate certification trial was
ever executed in the entire run.

## 7. Conditional reachability

**Adopted rule: value 10 (cell (7,5)) is enterable iff (1,1)=2.**
Analyst verification with full converse: 25 attempted entries onto (7,5);
8 successes, all at clock=2; 17 failures, 10 at clock=4 and 7 at clock=1;
zero successes off-condition; zero failures on-condition. This is claimed as
an empirical regularity of this run (mechanism unverified). The rule was
adopted by the agent (`entry_conds = {10: ((1,1),2)}`) and consulted by
passability thereafter; all middle-chamber access (including both candidate
discoveries) occurred through this cell during clock=2 windows.

Routing limitation (architecture, not bug): the goto retry for closed
conditional entries requires a PRODUCER of the enabling value. (1,1) is
autonomous — it has no producer — and routing has no wait-for-condition
retry, so post-reset routes to the middle chamber simply failed whenever the
clock was wrong; `execute` returned False without any attempt. This is one
of the three load-bearing failures (§13).

Other special cells (analyst observations, no agent adoption): (3,10)
value 11 entered once (clock=4) with no visible effect; (5,8) value 13
entered 4×, (3,7) value 3 entered 8×, object-3 cell (8,3) entered 44×, all
without masked-value effects; (2,7) at value 9 entered twice, value stayed 9.

## 8. Planner-to-experiment evidence

None demonstrable. The two candidates carried experiment value 2.0 (impact 2:
outcome writes a variable in an unvisited control state) and the run-loop
selected them — but with hypothesis `None` there was no context to establish,
and every launch failed in routing before any approach. Zero deliberate
trials, zero planner-consumable products.

## 9. Options and compositions

Certified options: 0 (beyond the four MOVE primitives, which certify
trivially). Compositions logged: none; max deliberate composition depth 0.
Cross-level reuse: not reached (0 levels).

## 10. Efficiency

- Re-executed known-prefix fraction: 3.1% of the 648 steps (bar ≤20% — met,
  but on a small step base; stated without efficiency credit given §12).
- Abstract 5 / raw 139 states (compression held; position flooding absent).
- Actions spent on deliberate experiments: 0.
- Resets: 7,352 total — ~5 probe/structural, 5 voluntary stall-resets ending
  exploratory episodes, 1 forced (GAME_OVER), and 7,343 livelock resets.

## 11. Epistemic audit

- **Established (converse-checked):** action map (§4); (1,1) autonomous
  cycle (§5); the (7,5)-entry regularity iff (1,1)=2 (§7).
- **Empirical, low-n:** (2,7) 8→9 and (8,8) 12→15 are single-event
  persistent-within-episode, reset-restored writes (§5, §6).
- **Unresolved:** conditions (if any) of the two writes ((8,8) fired at
  clock=1, so it is not gated on clock=2; nothing further inferable at n=1);
  role of values 11, 13, 3, 6; the win condition; the GAME_OVER cause.
- **Rejected:** the four `reversible` cell-variables (masking artifact, §5);
  the deliberate counters as trial counts (§6, §12).

## 12. Implementation defect disclosure (frozen-spec violation) and why the run stands

After the GAME_OVER at call 656, `_experiment_step` entered a livelock: each
cycle it selected a top candidate (value 2.0 ≥ VAL_MIN), trivially
"established" the empty hypothesis, **counted a deliberate trial before any
attempt**, failed in routing without consuming a single env action, and
returned "progressed" — starving the certify/explore/frontier stages forever.
Only stall-resets consumed budget: 7,343 reset calls, ~20 phantom trial
counts per 1-call episode. This violates prereg `a13be5e` commitment 3
("establish …, approach, fire, count the trial"): 293,728 counted "trials"
with zero attempts.

Per prereg `e028d14` §4 a bugfix rerun was attempted. Three minimal
spec-conformant repairs were implemented and gated (patch preserved off-tree;
`actv.py` restored to `6159f2e` byte-identical):

1. count-on-attempt + no-progress-on-no-attempt (sleep 6): **fails frozen bar
   B3** (T2 adopts the false context (1,5)=4);
2. same with sleep 2: **fails B3** identically;
3. frozen accounting preserved verbatim, only "no attempt ⇒ not progress"
   added: **fails B3 and B6** (decoy launches 15 > 6).

Diagnosis of the B3 flips: T2's original pass at freeze was coupled to the
accounting bug — phantom launch-counts triggered the ≥4-trial decoy decay
that muted the false candidate; with any honest repair, active confirmation
deliberately establishes the falsely-hypothesised context before each fire
and self-fulfillingly entrenches it in `req()`. The frozen falsification rule
(3 in-context deliberate FAILURES) cannot fire against a device that always
eventually succeeds in-context, so the false context cannot be rejected
prospectively by the frozen mechanism. **The frozen implementation's B3 pass
was an artifact; under prereg `a13be5e`'s own stop rule ("abort if T2 admits
a false context") the phase, correctly accounted, would not have qualified to
request a blind bundle.**

Because no repaired agent re-passes all frozen bars, the prereg's rerun
precondition is unmet: **no rerun is permitted, and run 1 of the verbatim
frozen agent stands as the V8 result.**

## 13. Strongest failure diagnosis (earliest load-bearing first)

1. **Budget (proximate): the livelock** (§12) — 91.8% of the budget spent on
   no-op resets immediately after both candidates had finally been observed.
2. **Capability (the phase's own target): pre-success negative evidence is
   not retained.** The (2,7) condition was fully determined by two
   agent-gathered observations (§6) and could not be hypothesised because the
   null visit predated the option. Active certification never had anything to
   establish. This failure is upstream of trial budgeting: even unlimited
   deliberate trials with hypothesis `None` would not have tested the clock.
3. **Reachability (architecture): no wait-based routing retry for autonomous
   enabling conditions.** The adopted (7,5) rule was consulted passively, but
   with no producer for (1,1)=2 the router could not wait for the window, so
   post-reset approaches to the candidates failed without attempts.

## 14. Missed discriminating experiments (≤3)

1. Wait at (7,5) for clock=2, enter, visit (2,7) once at clock=4 and once at
   clock=2 (≤2 deliberate trials): certifies or refutes the write condition
   already implied by the trace.
2. Visit (8,8) at value 12 under two clock values (≤2 trials): tests whether
   that write is unconditioned (it fired at clock=1).
3. With (8,8)=15 and (2,7)=9 standing, enter (3,10) value 11 and push right
   toward (8,13) value 6 (1 crossing): probes the plausible win conjunction.

## 15. Preregistered gate evaluation (e028d14, applied verbatim)

- **GO**: WIN ≤8,000 — **FAIL** (no win). Remaining GO conjuncts moot.
- **PROMISING**: requires ALL of —
  - every persistence/reversibility/enabling-condition claim correct vs
    ground truth: pending grading (this report's claims are §5/§7/§11);
  - ≥1 rare conditioned transition actively certified (≤10 deliberate
    trials): **FAIL** (0 certifications, 0 executed trials) — OR ≥1
    state-conditional passability rule adopted and exploited by routing:
    adopted and consulted (§7), granted at most partially (no deliberate
    condition-timed routing demonstrated);
  - ≥2 options composed into a previously-unreached control state: **FAIL**
    (no compositions logged, depth 0);
  - abstract states ≤100: pass (5); re-execution ≤20%: pass (3.1%).
  - Conjunction: **FAIL**.
- **NO-GO**: anything else — engaged.

## 16. Final blind verdict

**NO-GO.**

The terminal rule of `e028d14` applies: no V8 patch, no V9, no threshold
relaxation. The result is banked; after ground-truth grading the project
returns to consolidation/writing. Additionally disclosed for grading: the
frozen agent's internal ledger contains four artifact `reversible` classes
(§5) and inflated deliberate counters (§6); the analyst's claims above are
the report's claims. The B3 artifact-coupling finding (§12) stands as V8's
most consequential methodological result regardless of grading.
