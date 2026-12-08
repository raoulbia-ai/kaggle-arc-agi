# Heldout #5 blind report — IV-4 TERMINAL composition gate (FROZEN before ground-truth reveal)

## protocol

- Frozen agent: architecture freeze `3a9ce5f` + pre-V5 bugfix-only commits `8a4a409`,
  `52b82a2` (run-to-budget stopping fixes; TwoLatch sanity verified unchanged when
  made). **Zero code changes for V5**; V4 declared invalid (adapter action-ID
  exposure) and contributed nothing to this run.
- Runner: `scripts/iv_heldout5.py` (recording pass-through), commit `06aa3cc`.
- Action budget: 48,000 (V4 prereg carried over per instruction).
- Ground-truth commitment logged before run:
  `SHA256(GROUND_TRUTH_KEEP_PRIVATE.md)=f63f8c7a8bc4b091c76d57205cec655216116d3c0ae3e153241de2891dacea51`.
- Source sealed: `heldout_composition_v5.py` never opened/read/grepped; interaction
  only via `MyGame().reset()/step()`; the only execution of the file was the
  README-instructed self-test.
- Determinism: `reset_determinism_selftest: PASS`; in-run replay verification: 1,265
  replays, 25,801 byte-verified frames, **zero divergence**.
- Total environment calls: **39,968** (run ended at WIN). Resets: **1,620**.
- Terminal events: **1 WIN** (final call), 0 GAME_OVER/deaths.

## task result

- **WIN.** Levels completed: 1. Solved at environment call 39,968; the winning
  episode was 99 steps long (last reset at call 39,868).

## action model

Grid 11×12, single mover (colour 7). Exhaustive over all recorded steps:

| action | effect | moved / blocked |
|---|---|---|
| 1 | up (−1,0) | 3,036 / 734 |
| 2 | right (0,+1) | 13,068 / 1,503 |
| 3 | down (+1,0) | 6,870 / 3,326 |
| 4 | left (0,−1) | 8,470 / 1,341 |

Bump semantics: moving into a device cell toggles the device and does not move the
mover (device-relative bump directions observed from all four sides). Moving into a
wall (5) does nothing. Standing on an open gate cell shows the mover there; the cell
reverts to floor when it leaves.

## discovered state variables

1. Mover position (both chambers; 71 cells ever change).
2. Toggle A at (2,5) ∈ {3,4} — toggled 2,096 times.
3. Toggle B at (2,9) ∈ {10,11} — toggled 573 times.
4. Toggle C at (8,3) ∈ {6,9} — toggled 387 times (bottom chamber).
5. Gate 1 at (5,3) ∈ {5 wall, 0 floor} and Gate 2 at (5,8) ∈ {5 wall, 0 floor} —
   the only passages in the horizontal dividing wall (row 5).
6. Static target: colour 8 at (8,8) (never changed).

## controllable transitions

Per the anti-overclaim taxonomy:

**Causally validated operators (frozen evidence standard: twin-validated conditional
rules, permutation controls, holdout prediction): 19.** These include:
- context-conditioned movement rules for all four actions (wall-blocking conditions
  expressed in neighbour/coordinate features);
- device-toggle operators, e.g. `(a,4) → 4 vanished & 3 appeared` iff `nu3 > 3.5`
  (bump A from the right), `(a,3) → 3 vanished & 4 appeared` iff `nu4 > 3.5` (bump A
  from above), and 10↔11 toggle rules for all four bump directions iff `nu10 > 3.5`;
- gate-size-change operators, e.g. `(a,2) → 5 size` and `(a,4) → 5 size` under
  mover-to-device distance conditions.

**Empirically controllable transitions:** all three device toggles were reproduced
on demand by planner chains hundreds of times each (A 2,096; B 573; C 387) with
outcome verified per execution; chamber transit through Gate 1 succeeded in 517
distinct episodes.

**Observed regularity (analyst, from trace; NOT claimed causal):** across all
sampled frames, Gate 1 is open exactly when A=4; Gate 2 is open exactly and only in
the combination (A,B,C) = (3,11,9) (95 sampled frames; no counterexample). Stated
with its converse: no frame shows Gate 2 open in any other combination, and no frame
shows (3,11,9) with Gate 2 closed.

**Option ledger caveat:** the composer's second ledger registered 21 option
candidates but **0 reached controllable status** (its own context-seeking executor
mostly failed to reproduce them; reproduction happened via exploit chains instead).

## persistent/reversible structure

- All three toggles are reversible (bidirectional bump-toggles) and persist across
  arbitrary navigation within an episode; reset restores the base configuration
  (deterministic reset verified).
- Toggle A **alters reachability in both directions**: A=4 opens Gate 1 (expands
  reachable space to the bottom chamber) and, in the (3,11,9) combination, A=3 is
  required for Gate 2 — so re-closing Gate 1 is what opens Gate 2. A transition
  became possible only after another state change (Gate 2 traversal after C set).
- Toggles B and C have no visible effect alone except through the Gate-2
  combination (observed regularity above).

## compositions

Composer-ledger runs (frozen composer, one trajectory each): 12 attempts, depths
[1,0,0,0,0,0,0,0,0,0,1,0], 6 reaching never-visited composite end states.

Planner exploit chains targeting colour 8 ran repeatedly across the run; the final
one produced the 99-step winning episode:

| step | event |
|---|---|
| 23 | bump B: 10→11 (intermediate state: B set) |
| 26 | bump A: 3→4 → Gate 1 opens |
| 36–37 | transit Gate 1 into bottom chamber |
| 41 | bump C: 6→9 (B still set) |
| 53–55 | bumps target 8 from the west in (4,11,9) — **no win** |
| 62–63 | transit Gate 1 back to top chamber (B, C preserved) |
| 83 | bump A: 4→3 — Gate 1 closes, **Gate 2 opens** (combination (3,11,9)) |
| 96–97 | transit Gate 2 |
| 99 | bump target 8 from the north in (3,11,9) — **WIN** |

Executed within one episode; the end state is reachable by no single transition
alone. The trajectory preserved two earlier state changes (B 76 steps, C 58 steps)
and reversed one (A) before the winning bump. Whether the reversal of A was an
explicit planner subgoal or a product of chained search cannot be determined from
the trace; it was planner-generated, not random (the episode is 99 near-shortest-path
steps with zero wasted resets).

## maximum composition depth

- Composer ledger (strict, option-executor-verified): **1**.
- Winning executed trajectory (distinct device transitions composed in one episode,
  ordinary navigation excluded): **4** (B set → A set → C set → A reversed) plus the
  terminal winning bump.

## preserved/reversed states

- Intentionally preserved: B=11 and C=9 held across chamber transits until the win;
  A=4 held across Gate-1 transit both ways.
- Deliberately reversed: A (4→3) at step 83, after which the previously-closed Gate 2
  was traversed — an earlier useful state undone in service of a later objective
  (subject to the intent caveat above).

## causal calibration

- Validated: **19** (all conditional; permutation p ≤ 0.005 class).
- Demoted: **12**.
- Unresolved: **35** (17 unseparated + 18 still learning at run end).
- Contradictory: **0** (no replay divergence; no validated rule contradicted).

## speculative goal model (≤3)

1. Win = touch the target 8 while the toggle combination is exactly (3,11,9) — the
   same combination that opens Gate 2 (supported by the failed west-side bumps in
   (4,11,9) at steps 53–55 vs the winning bump in (3,11,9)).
2. Win = touch 8 from a specific side (north), combination irrelevant.
3. Win = touch 8 after entering via Gate 2 specifically (path-dependent).

## strongest failure diagnosis

(For the capability line, despite the WIN.) **Primary blocker:** the two-ledger
option executor never certified a single controllable option (0/21) — its
template/context-matching reproduction procedure failed where the exploit-chain
planner succeeded, so the composer ledger under-reports a composition the system
demonstrably executed. **Secondary:** 1,620 resets consumed most of the budget on
re-exploration before the winning chain fired at 83% of budget.

## decisive missed experiments (≤3)

1. Solo-reproduction trial of the full Gate-2 combination: from reset, set (3,11,9)
   directly (B, C, leave A) and check Gate 2 — separates combination-lock from
   sequence/path dependence.
2. Bump 8 from the north in a non-(3,11,9) configuration — separates goal models 1
   and 2.
3. Re-run the option executor with exploit-chain-style transport to test whether the
   0/21 controllable count is an executor defect rather than option invalidity.

## preregistered verdict

**GO** — the prereg gate (`docs/iv/iv4-spec-prereg.md`) grades WIN as GO. The win
was achieved blind, without goal specification, by composing multiple independently
reproducible, causally validated state transitions (including a deliberate reversal)
within one episode.

## evidence status

Independently authored synthetic blind transfer test of the frozen composition
architecture. Not evidence about hidden ARC-AGI-3 distribution performance. This
V5 result is terminal for the blind-composition experiment line.
