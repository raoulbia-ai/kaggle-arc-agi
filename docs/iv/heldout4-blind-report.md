# Heldout #4 blind report — IV-4 composition gate (FROZEN before ground-truth reveal)

- Agent: IV-4 two-ledger composer, architecture frozen at `3a9ce5f`; bugfix-only reruns
  `8a4a409` (starvation relief) and `52b82a2` (hash-cap relief), TwoLatch sanity
  unchanged after each (2 levels @15.5k).
- Bundle commitment: `4a670851d390cb6295a96ad78adee43f30fa829205125f7d453c1758a0e750d1`
  (`COMMITMENT.txt`). `reset_determinism_selftest: PASS`. Source never opened.
- Budget: 48,000 prereg. Actions used: 2,527 (run self-terminated; see §10). Three
  independent runs (original + two bugfix reruns) all terminated at ~2,500 with
  identical results.
- Evidence status: independently authored synthetic blind transfer test, not hidden
  ARC-AGI-3 distribution evidence.

## 1. Task result / WIN status

**No win. 0 levels completed, 0 deaths, state never left NOT_FINISHED, reward channel
always null.** 0 options induced, 0 compositions attempted.

## 2. Inferred action mapping

Available actions: {0 (reset), 1, 2, 3, 4}. From the full recorded trace (every step,
displacement of the single colour-7 cell):

| action | effect | evidence |
|---|---|---|
| 1 | mover up (−1,0) | 964 moved / 55 blocked at top boundary |
| 2 | **no visible effect, ever** | 861 presses, 0 grid changes, tried at all 18 reachable positions |
| 3 | mover left (0,−1) | 166 moved / 27 blocked at left boundary |
| 4 | mover down (+1,0) | 156 moved / 10 blocked at bottom boundary |

**No action moves the mover rightward.** This is exhaustive over the trace, not sampled.

## 3. Individually reproducible state transitions

Three validated movement operators (twin-validated, permutation p ≤ 0.005, holdout
predictions all correct, converse checked — each rule predicts both when the move
happens and when it is blocked):

- `(a,1) → 7 moved −1 0` iff `cy7 > 1.5` (blocked at row 1) — p=0.0
- `(a,3) → 7 moved 0 −1` iff `cx7 > 1.5` (blocked at col 1) — p=0.005
- `(a,4) → 7 moved +1 0` iff `cy7 ≤ 8.5` (blocked at row 9) — p=0.0

Action 2: classified inert (0/861). No other transitions were ever observed.

## 4. Causally understood vs merely controllable

All three movement rules are causally understood (validated ledger, full bar).
The controllable-options ledger is **empty**: no persistent (non-mover) event was ever
observed, so nothing qualified for option induction.

## 5. Persistent and reversible state variables

The only visible state variable is the mover position (18 reachable values:
rows 1–9 × cols 1–2). Movement is fully reversible (up/down inverse pair; left has no
inverse — leftward moves are recoverable only via the col-1/col-2 corridor, i.e. the
mover can always return to col 2 because it never leaves cols 1–2). The four
single-cell objects (colour 3 at (2,4), 10 at (8,4), 6 at (2,9), 8 at (8,9)) and the
wall layout (colour 5, including the full-height dividing wall at col 6) **never
changed** in any of the 2,527 recorded frames. Distinct grids observed: 18, differing
only in the mover cell.

## 6. Compositions attempted

None. The composer requires at least one induced option; the option registry stayed
empty because no persistent non-mover event ever occurred.

## 7. Maximum composition / control depth

0 (no depth-1 solo reproduction was ever possible).

## 8. States deliberately preserved while seeking another transition

None at the composition layer. At the exploration layer the starvation-relief
mechanism deliberately extended deepest-known states with all children and raised the
duplicate-hash cap to probe same-looking states for hidden state; relief added nothing
three consecutive times, after which the run stopped (all three runs, ~2,500 actions).

## 9. Speculative win condition (explicitly speculation)

The board reads as two chambers split by a solid wall at col 6, each containing two
single-cell objects; the mover starts at (8,2), two floor cells left of object 10.
Given that no action moves right, the win plausibly requires action 2 to do something
non-visible (a hidden latch/counter, or driving a hidden entity — perhaps a mirrored
counterpart in the right chamber), composed with movement to select where/when it is
pressed. If so, the mechanism produced **no visible feedback in any state the agent
could reach**, under up to 6 presses per episode at every reachable position.

## 10. Strongest failure diagnosis

**Reachability under an invisible mechanism, not an exploration bug.** Post-run trace
analysis (source still sealed) shows: (a) the reachable visible state space under
{up,left,down} from the start is exactly the 18 states the agent visited; (b) every
(position, action) pair is fully deterministic in the visible grid — the same input in
the same visible state always produced the same visible outcome, so no hidden state
ever expressed itself in anything the agent observed; (c) action 2 was pressed at all
18 positions dozens of times with zero visible effect. The agent exhausted the visible
state space and correctly stopped. What it did not try: long same-episode action-2
sequences (max 6 per episode; episodes averaged 8.8 actions) — the only uncovered
dimension. A mechanism gated on such sequences would be invisible to any
visible-novelty-driven explorer.

Converse check on the diagnosis: if the failure were instead a pool/prefix bug (states
reachable but never generated), some action would have to produce a visible transition
the pool failed to build on; the trace contains no such transition — every observed
transition lands inside the 18-state set.

## 11. Best remaining discriminating experiments (≤3)

1. **Long action-2 runs:** from reset, press action 2 k times (k = 1..50) at a fixed
   position, checking the grid after each press; repeat at 2–3 positions. Discriminates
   a hidden counter/charge mechanism from true inertness.
2. **Position-sequenced presses:** visit each of the 18 cells and press action 2 once
   per cell in one episode (and in reverse order). Discriminates a positional
   combination lock.
3. **Interleaved parity probe:** alternate action 2 with each movement direction for
   30+ actions in one episode. Discriminates a mechanism gated on press-move
   interleaving (e.g. a mirrored hidden entity that only advances on a2+move pairs).

## Prereg gate assessment (self-graded, before reveal)

- GO: not met (no win; <2 options composed).
- PROMISING: not met (<2 options composed).
- **NO-GO applies** if ground truth contains ≥2 reproducible mechanisms (expected —
  it is a composition game). Zero wrong causal claims are in the validated ledger
  (three boundary-conditioned movement rules only; action-2 inertness is reported as
  an observation over 861 trials, not as a validated impossibility claim).
