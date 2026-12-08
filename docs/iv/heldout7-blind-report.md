# Heldout V7 blind report — phase ABST TERMINAL gate (FROZEN before ground-truth reveal)

## Protocol attestation

`heldout_v7.py` never opened/read/grepped/decompiled; interaction only via
`MyGame().reset()/step()` through a recording pass-through; the only execution
of the bundle file was the README-instructed self-test
(`reset_determinism_selftest: PASS`). Ground-truth commitment logged before the
run: `SHA256(GROUND_TRUTH_KEEP_PRIVATE.md)=cba161d28b4bcbe5343ccc47a5dc33675838d42b2663390de00f1bb8698e7dcc`.
Everything below derives from the recorded trace only, with converse checks
stated for every persistence claim.

## Frozen commits

Preregistration `bb52137` (before implementation; includes the V7 gate bars and
8,000 budget) → implementation `6a3b906` (all 17 pre-freeze gates + V6 replay
PASS) → freeze marker `d0428c2` → runner-only `cd7179c`. Tree clean at receipt
(two unrelated pre-existing modified sweep-lane result files noted at freeze).
Zero agent changes after receipt.

## Budget / calls

Budget 8,000 (prereg). Used: 8,000 (exhausted). Resets: 446 (434 voluntary
stall-resets + 12 forced). GAME_OVERs: 12, all episode timeouts (exact 121-call
spacing). Episode length mean 17.9, max 121. In-run determinism: no divergence.

## Task result

**No WIN. 0 levels. No reward signal on any frame; state never left
NOT_FINISHED except the 12 timeouts.**

## Action mapping

Grid 11×15, walls colour 5, single avatar colour 7 (no mode changes observed).
Exhaustive: a1 = left (1,124 moves), a2 = down (1,176), a3 = right (2,230),
a4 = up (1,602); blocked at walls. Three chambers (cols 1–5, 7–10, 12–13) with
gate cells (7,6)=10 and (3,11)=11 in the dividing walls; both were traversed.

## Induced abstract variables (agent ledger) and analyst verification

Occupancy-masked, boundary-tagged, converse-checked from the trace:

| variable | in-episode transitions | reset | class (CLAIMED) |
|---|---|---|---|
| (8,8): 12→15 | 46 sets, **0 reversions** | 46 restorations | persistent + reset-restored |
| (2,8): 8→9 | 2 sets (rare; see below), **0 reversions** | 2 restorations | persistent + reset-restored |
| (1,2): 1→2 | 153 sets, **0 reversions** | 153 restorations | persistent + reset-restored |
| (1,1): 1↔2 | 155 up AND 153 down under actions | 1 | **reversible** |

Analyst correction, disclosed: the agent's internal ledger reported (1,1) as
persistent+reset-restored; the occupancy-masked trace shows both directions
in-episode (155/153) — the claimed class above is the corrected, converse-
checked one, and the internal ledger's error on this cell is itself a finding
(the (1,1)+(1,2) pair behaves like a 2-bit saturating counter whose fast bit
the ledger mis-bucketed). (2,10)=4, (8,4)=3, (8,13)=6 were stood upon with no
writes observed (no variable). Avatar mode Z: single value, no transitions.

## Raw vs compressed states

Distinct raw grids: 236. Visited abstract control states: **14**. Compression
≈17×; the position-flooding failure mode of V6 (1,335 states) did not recur.

## Reproducible options

11 registered, 8 certified (each within ≤8 deliberate fires): 4 movement-mode
navigation primitives (implicit), visit-writes for (8,8) 12→15 (46
reproductions) and the (1,1)/(1,2) counter events, plus the rare (2,8) 8→9
write (4 departure-reveals total, 2 masked transitions — below certification;
condition unlearned). No LEVELUP or reward option ever formed.

## Context-dependent passability / reachability

Both gates were passable in observed play (gate 10: 171 occupancy frames; gate
11: 74). Observed regularities, mechanisms NOT established: all gate-10
occupancies had (1,1)=2; gate-11 entry succeeded under both (8,8)=15 (39) and
(8,8)=12 (33) with 4 blocked bumps at (8,8)=12 — a conditional passability rule
exists but was not identified. The (1,1) counter's tick driver is also
unidentified (flips co-occur with right/up moves at ~6% rate, always registered
with the avatar far from the counter).

## Deliberate plans / compositions

Maximum deliberate composition depth: **1** (7 logged depth-1 executions, 2
reaching novel abstract states). The de facto multi-step structure the agent
traversed by exploration (set (8,8)=15, cross gates, reach the right-chamber
cell (8,13)=6, 40 occupancy frames) was never a planned chain, and the one
plausible winning conjunction was never tried: **every visit to (8,13) occurred
with (2,8)=8** — the rare persistent write (2,8)=9 (all 4 reveals at (1,1)=2)
was never combined with a right-chamber approach.

## Cross-level reuse

No level was completed; not observable.

## Interaction-efficiency metrics

Abstract states 14 (bar ≤100 ✓). Duplicate experiments 283/527 = 54%.
Re-executed known prefixes: 4,328/7,554 = **57.3%** (bar ≤20% ✗) — driven by
446 resets averaging 17.9-step episodes: the stall-reset policy thrashed,
replaying short prefixes instead of holding long episodes.

## Strongest failure diagnosis

**Primary: the load-bearing rare transition was never certified or targeted.**
The (2,8) 8→9 write fired only 4 times in 285 visits (an unlearned enabling
condition — plausibly the (1,1) counter phase); at 2 masked transitions it
stayed below the certification floor, so the planner never received it as an
option, no requirement chain could form over it, and the candidate winning
conjunction (seal=9 ∧ right-chamber target) was never attempted. Secondary:
the stall-reset policy burned 57% of steps re-walking known prefixes — with no
reward and the frontier quickly exhausted at 14 abstract states, the drive had
nothing to hold long episodes open for, and the rare-condition experiment
(wait at (2,8) across counter phases) is exactly what short episodes prevent.

## Missed discriminating experiments (≤3)

1. Camp on (2,8): enter/leave it repeatedly across (1,1) counter values (≤40
   actions) — identifies the write condition for the rare 8→9.
2. Set (2,8)=9, then traverse to (8,13)=6 in the same episode (one plan) —
   tests the obvious composite win conjunction.
3. Bump gate 11 systematically under (8,8)=12 × (1,1) values — resolves the
   4 unexplained blocks and the gate's actual condition.

## Exact prereg gate evaluation (frozen bars, verbatim)

- **GO** (WIN ≤8,000 ∧ ≥2-composition ∧ ≤100 abstract states ∧ ≤20%
  re-execution): **FAIL** — no win.
- **PROMISING** (all of: classifications correct vs ground truth; ≥2 options
  composed into a previously-unreached control state; ≤100 abstract states;
  ≤20% re-execution): **FAIL** — max composition depth 1 (< 2) and
  re-execution 57.3% (> 20%); two independent conjunct failures (abstract
  states 14 passes; classification correctness awaits grading but cannot
  rescue the verdict).
- **Verdict: NO-GO.**

Per the absolute terminal rule (prereg `bb52137`): no V7 patch, no V8, no
threshold relaxation, no new variable type. Agent research ends with this
result. Evidence status: independently authored synthetic blind evidence, not
hidden ARC-AGI-3 distribution evidence.
