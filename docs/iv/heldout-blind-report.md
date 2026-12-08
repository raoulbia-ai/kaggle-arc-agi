# Held-out blind report — frozen IV-1 on `heldout_game.py` (source never read)

*2026-09-02. Agent frozen at e771282 (verified: zero diffs to src/arc_intervene +
scripts/iv_eval.py since freeze); runner scripts/iv_heldout.py (recording proxy only);
budget 4000 actions (every RESET counted); `python heldout_game.py` selftest PASS before
the run.  Evidence: results/iv/heldout_iv.json, heldout_trace.npz/json (all 4000 env
calls, grids, clicks, resets).  This report is written BEFORE any ground truth is seen
and is frozen at commit time.*

## 1. Task result

**0 levels completed. No WIN, no GAME_OVER, 0 deaths.** Budget exhausted at 4001
actions; 37 twin-family states tested; 458 byte-verified prefix replays; no
determinism violation.

## 2. Observed environment (from recorded frames only)

11×11 grid; colour-9 border (40 px); background 0. Contents at level start: avatar
candidate = single colour-1 px at (8,2); single cells colour 4 at (2,2), colour 5 at
(2,8), colour 6 at (7,7); one special cell at (1,5).

## 3. VALIDATED operators (agent's own bar: withheld predictions both sides where
conditional, permutation p < 0.05)

| action | effect | scope | status |
|---|---|---|---|
| ACTION1 | colour-1 moves (−1, 0) [up] | always (within tested region) | VALIDATED, 37/37 states |
| ACTION2 | colour-1 moves (0, +1) [right] | always (within tested region) | VALIDATED, 37/37 states |
| ACTION3 | colour-1 moves (+1, 0) [down] | iff cy1 ≤ 8.5 | VALIDATED cond, perm p=0.0 |
| ACTION4 | colour-1 moves (0, −1) [left] | iff cx1 > 1.5 | VALIDATED cond, perm p=0.0 |
| ACTION5 | nothing | — | INERT (37 states) |
| clicks (every colour + bg) | nothing | — | INERT (up to 37 states) |

Reading: colour-1 is a 4-direction avatar; down is blocked at the floor row (y=9),
left at the wall column (x=1). The two "always" rules are unconditional *within the
visited region* — the agent's tested states never placed the avatar adjacent to the
top/right walls, so the (certain) symmetric blocking there is unobserved; the honest
scope is "unconditional on the evidence, wall-truncation expected but untested."
ACTION5 and all clicks are inert everywhere tested.

## 4. Additional mechanics inferred from the recorded trace (observational, not
operator-validated)

- **Autonomous period-4 colour clock**: the cell at (1,5) cycles 2 → 3 → 10 → 11 → 2
  on EVERY step, action-independent (3,498 consecutive trace transitions, no
  exception). The twin design cancelled it perfectly — correctly attributing it to
  nothing — which is why no operator mentions it.
- **Occlusion, not consumption**: the avatar stood on the colour-4 cell (2,2) eight
  times (drawn over it; restored on leaving; 16 paired transitions). Nothing else
  changed on contact — under every clock phase observed at contact (phases 11 and 2 at
  arrival; arrivals all landed at the same phases because approach paths had equal
  lengths mod 4).
- Colour-5 (2,8) and colour-6 (7,7) cells were **never reached** by the avatar.

## 5. Verified vs speculative

**Verified** (operator bar): the four movement rules with their two boundary scopes;
inertness of ACTION5 and clicks at tested states.
**Speculative** (each labelled with its evidence):
1. The (1,5) cell is a phase clock relevant to winning — evidence: it is the only
   autonomous process, and the game gives no other candidate for a win condition
   trigger; no direct evidence links it to anything yet.
2. Colours 4/5/6 are targets to be visited (possibly in order, possibly at a required
   clock phase) — evidence: they are the only non-wall, non-avatar, non-clock objects;
   standing on 4 alone (at phases 11/2) did nothing visible.
3. Symmetric movement blocking at top/right walls — evidence: floor/left blocking
   validated; border closed; untested.

## 6. Most efficient discriminating interventions (not executed - budget spent)

1. **Phase-controlled contact**: walk onto the colour-4 cell arriving at each of the
   four clock phases (insert 0-3 ACTION5 no-ops before the final step; ACTION5 is
   validated inert, so it is a pure phase delay). 4 short runs discriminate
   "phase-gated contact" from "contact irrelevant".
2. **Order test**: visit 4 → 5 → 6 and 6 → 5 → 4 in two runs; any level/score change
   discriminates ordered-collection from independent targets.
3. One twin family with the avatar at (1,x) and (y,9) closes the two untested wall
   scopes.

## 7. Exact failure point

The agent never progressed because its state pool grew along short prefixes near the
start position (breadth/depth alternation notwithstanding) and its exploration is not
goal-directed: it spent the budget establishing the movement algebra and inertness
tables to validation grade, while the (presumed) win condition sits at unreached cells
(2,8)/(7,7) 10+ steps away, possibly phase-gated. Identification succeeded; directed
exploitation of the identified movement operators (e.g., BFS to the untouched objects
— fully computable from the four validated rules) is the missing component, the same
Gate-C gap as F64.

## 8. Scores claimed (per BLIND_RUN.md)

Task score: **0**. Mechanism score: to be graded by the author against level-1's
core enabling condition; the agent's candidate answer for level 1 is: "4-direction
avatar movement with wall blocking; a period-4 ambient clock at (1,5); win condition
not identified — best hypothesis: phase-timed or ordered contact with the colour
4/5/6 cells."
