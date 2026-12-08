# Held-out blind report #3 — frozen IV-3 agent on `blind_game.py` v3 (source never read)

*2026-09-03. Agent frozen at f72dbe4 (verified; the two modified files at freeze-check
were stale v1 sweep-lane logs, untouched by this run); runner scripts/iv_heldout2.py
--tag heldout3 (pure gym adapter, reward channel live); budget 48,000; ground-truth
commitment fd595493... recorded before the run.  Evidence: results/iv/heldout3_iv.json,
heldout3_trace.npz/json (48,000 calls).  Written BEFORE any ground truth; frozen at
commit time.  Per the IV-3 analyst protocol, every causal claim below carries its
converse check or counterfactual basis.*

## 1. Task result

**0 solves, 0 episode terminations of any kind, 0 rewards (positive or negative) in
48,000 actions.**  16 validated conditional rules; no determinism violation.

## 2. Observed environment

10x11 grid; walls colour 5 (border + internal pillars - a small maze); floor 0.
Single cells at start: 7 (bottom centre), 3 (upper left), 8 and 1 (upper right,
adjacent), two colour-2 cells on the right edge column.

## 3. Mechanics claimed (validated rules + trace verification)

- **Mover = colour 7**, four movement rules validated with wall scopes
  (`nl7<=2.5`-style: blocked by colours > 2, i.e. walls/pillars).  Trace-verified
  action map (game-action: displacement): 0 = left (517 moves), 2 = down (501),
  3 = right (695), 4 = up (1,012); every displacement exact.
- **Game action 1 is the interaction verb**: adjacent to the colour-3 object
  (`d3_7 <= 1.5`) it converts it 3 -> 4.  Converse-checked in the trace: all 119
  observed 3->4 conversions occur under action 1; the reverse (4 -> 3) is NEVER
  observed (one-way).  The agent's validated rules encode exactly this via the pad
  machinery: action-1 was elected pad, so the conversion appears as
  '3 appeared / 4 vanished' on every movement family and, inverted, as
  '3 vanished / 4 appeared' on the pad's derived family - the same mechanism, read
  through the reference frame.
- **A phase display, new encoding**: the right-edge column cycles - the second
  colour-1 cell alternates position/presence ((2,9) <-> (4,9)) and the colour-2 cells
  move.  The verb's condition carries `cx1b <= 4.5` = "second colour-1 absent"
  (absent-feature semantics): **the 3->4 conversion is PHASE-GATED on the display
  state**, the third phase-gated-verb game in a row, with a third distinct clock
  encoding (colour-cycle, sliding cursor, now positional alternation).

## 4. Verified vs speculative

**Verified (operator bar + trace converse checks):** the four movement rules and
scopes; the one-way phase-gated 3->4 conversion under action 1 with adjacency.
**Speculative:** (1) the win condition involves the converted object (colour 4) or
reaching/toggling in some sequence - nothing in 48k produced reward or termination, so
no positive example constrains it; (2) colour 8 / the display cells are goal-relevant
(untested); (3) conversion may be required at a SPECIFIC display phase among the gated
ones, or repeated.

## 5. Discriminating experiments (not executed - budget spent)

1. Convert 3->4, then systematically revisit/touch 8, 1, and the display cells.
2. Attempt conversion at each display phase separately and observe any second-order
   difference (the one-way toggle leaves no visible variation otherwise).
3. Drive the mover onto/next to colour 8 with 4 present vs absent.

## 6. Exact failure point

The game emits NO reward channel signal and NO terminations, so the agent's strongest
exploitation machinery (reward-greedy chains, receptor push-plans) had nothing to hook
onto; chains fired the verb at the object (twice) but with no observable payoff or
event beyond the conversion, exploration had no gradient toward the win condition.
This is the reward-free goal-inference gap - the project's oldest open problem -
now isolated cleanly: identification of every visible mechanism succeeded; the win
condition is invisible to all present evidence channels.

## 7. Note relevant to the ongoing conversion hunt (not a claim about this game)

Exploit chains EXECUTED on this game (transport + verb fire, logged), confirming the
chain layer functions on fresh material and heldout#2's zero-action chains are a
game-specific gating fault there, not a general one.

## 8. Scores claimed

Task score: **0**.  Mechanism claim for level 1: movement mapping + wall scopes;
one-way, adjacency-gated, display-phase-gated 3->4 conversion under action 1;
win condition unidentified (stated plainly).
