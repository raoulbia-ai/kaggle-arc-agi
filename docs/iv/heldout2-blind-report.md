# Held-out blind report #2 — frozen IV-2 on `blind_game.py` (source never read)

*2026-09-02. Gate 4 of the amended IV-2 prereg. Agent frozen at 8b878f7 (verified clean
tree); runner scripts/iv_heldout2.py = pure interface adapter (ids 1..5 -> game 0..4;
solved episode = LEVELUP w/ auto-reset; failed episode = GAME_OVER; +reward at done =
solve) + full recording; budget 48,000 actions (Amendment 1); ground-truth commitment
d49bb7c1... recorded before the run. Evidence: results/iv/heldout2_iv.json,
heldout2_trace.npz/json (48,000 calls). Written BEFORE any ground truth; frozen at
commit time.*

## 1. Task result

**0 episodes solved** (no `done` with positive reward in 48,000 actions); 62 failed
episodes (all `done` rewards = 0); budget exhausted; no determinism violation
(1,614 byte-verified prefix replays).

## 2. Observed environment (recorded frames only)

9x9 grid. Walls colour 1 (bg by frequency), floor colour 0. Top wall carries a 3-cell
colour-8 bar with one colour-7 cell that slides column 2 -> 3 -> 4 -> 5 -> 2 every step:
**the visible clock, period 4.** Single cells at start: 2 (bottom centre), 3 and 4
(centre), 5 (upper-left), 6 (upper-right).

## 3. Agent-validated operators (15, all conditional, each with withheld predictions
both sides and permutation p < 0.05)

Highlights (full list in heldout2_iv.json; several are phrased on the floor colour 0 -
the complement view of motion - an honest perception quirk, not an error):
- eat-up: `(5 vanished) under UP iff nd5 > 1` — the 5-cell disappears when the cell
  below it is non-floor (= the avatar standing there), and symmetric rules for 6 under
  LEFT/RIGHT (`nl2 / nr2 > 5`) — **contact consumption of items 5 and 6**.
- respawn: `(6 appeared) iff cx6 <= 3.0` under several actions — a new 6 appears when
  none exists (absent-colour default): **items respawn**.
- floor-complement movement events conditioned on `d3_4` and clock-colour positions.

## 4. Trace-level inferences (observational, quantitative)

- **Avatar = colour 2**, exact mapping verified on ~1,300 transitions: action 0 up,
  1 down, 2 left, 3 right (dy,dx exact); WAIT (4) moves nothing.
- **Reward +0.05 on every successful move** (1,299 of 1,299 reward events coincide with
  the avatar actually moving; blocked moves and waits earn nothing). Not goal-shaped:
  direction relative to every object is mixed at reward steps.
- **Items 5 and 6 are consumed on contact** (all 316 + 624 disappearances occur exactly
  when the avatar is at distance 1 and steps in) and carry **no direct reward**;
  6 respawns (624 disappearances of a single-instance item).
- **Colour 3 kills by proximity**: all 62 episode failures occur with the avatar at
  distance 1-2 from colour 3; death reward is 0.
- **Colour 4 flees**: it moved 175 times in the sample and EVERY move increased its
  distance to the avatar; it moves ONLY when the clock-7 sits at columns 4 or 5 —
  **phase-gated evasion (moves on 2 of every 4 ticks)**.
- Colour 3 moved once in 3,000 steps (movable in principle - "two movable objects" -
  but effectively stationary in our data).

## 5. Verified vs speculative

**Verified at the operator bar**: the 15 rules above (consumption, respawn,
floor-complement movement scopes). **Verified observationally** (exhaustive trace
checks, not operator-bar): avatar identity/mapping, per-move reward, contact
consumption, proximity death, phase-gated flight of 4.
**Speculative**: (1) the win condition is CATCHING colour 4 - it is the only object
that actively evades, and its phase-gating (immobile at clock columns 2-3) makes
cornering possible for a phase-aware planner; evidence: nothing else in 48k ever
produced a positive done. (2) colour 3 may be pushable (its single observed move)
and/or a tool against 4. (3) the +0.05 stream and items 5/6 may be decoys.

## 6. Most efficient discriminating interventions (not executed - budget spent)

1. Corner-chase colour 4 exploiting its immobile phases (approach only on clock
   columns 2-3, two approaches per cycle): ~200 actions decide the catch hypothesis.
2. Push-test colour 3 from each side at each phase (16 twins).
3. Contact colour 4 directly (is touching it a solve, a death, or nothing?).

## 7. Exact failure point

The win condition was never triggered, so no positive example existed for the learner:
you cannot validate a rule for an event never observed. The agent's exploration
(novelty + coverage + boundary demands) walks and eats efficiently but has no drive to
CORNER a fleeing object - pursuit of an evasive target is a planning behaviour outside
the twin-experiment repertoire (and, notably, outside anything its mock suite tests).
Deaths (62) show it repeatedly wandered into colour-3's kill radius, which the learner
recorded but the scheduler does not treat as a constraint on route planning.

## 8. Scores claimed (author grades)

Task score: **0**. Mechanism-score claim for level 1: avatar control + per-move reward
+ contact consumption + respawn + proximity death + phase-gated evasion as stated in
sections 3-4; win condition: best hypothesis = catch colour 4 (speculative, stated
before ground truth).
