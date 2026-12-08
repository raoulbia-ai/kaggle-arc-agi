# Heldout V6 blind report — phase CTRL terminal gate (FROZEN before ground-truth reveal)

## 1. Blindness attestation

`heldout_v6.py` was never opened, read, grepped, inspected, or decompiled.
Interaction only via `MyGame().reset()/step()` through a recording pass-through;
the only execution of the bundle file was the README-instructed self-test
(`reset_determinism_selftest: PASS`). Ground-truth commitment logged before the
run: `SHA256(GROUND_TRUTH_KEEP_PRIVATE.md)=7fda236ebbb1e692895334033f6ae92196e056692487610698b3e81ca9e7e026`.
Everything below is derived from the recorded trace only.

## 2. Frozen agent commit

Phase CTRL frozen at `0f0528b` (freeze marker `1cb3ae7`, committed before bundle
receipt); runner-only commit `346f11d`. Zero agent changes after receipt.

## 3. Budget / calls / resets

Budget 8,000 (prereg `2cca390`). Calls used: 8,000 (budget exhausted). Resets:
364. Episode length: mean 22, max 101 (episodes time out at ~100 steps).
GAME_OVERs: 69, all timeouts (exact 101-call spacing; no hazard deaths
identified). In-run determinism probe: no divergence.

## 4. Task score and levels completed

**No WIN. 0 levels. No reward signal ever observed (reward channel null on all
8,000 frames); state never left NOT_FINISHED except the 69 timeout GAME_OVERs.**

## 5. Action model

Grid 10×12, walls colour 5. One avatar with three COLOUR MODES (see §6); in
every mode the same mapping holds, exhaustively over the trace:
a1 = up, a2 = right, a3 = down, a4 = left (blocked at walls/closed gate).

## 6. Mutable state variables

1. Avatar position; avatar MODE encoded as its colour — exactly one of
   {7, 2, 6} exists per frame (census: 7 in 1,439 frames, 2 in 5,993, 6 in 568).
2. Tile 3 at (7,3), left chamber: stepped on by mode-7 avatar → avatar becomes 2
   (124 transformations observed; never reversed).
3. Device 4 at (2,8), right chamber: stepped on by mode-2 avatar → avatar
   becomes 6 (10 transformations; never reversed).
4. Toggle at (2,5), left chamber: 8 ↔ 9, flipped thousands of times (3,841
   frames showing 8, 3,695 showing 9); reversible; avatar can stand on it.
5. Gate at (6,6): colour 10; mode-2 avatar stood on it 57 frames and crossed the
   chamber divider through it 32 times.
6. Gate at (3,6): colour 11 — **never changed in 8,000 frames**.
7. Target at (7,10): colour 12 — **never changed**; both mode-2 and mode-6
   avatars reached Manhattan distance 1 from it with no observable effect.

## 7. Controllable transitions (empirical ledger)

13 of 14 registered options certified (all in ≤3 deliberate trials each, far
under the ≤10-trial bar — certification itself was not the bottleneck):
4 movement options per mode for modes 2 and 6 (successes 136–1,223 and 19–128),
the 7→2 tile transformation (as four direction-specific options, ~30 successes
each), and the 2→6 transformation (9 successes certified + 1 uncertified
variant). The 8↔9 toggle was reproduced thousands of times as part of movement
(standing on/off the device cell) but was never isolated as a distinct option —
see §13.

## 8. Validated operators (causal tier)

None — by frozen design, this phase runs no twin-based causal validation during
play; its ledger is empirical (reproduction-certified) only. No causal claims
are made in this report; every mechanism statement above is an observed
regularity with counts.

## 9. Persistent / reversible changes

- Persistent within episode, irreversible: the mode chain 7 → 2 → 6 (no reverse
  transformation was ever observed; 6 is terminal among visited modes).
- Reversible: the 8↔9 toggle at (2,5).
- Reset restores everything (deterministic reset verified).

## 10. Context-dependent passability rules (observed regularities)

- Gate (6,6)=10 is passable to the mode-2 avatar (32 crossings) and was never
  crossed by mode-7 (0 right-chamber frames as 7) — passability appears
  mode-conditioned. Converse stated: no frame shows 7 on or beyond the divider.
- Gate (3,6)=11 admitted nothing in any mode or toggle state encountered.
- Walls 5 block all modes everywhere (exhaustive).

## 11. Cross-level reuse vs rediscovery

Level 2 never reached — not observable in this run.

## 12. Plans / compositions attempted

None that meet the composition criterion. The exploit drive never armed: no
LEVELUP and no reward option ever formed (the game emits no reward before a
win). Certification executed options singly. The de facto multi-step structure
the agent repeatedly TRAVERSED (transform 7→2, cross gate 10, transform 2→6,
approach 12) was produced by frontier exploration, not by a deliberate plan
chaining ≥2 options toward a target state. Maximum deliberate control depth: 1.

## 13. Strongest failure diagnosis

**Primary: the mode-typed avatar breaks the single-mover abstraction, and the
avatar's colour trail floods the variable set.** The agent elected colour 2 as
its one mover; in mode 7 it had no directed navigation at all (mode-7 phases
ran on undirected probes), and every cell the mode-7 avatar ever crossed shows
values {0,7,...}, classifying as an informative variable — the valuation space
exploded to 1,335 visited valuations over what is truly a ~3-bit abstract state
(mode × toggle × chamber). Per-valuation experiment keys then re-probed the
same physical facts across avatar-position-inflated "states": 33% of all steps
re-executed known prefixes and the true discriminating conjunctions (toggle
state × mode at the target/gate) were each visited only a handful of times.
Secondary: with no reward channel and no level ever completed, nothing promoted
the discovered transformation chain into an exploitable objective, so budget
went to breadth instead of driving the one untouched object (gate 11 / target
12) through the small set of untried conjunctions.

## 14. Missed discriminating experiments (≤3)

1. Touch target 12 as mode-6 with toggle at 9, then with toggle at 8 (2
   trials) — is the win gated on the toggle state at contact?
2. Bump gate 11 at (3,6) in each mode × toggle combination (≤6 trials) — does
   any conjunction open the second gate?
3. Flip the toggle BEFORE transforming 7→2 vs after (order test) — is the
   irreversible mode chain order-sensitive with respect to the reversible
   toggle?

## 15. Preregistered verdict

Bar (frozen in `docs/iv/phase-ctrl-prereg.md`): GO = WIN ≤8,000 with ≥80% of
ground-truth transitions certified in ≤10 trials; PROMISING = no win but ≥2
options composed into a novel abstract state AND re-execution ≤18% of steps;
NO-GO = anything else.

- WIN: no → GO fails.
- Composition: none deliberate → PROMISING fails; re-execution 33% > 18% →
  PROMISING fails on both conjuncts.

**Verdict: NO-GO.**

Per the binding terminal stop in the preregistration, the agent research line
closes with this result. Evidence status: independently authored synthetic
blind evidence, not hidden ARC-AGI-3 evaluation.
