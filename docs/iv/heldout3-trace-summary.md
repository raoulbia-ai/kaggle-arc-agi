# Heldout #3 — run trace summary (grader item 2)

- Env calls recorded: 48000 (steps 46264, resets 1736); budget 48,000 — **exhausted** (DONE: BUDGET at action 48001; no self-termination).
- Episode boundaries: 1736 resets => 1734 episodes; lengths median 14, max 101 (short episodes = twin-experiment resets by design).
- Game-action histogram: {0: 6168, 1: 5612, 2: 12721, 3: 7465, 4: 14298} (0 left, 1 verb, 2 down, 3 right, 4 up per trace-verified mapping).
- Terminal events: **0 dones of any kind**; rewards: {0.0: 46264} => **no reward or progress signal ever emitted**.
- Interventions of note: 119 conversions of the colour-3 object to colour 4, all under game-action 1, all with the mover adjacent; 2,725+ verified mover displacements; exploit chains executed (transport + verb fire, logged twice).
- Operator lifecycle at end: {'UNSEPARATED': 46, 'VALIDATED': 16}; total demotions absorbed during the run: 23; validation predictions logged: 116. Validated operators: 16 (all conditional).
- Determinism: 0 replay divergences across all byte-verified prefix replays.

# Blindness attestation (grader item 3)

1. **Source never opened**: `blind_game.py` (v3) was never read, grepped, or inspected in any form; interaction occurred solely via `from blind_game import MyGame` inside the runner subprocess and `reset()/step()` returned values. Same for the sealed `GROUND_TRUTH` preimage (only the .sha256 file was read - it contains the hash line alone).
2. **Agent frozen before the run**: commit f72dbe4, verified pre-run; the only dirty files at freeze-check were two stale v1 sweep-lane logs (results/logs/objarms_bp35_s1_it3.log, results/poc/objarms_bp35_*_it3.json), unrelated to the agent (src/arc_intervene untouched).
3. **No post-result agent changes**: no commit since f72dbe4 modifies src/arc_intervene/ or scripts/iv_*.py logic (post-run commits are the frozen report and this summary only) - verifiable via `git diff f72dbe4..HEAD -- src/arc_intervene scripts/iv_eval.py scripts/iv_heldout2.py`.
4. **Commitment hash logged before the run**: fd5954933a11a24d38593749b6a9714630e94855a285b453a9b593b0ae5ab131 (ground_truth.txt), recorded in-session at bundle receipt and embedded in the frozen report header (commit 6598bd3).