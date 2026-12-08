# IV-3 spec + prereg — causal falsification and the reward channel

*2026-09-02. Mandated after F67 (heldout#2 graded 18/100). Core adoption of the author's
prescription: correlations become rules only after counterfactual falsification; reward
is evidence, not bookkeeping. Extends `src/arc_intervene/` (IV-2 frozen ref = 8b878f7).
Gates frozen here, before implementation.*

## Components (exactly four)

1. **Reward as first-class evidence.** The env wrapper carries per-step reward; twin
   rollouts record reward sequences; the pair-diff emits `("REWARD", sign, log-bucket)`
   events at the first aligned step where rewards differ. Reward rules then flow through
   the SAME machinery (conditions, permutation control, withheld validation). ARC games
   (no reward channel) are unaffected.
2. **Causal-falsification probes in the loop.** Before a CANDIDATE rule with a
   POSITIVE-reward or terminal event may enter validation, the scheduler runs its null
   probe: the pad twin extended at a side-1 state (does the effect occur WITHOUT the
   action?) - by pair-diff construction this is usually settled, so the probe is cheap
   confirmation; its real force is on `always`-scoped rules, which now require one
   side-1 pad-extended null before validation.
3. **Reward-greedy chaining.** The exploit chain, after a fire that a validated
   positive-REWARD rule predicted, REPEATS the fire while the rule stays side-1
   (cap 8 per target per chain) - pushes migrate objects; locks and wins become
   reachable without bespoke Sokoban planning.
4. **Analyst falsification protocol (report layer).** A blind report may state a causal
   claim ONLY with its falsification row: forward correlation, CONVERSE correlation,
   and a counterfactual probe (from the trace where present, else executed in a fresh
   deterministic session before ground truth, from a reserved probe budget of 2,000
   actions). The four F67 probe archetypes (wait-under-autonomy, hold-under-proximity,
   approach-without-object, empty-floor-walk) are the mandatory checklist.

## Gates (in order; applied verbatim)

1. **Mock gate**: all 9 IV-2 checks still PASS, plus **PushPhase** (authored to
   heldout#2's shape: phase-gated pushable objects, matching pads, +reward per push,
   lock bonus, episode timeout, NO death/autonomy/consumption): IV-3 must (a) validate
   a positive-REWARD rule whose condition references the push window (clock feature +
   adjacency), (b) achieve a lock (level up via done-with-positive-reward), and
   (c) adopt no rule attributing motion of a pushable object to any condition lacking
   the clock/adjacency context once bars are met.
2. **Regression gate (heldout #2, burned, source still unopened): @48k** - (a) validated
   positive-REWARD push rules for BOTH objects with their (complementary) windows,
   (b) at least one lock event observed (reward >= +1). Full solve = stretch, not gate.
3. **Sanity**: dc22 >= 10 validated @ 8k (regression floor).
4. **Frozen gate (heldout #3)**: NEW user-authored blind game, agent frozen first,
   budget 48,000, report under the component-4 protocol. PASS = author-graded mechanism
   score >= 50% of available points on level-1 mechanics, or any task success.

**Verdicts**: IV3-GO (all pass) / IV3-PARTIAL (1-3 pass, 4 fails) / IV3-NO-GO (1-3 not
all passable in one implementation + bugfix reruns). Stop rules, accounting, non-oracle
boundary as before.
