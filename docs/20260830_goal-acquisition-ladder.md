# Goal acquisition: blind spots, mechanisms, pre-registered decision rule, escalation ladder

*2026-08-30, after F34. User override: keep pushing on winning levels, but only the missing
goal model is an admissible target (F29–F34 rule out prediction quality, speed and plumbing).
No full runs; insight bought in the cheapest units; each unit must pass before the next is
bought. **Status: DESIGN ONLY — nothing in this document has run. A3 and the B3 numbers await
the user's confirmation or amendment.***

Evidence base for this memo (all read 2026-08-30, none of it used by any iteration before):
the public games' source under `environment_files/<game>/<hash>/<game>.py` (win predicates —
public games only; admissible for analysis and for the oracle test, never for the shipped
agent), `arcengine/base_game.py` (reset semantics), a scan of all 247 exploration recordings in
`results/screen/` for level and reset events, the sweep logs for lane timings.

---

## Part A

### A1. Blind-spot pass — goal evidence in our own logs that no iteration used

1. **The agent throws away the level-up transition.** `agent_play._observe` marks `boundary`
   when `levels_completed` changes and skips appending, so the one transition that carries the
   goal signal is excluded from `transitions`, `outcomes` and training. It survives only as
   `self.levelups[hash(prev_grid)] = spec`, in memory, never persisted, never read by the policy.
2. **GAME_OVER is a level reset, not a game reset** (`handle_reset`: score kept, current level
   reloaded clean; a full reset happens only at action count 0 or after WIN). Six of the seven
   level-able games have a **move counter** (`current_steps` in ar25, vc33, lp85, tn36, tu93,
   lf52 — the bar visible in tn36's first frame) and call `lose()` at zero. Never used:
   (a) the agent gets unlimited retries of the *same* level inside its 1000 actions; (b) the
   counter is an on-screen object that shrinks every action — the only dense, reliable
   progress-shaped signal in these games, which perception sees as "an object that changes every
   step" and the LoRA learns as dynamics noise; (c) the agent has no GAME_OVER handling — after a
   reset the level count and shape are unchanged, so the reset frame is recorded as a normal
   transition (everything "moved") and goes into training.
3. **Reset is a free undo.** RESET while NOT_FINISHED is also a level reset; ar25 additionally has
   ACTION7 = pop a state stack. Goal hypotheses can be tested and retracted for a few actions.
4. **The win predicates are all one schema** (from the sources): ar25 `vplrhaovhr` = every cell
   of the outline covered by the piece; lp85 `khartslnwa` = every piece has a "goal" sprite under
   it; tu93 = every piece's position equals an exit's; r11l = every item flagged placed; vc33
   `ielczunthe` = every coloured piece matched with the slot of the same colour/orientation.
   **Conjunctive "all movers on their matching targets".** F30 tested "reach one object"; F31
   "fit one piece"; nobody tested the conjunction, nor colour/shape matching as the pairing rule.
5. **Exploration recordings carry level and reset labels nobody read.** Every
   `results/screen/probes_<game>_s<seed>_n{400,4000}.json` point has `grid` (pre-action board),
   `executed`, `term`, `actual_changed`, `levels_delta`, `reset`. Scan of 247 files / ~340k steps:
   **8 level-ups in total (cd82 2, sp80 6) and ~2,500 GAME_OVERs** (sp80 273, s5i5 240, tu93 240,
   bp35 186). The seeking policy essentially never completes a level and is killed by the counters
   constantly. Positive goal signal offline: near zero. Negative signal: abundant.
6. **tu93 is the sharpest "goal missing" exhibit:** keys-only, LoRA F1(all) **1.00** on both
   seeking windows, human 19/16 actions for levels 1/2 — and no agent has finished its level 1.
7. **Human per-level action counts** (`human_baseline_actions` in every play JSON) were never used
   to choose targets: level 2 is 6–18 actions on sc25, cd82, ft09, tu93, vc33; 100+ on dc22,
   ka59, ls20, sk48, wa30.
8. **F31 click-response classes** (mover / pointer k=½,⅓ / trigger k=0 / cursor) are persisted for
   r11l only (`results/goal_probe/trace_r11l.json`, 578 click transitions). Play runs write no
   per-step logs; no other game's click responses were saved.

### A2. Three divergent goal-acquisition mechanisms

Constraints: in-episode, fits 295 s beside the LoRA loop, no reliance on the 3B model's prior
about what a level wants (F30). At least one learns from in-episode reward/transition signal.

**M1 — Coverage-predicate induction (structural prior + in-game confirmation).** Hypothesis space
= "every mover of class *m* coincides with a static target of class *t*", enumerated over
perceived object classes (movers = respond to actions; statics = never move; classes by colour +
size bucket; outlines/gaps from `regions.py`). Pairing candidates: same colour, same shape,
only-one-target. Pick the top pair by a cheap prior (matching colour first, then smallest static
set), drive one mover to one target with the existing BFS/fit machinery, read **confirmation from
the game**: the pair locks (mover stops responding, colour change, counter reset) or a level-up.
Unconfirmed → next hypothesis; RESET when the counter is low. CPU-only, ~1 s per decision.
*Falsification:* offline on the 8 recorded level-ups plus the pre-completion boards from the F30
probe dumps — is the level-up board "one action from all-covered" under some predicate in the
space? Cost 0 GPU-min. *Killed if* no predicate is one action from satisfied on ≥3 of the 5 games
with a level-up board (cd82, sp80, r11l, vc33, ar25).

**M2 — Reward bootstrapping from counters and resets (learns the goal from in-episode signal).**
Signals: level-up (+1), GAME_OVER (−1), counter value (shaping). Because GAME_OVER is a *level*
reset, one 1000-action episode yields many trajectories of the same level. Train a tiny linear
scorer (no LM) on object-relational features — per (mover, static class): bbox gap, overlap
fraction, colour match, count of movers already static — by pairwise ranking: frames nearer a
level-up rank above frames nearer a GAME_OVER; act by one-step lookahead on the scorer with the
heuristic/LoRA dynamics. *Falsification:* offline on recordings, train on seeds 1–2, test rank-AUC
of level-up-adjacent vs reset-adjacent frames on seed 3. Cost 0 GPU-min. *Killed if* AUC < 0.7 on
games with any level-ups — **and offline there are only cd82 and sp80 (8 events): the recorded
data almost certainly cannot bootstrap this.** M2 needs the pilot tier, where its own play
generates the signal; its offline tier is weak by construction (B2).

**M3 — Active probing with reset (experiments, not inference).** Treat each (mover, target) pair
as an experiment: plan the mover onto the target, observe for a *persistent* state change
(something the next two actions do not undo — a lock, a colour flip, a counter reset, a new
object), record the outcome, RESET, try the next pair; then execute the conjunction of confirmed
pairs. Uses F31's mechanics classes to choose *how* to move (keys / pointer / trigger) and the
level reset as the retry. *Falsification:* offline, detect lock events (object becomes permanently
static after coinciding with a target) before the 8 level-ups; in-episode, a 1-game pilot. Cost
~5 GPU-min per pilot game. *Killed if* no lock events precede recorded level-ups (goals are
all-or-nothing on the final action) or the planner cannot reach targets at all (F30's wall —
mechanics, not goal).

### A3. Pre-registered decision rule (PROPOSED — awaiting confirmation)

- **Games (N=7):** ar25, lf52, lp85, r11l, tn36, vc33 (the only games where any level has ever
  fallen) + tu93 (perfect dynamics, keys-only).
- **Bar:** an agent completes **level 2** on ≥1 named game **in every one of R=3 repeats**
  (different seeds; the same seeds for the control), *and* its total levels on the 7 games ≥ the
  heuristic-only control's total in ≥2 of 3 repeats (no pass by regression elsewhere), *and* each
  counted level-2 completion uses ≤3× the human action count for that level.
- **Budget:** ≤ **6 GPU-hours** for the whole ladder (lanes paused only during timed runs, ≤4 h
  total), ≤ **3 working days**, ending **2 Sep 2026**.
- **Stop → paper-only path:** any tier fails its gate; budget or date exhausted without a pass;
  the oracle (B1) fails. No G6 / 25-game run / kernel rebuild until the bar is passed and the
  user approves separately.

### A4. Risk to the paper, in hours

- **Sweep lanes still need** (40 questions/window; tr87 B k8 at 74–176 s/q; C evals ~13 s/q;
  tu93 training ~6 h/epoch under sharing): tu93 ≈ 6–8 h (r2 e4–e6); tr87 ≈ 65–70 h (B k8 r2
  ~3 h, B k32 ×12 windows ~40 h, C ×3 ~24 h); sk48 arm C ≈ 24 h; bp35 rerun ≈ 40 h.
  **≈ 140 GPU-h ≈ 6 GPU-days sequential, ~4 days with two lanes** → finish ≈ 5–6 Sep if the
  GPU is otherwise idle.
- **This iteration consumes** ≤ 6 GPU-h + ~2 days of build/analysis; it delays the lanes by the
  paused hours only (≤ 4 h).
- **Paper-only pivot:** with the sweep table done (~6 Sep) a complete draft needs ~40 h of
  writing/figures → first complete draft ≈ 10 Sep if pivoting now, ≈ 13 Sep if pivoting on 2 Sep.
  Deadline 9 Nov: the latest pivot date that still yields a complete draft with two review rounds
  is ≈ **20 Oct**; every week after mid-September spends the review buffer and the "earlier
  submission wins ties" advantage, not the deadline.

---

## Part B — the ladder (design only)

### B1. Oracle ceiling test — the gate on everything else

**Game: ar25.** Player detection by movement already works (F30); the target is the dotted white
L that `regions.py` was built to detect; the win predicate is exactly known (every outline cell
covered by the piece); keys move the piece 1 cell per press, so the heuristic's step vectors are
exact — no LoRA needed for the planner; level 1 has been completed by agents (level 2 reachable
inside 1000 actions); level 2 is 50 human actions. Runner-up tu93 (perfect dynamics, 16-action
level 2) — not first because its mechanics (rotation + two-phase animation) have never been
finished even at level 1 and would confound the oracle with a mechanics failure.

**"Hardcoded goal" concretely** = a Python predicate over our perceived objects plus the pairing,
injected as the planner's objective: `player` = mover signature (grey, size bucket); `target` =
outline region (white, `find_regions`); `goal(objs)` = fraction of target cells covered by the
player mask; `done` = 1.0; obstacles = all other objects (yellow L included); actions = 4 keys,
BFS on 1-cell steps (`plan_first_action`, mode overlap); RESET when the counter object's length
< 5. No LM, no learning, no goal search. Two rungs, in order:
- **O1 (upper bound):** same predicate; the planner simulates with a private clone of the game
  engine (offline; admissible for the oracle only). Tests goal schema + planner + action interface.
- **O2 (our ceiling):** same predicate; the planner simulates with our heuristic/LoRA dynamics.

**Wall-clock:** instrumentation 2–3 h (predicate + injection hook + counter detection); runs
3 seeds × ≤295 s for O1 and O2 ≈ 30 min; O2 needs the GPU only if the LoRA is used — for ar25 keys
it is not — **≈ 0–15 GPU-min**. Half a day total.

**A negative result means, plainly:** if O1 fails (goal handed over, perfect simulator, and our
planner/action interface cannot finish ar25 level 2 in 3 seeds), the goal is not the bottleneck;
what we do with a goal is — and every mechanism in A2 is a goal-acquisition mechanism. **The
direction is dead; say so, propose no variant.** If O1 passes and O2 fails, the missing piece is
planning fidelity of the learned dynamics — also not goal acquisition, also dead for this direction
(it is the prediction-shaped work the user ruled out). Only O1 ∧ O2 pass buys the next tier.

### B2. Log-replay tier per mechanism

Artifacts: `results/screen/probes_{ar25,bp35,cd82,cn04,dc22,g50t,ka59,ls20,m0r0,re86,s5i5,sc25,
sk48,sp80,tr87,tu93,wa30}_s{1,2,3,2r,3r}_n4000.json` and `_n400.json` (440 steps) for ft09, lf52,
lp85, r11l, sb26, su15, tn36, vc33; fields per point: `grid`, `executed`, `term`,
`actual_changed`, `levels_delta`, `reset`. Plus `results/goal_probe/{r11l,vc33}/` pre-completion
PNGs and `trace_r11l.json`.

- **M1 (coverage predicates): replayable, weakly.** Evaluate the predicate space on the board
  *before* the completing action (the completed board is never recorded — the next frame is the
  new level; flagged). Positive events: cd82 ×2, sp80 ×6 (recordings) + r11l, vc33 (probe dumps)
  + ar25's known predicate. Five games. **Rank 1.**
- **M3 (lock events): replayable for its passive half** (lock detection before the 8 level-ups and
  before the ~2,500 GAME_OVERs — what precedes a loss is also informative); the active half
  (probe → reset) cannot be replayed. **Rank 2.**
- **M2 (reward ranking): not meaningfully replayable — logs insufficient.** 8 positives on 2 games;
  the 6 level-able games have only 440-step recordings with zero level-ups. Scorable only on its
  own pilot play. **Rank last.**
- Insufficient for everything: play runs wrote no per-step logs; `available_actions` is not in the
  recordings; the agent's in-episode transitions do not mark reset frames.

### B3. Escalation ladder (numbers PROPOSED — awaiting confirmation)

| tier | what runs | cost | tells us / cannot tell us | pass condition to buy the next tier |
|---|---|---|---|---|
| **T0 offline replay** | M1 predicate space + M3 lock detection over recordings and probe dumps; reset-frame audit of the agent's transitions | 0 GPU-min, ~½ day CPU | whether the goal signal is *expressible* in our object vocabulary; not whether it is acquirable in 295 s | a predicate one action from satisfied at the level-up board on **≥3 of 5** games (cd82, sp80, r11l, vc33, ar25) and unsatisfied on **≥95%** of other frames |
| **T1 oracle ceiling** | ar25 O1 then O2, 3 seeds | ≤15 GPU-min, ½ day | whether a *given* goal wins level 2 with our planner/dynamics; nothing about acquisition | level 2 on ar25 in **≥2 of 3** seeds for O1 **and** O2 |
| **T2 single-game pilot** | M1 (and M3 if T0 passes for it) acquiring the goal itself on ar25, 2 seeds, full loop with the LoRA on | ≤1 GPU-h | whether acquisition works in-episode on one game; not whether it transfers | level 2 in **≥1 of 2** seeds **and** the acquired predicate is identical to the oracle's |
| **T3 multi-game** | 7 games × 3 seeds; control rerun on the same seeds | ≤3 GPU-h (lanes paused ~2 h) | the pre-registered rule | **A3 bar** |
| (G6 / 25 games / kernel) | — | — | — | separate approval after T3 |

Total ≈ 4.5 GPU-h nominal, cap 6.

### B4. Confounds — what a positive at each cheap tier would NOT establish

- **T0:** that the predicate is learnable in-episode; that it transfers to level 2 (recorded
  level-ups are level-1 events; level 2 has a new layout — class-level predicates transfer,
  position-level ones do not; T0 scores class-level predicates only); reset frames are "clean"
  layouts and can look like progress — exclude reset transitions before scoring; n=5 games, one
  game can carry the count.
- **T1:** passing with the heuristic planner says nothing about the LoRA; it establishes goal
  schema + planner, not the learned model — on ar25 O2 ≈ O1 because key vectors are exact; the
  LoRA's planning fidelity stays untested until a click game. Leakage: the oracle predicate was
  read from the source and must not inform T2's hypothesis space beyond the *schema* (conjunctive
  coverage with colour/shape pairing); sources read for the predicate: ar25, lp85, vc33, tu93,
  r11l. The hidden games are different anyway; stated for honesty.
- **T2:** level 2 by blind play — human level 2 is 50 actions on ar25 so random completion is
  unlikely, but level-1 luck plus one lucky sequence is possible in 1000 actions; hence the
  predicate-identity check and the ≤3× human-actions bound. Two seeds is a smoke test; it buys T3,
  nothing else.
- **T3:** the deploy-gate flip-flop on ar25 (DEPLOY/REJECT between runs at DEV_N=24) shows seed
  variance is large; worst-of-3 on the *same seeds* for agent and control is the minimum; a pass
  on one game of seven is consistent with one game being easy for this schema — that is the honest
  scope of a pass, and the paper would say so.

Where the logs are insufficient and a tier depends on it: M2 at T0 (8 positives);
completed-level boards (never recorded); per-step play logs (none); reset marking in the agent
(absent). T0 as proposed depends on none of these except the completed-board caveat, handled by
the "one action from satisfied" test.

---

**Next action (after the user confirms or amends A3 and the B3 numbers):** T0, CPU only.
