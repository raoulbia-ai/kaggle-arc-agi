# Response to the 2026-08-23 memo — pre-build answers and locks

*2026-08-24. The memo recommended one bounded iteration (options B + C). The user accepted the
diagnosis of faults 1 and 2, set a five-working-day budget with a pre-registered stop rule, and
asked four questions before any code is written. This document is the answer, recorded so the
locks cannot drift once numbers start arriving.*

## The commission (verbatim bars, checkable, no adjectives)

- **Ids:** across playthroughs 1 and 2 of all four real games, the same physical object gets the
  same id ≥ 95% of the time, measured by a script committed before the model is touched.
- **Exploration:** on each real game, < 10% of cross-playthrough test transitions contain an
  (object, action, event) triple unseen in training. Reported per game.
- **Residual target:** input = heuristic's proposed move + frame; output = the correction only.
  One full example per game.
- **Evidence:** arm C's worst of 3 repeats beats the ten-line heuristic on ≥ 2 real games,
  cross-playthrough, frozen seeds, the memo's F1.
- **Stop rule (do not reinterpret):** with ids and exploration both passing, if the trained arm's
  worst repeat does not beat the heuristic on ≥ 2 real games cross-playthrough, write up option A
  and stop. Also stop if fixing ids or exploration costs more than two days.
- **Reporting:** each iteration opens with pass/fail and the number for each of the four checks.
  No changes to figures, seeds, game ids, or the F1 definition.

---

## 1. Blind-spot pass — the three things most likely to sink the week

**(a) The games have levels, and a seeking policy will cross them.** ARC games change layout on
level completion and reset on game-over. A policy that actively pokes things hits both more often
than random play — and a layout change is exactly what broke sp80's ids. "Same physical object
across playthroughs" only has meaning *within a level*, and two playthroughs may end in different
levels. **The id check and the cross-playthrough test are defined per level** (test window matched
to the level reached in training), or the 95% bar is unreachable for reasons unrelated to the method.

**(b) The novelty metric can be gamed, or unpassable by definition.** The triple depends on the
id scheme and on action naming. m0r0's actions include `click@24,61`, `click@0,34`, … — every
click is a unique action, so every click transition is "novel" forever; coarse ids make
everything look seen. **The triple is fixed before the policy is built:** appearance-based id,
action *family* (`click`, not `click@x,y`), event kind. Events driven by hidden state (timers,
counters) stay novel regardless of exploration; the residual novelty at 4,000 steps is reported
so "cannot be covered" is visible as a number rather than blamed on the policy.

**(c) The residual target brings the collapse back under a new name.** If the heuristic is right
~70% of the time, "no correction" is the majority class and a model that always agrees scores
~0.7 — the always-"none" failure, now called "trusts the heuristic". Scores are therefore also
reported on residual-nonzero cases (protocol 3a, again). And the residual is only *learnable*
where the heuristic's mistakes are systematic (blocked moves, pushes, conditionals). Where they are
appear / vanish / shape events — which dominate ar25's and m0r0's shape lines — the residual is as
hard as the original target and the week's gain comes from ids and exploration alone.

## 2. Residual formulations

| formulation | can express | cannot express |
|---|---|---|
| **A. Override lines** — only the transaction lines that differ from the proposal | everything: new objects, shape changes, any vector | nothing — but long outputs on big errors; "no correction" majority-class risk |
| **B. Per-object verdict** — for each proposed mover: `ok` / `stop` / `->(dx,dy)` | blocking, pushes, wrong vectors; one token per object | objects the heuristic did not propose; appear / vanish / shape |
| **C. Delta-vector regression** — true `(dx,dy)` per proposed mover | magnitude and direction errors; exact scoring | anything that is not a move of a proposed object |
| D. Blocking mask — which proposed movers do not move | blocking only | everything else |

**Recommendation: B with an escape hatch** — per-object tags for the common cases plus an optional
trailing override line (`+ J = …`) so nothing is inexpressible. It matches what the toys proved
learnable (stop / push / conditional), keeps answers to a few tokens, and makes the collapse
visible as a per-object `ok` rate.

**Where this is most likely wrong:** if the heuristic's errors on real games are mostly appear /
vanish / shape rather than wrong-or-blocked moves, B's tags carry no signal and A is the only
honest option — at which point the residual idea buys little beyond shorter prompts. **Day-1
measurement, before committing to B:** the heuristic's error mix per game.

## 3. Fault 4 (dev/test mismatch) — checked, not reasoned

Per game: share of dev-window vs test-window transitions containing a triple unseen in training,
share of moving objects whose id never moved in training, and the C r0 dev→test F1 from the
evidence runs.

| game | novel % dev / test | mover-id unseen % dev / test | dev F1 → test F1 | explained by |
|---|---|---|---|---|
| ar25 | 25 / 30 | 0 / 0 | 0.934 → 0.938 | no gap |
| sp80 | 32 / 45 | 10 / 39 | 0.867 → 0.250 | fault 1 (ids) |
| re86 | 78 / 100 | 23 / 27 | 0.520 → 0.349 | faults 1 + 2 |
| m0r0 | 38 / 30 | 0 / 0 | 0.867 → 0.583 | **neither** |
| toy4 (stratified) | 0 / 0 | — | no gap | — |

**Verdict:** artefact of faults 1–2 on sp80 and re86; **real and separate on m0r0**. Its dev window
is 73% "nothing happens" (29/40); a model that always answers "none" scores 0.725 on it — which is
exactly epoch 1's dev F1 (0.72). Test is 43% "none", and its moves arrive as mirrored pairs
(`C` and `D` move together) that the model answers "none" to. Dev selection is rewarding the
collapse. Cause: **dev-selection bias from an unstratified dev window**, a cousin of fault 2
(random play produces no-op streaks). Fix: sample dev from training stratified by event kind —
applied uniformly before any run.

## 4. Locks (bar-lowering moves closed before the first run)

1. **Dev selection:** dev = 40 training transitions sampled stratified by event kind; selection
   metric F1(all) on that dev; fixed before the first run, never changed.
2. **In-context strength:** best over K ∈ {8, 32} and over 3 shot sets — whichever is best for the
   prompt. That number is the bar for "beats in-context".
3. **The bar is the heuristic the model is given.** If the model receives the proposal as input,
   the floor is that same heuristic on the same cells — or the strongest floor across
   connectivities, whichever is higher.
4. **Frozen seeds 2 and 3, each once; the criterion must hold on both.**
5. **One exploration policy, fixed before any recording; all playthroughs — training and test —
   recorded with it**, seeds differing. Otherwise "novelty" compares a curious recorder against a
   random one and proves nothing.
6. **Recipe frozen:** Qwen2.5-3B, batch 1, lr 1e-4 linear decay, 6 epochs, eval every epoch,
   worst of 3 repeats. No learning-rate sweeps.
7. **Games:** ar25, m0r0, sp80, re86. No substitutions; no dropping a game after seeing its number.
8. **F1 on all test transitions**, cell-level via rendering, unchanged from the memo.
9. **Added, the opposite of bar-lowering:** the id check and the novelty check are defined
   *per level*, or they are meaningless on games where the playthroughs diverge.

## Status
Awaiting the user's reply on the formulation (§2) and the locks (§4). On reply: write the four
checks as a SKILL.md so every iteration re-runs them unchanged, then run the loop
build → four checks → largest gap → close → repeat, until all four pass, the stop rule fires, or
the five days are spent.

## Amendment 2026-08-25 — iteration 2b, selection only (pre-registered before its numbers)
Iteration 2 balanced dev on residual-nonzero. On m0r0 all 20 nonzero dev cases were `stop`
corrections while the test windows are 1–4 `stop` and 5–14 `override`; dev rewarded the epochs
that corrected nothing (dev 0.775 collapsed vs 0.70 correcting; test 0.633 vs 0.95–0.98).
**2b:** dev drawn from the same never-trained pool, round-robin across correction types
(zero / stop / vector / override, half zero); selection metric unchanged (F1 on dev, best epoch
per repeat); **no retraining** — the saved iteration-2 adapters are re-scored on the new dev and
the per-epoch test scores already stored are read off. Applied to all four games identically.
Both selections (2 and 2b) are reported side by side; the user authorised the adjustment on the
principle that the rules serve the decision, not the reverse.
