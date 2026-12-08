# Endgame plan — fixed work first, open-ended work capped

*2026-08-24. Supersedes the phase ordering of the 2026-08-25 phase plan where they differ.
Context: F28 answered the core question (4/4 on seeking windows under one selection rule).
Everything remaining is scale-up and the entry. Total budget to full stop: ~1 week of runs.*

## Principle
The science could stop today. What remains is (a) breadth that makes the claim
un-cherry-pickable, (b) a competition entry, (c) the paper. Only (b) is open-ended,
so it is the only part with a hard cap.

## Order and budgets

| # | work | budget | done when |
|---|---|---|---|
| 1 | **play_v2 verdict** (running) | today | G6 re-checked: time clause on all 25 games, lp85 regression named |
| 2 | **Step 3 breadth**: it3 protocol (dev-before-train, type-balanced) on all 17 certified games, frozen seeds 2 & 3, both window types, worst-of-3, adapters + all rows saved | ~2 days GPU + 1 day checks | gate G4 table committed; F29 |
| 3 | **Agent tuning — CAPPED**: at most two iterations against G6 (candidate fixes: lp85 regression, objective/lookahead). No new iteration after the second regardless of outcome | ≤2 days | G6 met or the cap hits; freeze the agent either way |
| 4 | **Packaging (2e)**: own Qwen2.5-3B Kaggle dataset (Apache-2.0, 5.8 GB), wheels, notebook, offline smoke run | 1 day | notebook runs locally with internet off |
| 5 | **Paper**: from committed tables only; claim as in F28; random-play narrowing in the first line; retractions kept | last | draft for user review |

Submission to Kaggle only on explicit user approval (LOOP_GOAL.md) — packaging ≠ submitting.

## The cap, stated so it binds
Agent tuning stops after two iterations because its value is uncertain and its cost is
unbounded — the same reasoning as every stop rule in this project. If iteration 2 fails G6,
the entry ships with the best agent so far and the paper reports G6 honestly.

## While the 17-game sweep runs
Paper skeleton (sections, table stubs, the locked claim) — CPU-only work, no conflict.
