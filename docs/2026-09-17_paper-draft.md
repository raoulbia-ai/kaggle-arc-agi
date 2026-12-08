<!-- NOT PART OF THE PAPER — checklist for the owner. Delete before pasting into Kaggle.
DRAFT for review. Nothing is submitted or made public without your explicit approval.
Track: https://www.kaggle.com/competitions/arc-prize-2026-paper-track  (one Writeup per team; deadline 2026-11-09 23:59 UTC; earlier entry wins ties)
Hard requirements: <= 1,500 words · cover image in the Media Gallery · a PUBLIC notebook attached · our Kaggle submission ID · sections: abstract / introduction / prior work / approach / results / conclusion · winners license their work CC-BY 4.0.
Decisions made by the owner on 2026-09-17:
 1. Story: THIS draft (the 12-17 Sep work), as long as the story stays interesting. The older draft (docs/paper-draft.md) is not entered.
 2. Linked submission: 56241043 (score 2.93) = our own original work's best score. Its notebook
    (raoulbiagioni/taaf-duck-episode-ledger-on-flash-next) must be made public when the Writeup is submitted.
 3. Cover image: docs/paper/2026-09-17_cover.png — owner to look at it after copying it to the laptop.
 4. Author: Raoul Biagioni.
Still needed before submitting: owner reads the draft and says "submit"; cover image approved; notebook made public.
Word count of the paper body below: see the end of this file.
-->

# What Should a Game-Playing LLM Forget When It Dies?

**Author:** Raoul Biagioni

**Subtitle:** A pre-registered negative result on agent memory in ARC-AGI-3, the mechanism behind it, and a measured
bottleneck that costs a top public harness 40% of its turns

## Abstract

We build on the strongest public ARC-AGI-3 system: Tufa Labs' Duck harness served with keithtyser's
Qwen3.8-Flash-Next recipe. Duck lets the model keep notes (a world model, a goal, a plan) and **deletes all of them
every time the agent dies**. We asked whether that deletion wastes knowledge. It does not: keeping the notes lowered
the hidden score from 3.37 (unmodified, single run) to 2.60, 2.93 and 2.89. Using an exact local replica of the model
we show why: the retained notes include the plan that just failed, and the agent re-executes it. Repeat deaths rise
from a third to four in five. A selective policy (keep knowledge, drop the plan) removes this locally but does not
replicate on Kaggle's public games. Separately, we measure that the serving setup decodes about 3 of 25 games at a
time; reproducing that squeeze locally costs 43% of turns and 7 of 18 levels. Every prediction was written before its
result. We report no score gain; we report what is true.

## 1. Introduction

ARC-AGI-3 tests whether an agent can learn an unfamiliar interactive game with no instructions, inside a fixed time
budget. Skill is acquired during play, so what the agent remembers, and what it discards, is central.

The best public systems are LLM harnesses: a loop that shows the model the grid, lets it run Python against the game
state, and carries a short conversation forward. Duck adds a model-written notebook that survives when old turns are
evicted. One design choice caught our attention. On every GAME_OVER the harness clears that notebook completely. In our
transcripts, 11 of 11 deaths destroyed notes that were still valid. It looked like an obvious inefficiency, and fixing
it became our contribution.

It was the wrong fix, and finding out why is the substance of this paper.

## 2. Prior work

**Duck (Tufa Labs, 2026)** won the first ARC-AGI-3 milestone with a minimal coding harness: game state as Python
variables, oldest messages evicted, grid shown as text and image. Its authors name context management as the main
open problem. **keithtyser's public notebook** serves Qwen3.8-Flash-Next (a sparse 6B-active multimodal model) in
4-bit form with speculative decoding inside Kaggle's single GPU. We use both unchanged as our base and credit them
in every submission.

**Reflexion (Shinn et al., 2023)** shows that verbal notes written after a failure improve an agent's next attempt.
**ArcMemo (Ho et al., 2025)** shows lifelong concept memory helps on static ARC tasks. Both argue that memory helps.
Our result is the complementary caution: in a time-budgeted interactive loop, *what is carried across a failure*
matters more than *whether* something is carried, because a stored plan acts as an instruction. We are not aware of
a controlled measurement of this in ARC-AGI-3, nor of a published account of where a public harness's wall-clock goes.

## 3. Approach

**Three memory policies**, each a few lines in one harness file, game-agnostic:

| policy | on death |
|---|---|
| Stock (Duck) | delete world model, goal, action notes, plan |
| Keep-all (ours, submitted) | delete nothing; optionally add a harness-written logbook of deaths and successes |
| Selective (ours) | keep world model, goal, action notes; delete plan and open questions; record "this plan failed" |

**Method.**
1. *Predictions first.* Before each run we froze a file stating the expected transcript-level effect and the pass
   mark for submission. Two submissions were withheld because a pass mark was missed.
2. *A declared control.* We submitted the unmodified public system once, labelled as not our work and never to be
   selected, to obtain a single-run baseline. Leaderboard entries are team bests over many tries and cannot serve.
3. *Ablation on the hidden set.* Keep-all with the logbook, keep-all without it, and the control.
4. *An exact local replica.* The 4-bit checkpoint does not fit a 128 GB desktop beside a working cache. Following
   recent community recipes (blazux and others) we leave the model's 48 GB lookup table on disk and map it in. The
   same weights then run locally, with vision, at roughly a third of Kaggle's speed.
5. *Measure where the event lives.* Twenty-five games at home produced six deaths in total. Ten games chosen for
   being deadly on Kaggle, with token budgets matched to Kaggle's, produced 9 to 43 per run.

**Measures:** deaths per game; share of deaths whose fatal action is re-executed in the very next action sequence;
share of deaths after which model-written notes survive.

## 4. Results

**Hidden set (Kaggle leaderboard, one run each).**

| system | score |
|---|---|
| Unmodified Duck + Qwen3.8-Flash-Next (declared control) | 3.37 |
| Keep-all + logbook (ours), run 1 / identical run 2 | 2.60 / 2.93 |
| Keep-all only (ours) — predicted "≤ 2.9" beforehand | 2.89 |

Identical code differs by 0.33 between runs, so one score is good to about ±0.3. The three keep-all runs sit about 0.55
below the control; the logbook adds nothing either way. The public bests for the same base (4.17, 4.33) are best-of-many.

**Public games, Kaggle.** Eight runs of near-identical systems cleared between 26 and 40 levels. The public set cannot
rank these variants.

**Mechanism (local replica, 10 deadly public games, 5 h per run).**

| policy | deaths / game | fatal action repeated at once | notes survive death | levels |
|---|---|---|---|---|
| Stock | 0.9 | 56% | 0 of 6 | 18 |
| Selective | 1.0 | 10% | 6 of 6 | 17 |
| Keep-all | 4.3 | 88% | 40 of 40 | 15 |

Under keep-all, 35 of 43 deaths were exact repeats, typically one prompt apart.

**Selective does not replicate on Kaggle's public games.** Two runs: repeat rates 33% and 44% against the control's
36%; the second died 1.64 times per game, 18 times in one game. Both missed their pass marks and were not submitted.
Selective reliably preserves notes; its benefit is unproven.

**Where the time goes.** In Kaggle's server log of the control run (792 samples), a mean of 3.1 games were decoding
and 21.6 waiting with their clocks running; about 14 prompt tokens were re-read per generated token. Restricting our
local server to the same cache size reproduced the queue (3.2 decoding), and the same agent on the same games fell
from 1,078 to 610 turns and from 18 to 11 levels. Halving the conversation window barely relieved it in a partial run.

## 5. Why it works this way

The notebook holds two kinds of text. A world model is a *description*: it stays true after a death. A plan is an
*instruction*: after a death it is exactly the instruction that was just shown to fail, yet it is also the most
recent and most specific text the model sees. Keep-all therefore turns memory into a loop. Stock Duck's blunt wipe
works not because forgetting knowledge is good but because it also forgets the instruction; it is forced exploration
paid for with re-learning. This suggests a rule for agent memory generally: **persist descriptions, expire
instructions on failure.** The second finding is simpler. Levels follow turns, and in this setup most turns are lost
to queueing, not to thinking.

## 6. Conclusion

We set out to improve a strong public agent's memory and made it worse. Pre-registration, a declared control and an
exact local replica turned that into a complete account: retained plans cause repeat deaths (4.3 versus 0.9 per game),
which cost about half a point on the hidden set. A selective policy fixes the behaviour locally but not yet on Kaggle,
and we did not submit it. The largest measured effect we found is outside the agent's reasoning: a serving queue that
discards 43% of turns.

**Limitations.** Single hidden samples; small local counts; one model; no score gain. **For others:** compare against
one honest run of the base, never the leaderboard; do not trust the public games to rank small changes; test on the
games where the behaviour you care about actually occurs; and look at the queue before the prompt.

**Credits.** Tufa Labs (Duck harness); keithtyser (serving recipe); blazux and contributors (single-machine recipe).
Code and frozen prediction files are in the attached notebook and repository.

<!-- word count of the paper body (tables included): about 1362 — limit 1,500 -->
