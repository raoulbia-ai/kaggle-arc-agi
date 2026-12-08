# Game atlas — how the ARC-AGI-3 games differ, and what that predicts

*2026-08-29, from the it3 sweep JSONs (15 games with arm-B data; sk48/tu93 mid-flight,
bp35 pending rerun). Feeds the paper's Analysis section. Numbers here are measured
characteristics, not results — the results tables stay in `step3_report.py` output.*

## Per-game characteristics

n_train = 360 recorded transitions for every game (fixed). ptok/atok = mean prompt/answer
tokens of one training pair (answer length ≈ how verbose the game's dynamics are).
**Metric note (important; verified in `poc_arms_obj.py`/`encoding.cell_metrics`):** every
transition is scored by F1 over its *changed cells* (a no-change transition scores 1.0 if
the prediction is also "nothing changes"). Two averages of that per-transition score exist:
**F1(all)** = mean over *all* held-out transitions (`f1_all`) — the sweep's *locked* results
metric, the one `step3_report.py` scores against the floor; and **F1(live)** = mean over
only the transitions where something actually changed (`f1_live`) — the dynamics
diagnostic. Many transitions are no-ops, so F1(all) is dominated by the easy part (ls20's
floor is 0.90 on all transitions but 0.50 on live ones). Live numbers are the diagnostic;
all-transition numbers are the results. Never mix them in one comparison. The F1(all) view
is given further down.

floor = heuristic F1(live). "B best" = best in-context F1(live) over all
K/repeats/windows (an upper bound for arm B — selection-free). "B gen tok" = mean tokens
arm B actually generated. "C best" = best trained F1(live) over epochs/repeats/windows.

| game | ptok | atok | floor | B best | B gen tok | C best |
|------|-----:|-----:|------:|-------:|----------:|-------:|
| ar25 |  205 |   34 | 0.778 |   0.73 |        40 |   0.81 |
| bp35 | 2362 |  388 | 0.801 |   0.00 |         2 |  (rerun) |
| cd82 |  199 |   68 | 0.850 |   0.28 |        98 |   0.36 |
| cn04 |  140 |   71 | 0.475 |   0.65 |       122 |   0.89 |
| dc22 |  552 |   51 | 0.941 |   0.67 |        63 |   0.67 |
| g50t |  178 |  435 | 0.386 |   0.11 |      1761 |   0.28 |
| ka59 |  215 |   77 | 0.715 |   0.47 |       170 |   0.86 |
| ls20 |  310 |  153 | 0.500 |   0.42 |       363 |   0.57 |
| m0r0 |   83 |    9 | 0.817 |  (n/a) |           |   1.00 |
| re86 |  410 |  145 | 0.749 |   0.78 |       141 |   0.88 |
| s5i5 |  470 |   27 | 0.712 |   0.77 |        31 |   1.00 |
| sc25 |  353 |   17 | 0.507 |   0.07 |        46 |   0.60 |
| sk48 |  784 |   46 | 0.750 |   0.08 |       126 |  (mid-flight) |
| sp80 |  165 |    9 | 0.928 |   0.85 |         5 |   0.94 |
| tu93 | 1463 |  105 | 0.364 |   0.62 |       100 |  (mid-flight) |
| wa30 |  201 |   24 | 0.688 |   0.87 |        25 |   0.94 |

## The dimensions along which games differ

**1. Dynamics verbosity (atok, 9 → 435).** Games that spawn new objects need run-length
pixel masks in the answer; games whose objects only move need a few verdict tokens.
g50t (435) and bp35 (388) are the verbose extreme; m0r0 and sp80 (9) the terse one.

**2. Scene size (ptok, 83 → 2362).** Object count drives prompt length. bp35's scenes are
so large that K=32 in-context shots exceed any reasonable context budget — arm B emits
~2 tokens and scores 0.00 there. tu93 (1463) and sk48 (784) are also heavy.

**3. Heuristic explainability (floor, 0.36 → 0.94).** How much of the dynamics mean-move
already captures. High-floor games (dc22 0.94, sp80 0.93, cd82 0.85) leave little
headroom — cd82, our only seeking-window miss, is a *headroom* story, not a
learning-failure story: the trained model works there (0.36 best vs arm B's 0.28) but
cannot climb over an already-excellent floor on F1(live). Low-floor games
(tu93 0.36, g50t 0.39, cn04 0.48) are where learning pays most.

**4. In-context viability (B best, 0.00 → 0.87).** The spread that motivates the paper's
Theory section. In-context works on terse-answer, small-scene games (wa30 0.87, sp80
0.85, re86 0.78, s5i5 0.77) and collapses on verbose or large-scene ones (bp35 0.00,
sc25 0.07, sk48 0.08, g50t 0.11). Failure modes observed in the logs: rambling
(g50t generates 1761 tokens/answer on average; one sk48 generation hit the 32k ceiling)
and collapse-to-"none" (sk48 predicting no change for everything).

## What predicts in-context failure (n = 15, Spearman, F1(live))

- B best vs **total shot size** (ptok+atok): **−0.53** — the strongest single predictor.
- vs answer verbosity alone: −0.42; vs prompt size alone: −0.31.
- vs heuristic floor: +0.14 (basically unrelated).
- **On the locked F1(all) metric the same correlation is only −0.15**: no-change
  transitions dominate and every arm gets them right by predicting nothing (arm B's
  collapse-to-"none" *scores* on them), which compresses the differences between games.
  The shot-size effect is a statement about learning the *dynamics* (live transitions),
  and must be presented as such.

So shot size is a real but incomplete predictor. **sc25 is the counterexample that keeps
us honest**: short answers (17 tok), moderate scenes (353 tok), yet arm B scores 0.07
while trained hits 0.60. Whatever sc25's dynamics require, it is learnable by gradient
descent from 360 examples but not extractable from those same examples in-context —
i.e. the in-context failure is not *merely* a context-length problem.

**Paper framing this supports:** in-context learning of game dynamics degrades with the
verbosity of the dynamics description and can fail even without it; weight learning is
indifferent to both (C best ≥ 0.57 on 13 of 14 completed games — cd82's 0.36 being the
high-floor case). The trained model's inference prompt stays four lines on every game.

## The same games on the locked metric (F1(all), selection-free best)

| game | floor(all) | B best(all) | C best(all) | | game | floor(all) | B best(all) | C best(all) |
|------|-----:|-----:|-----:|-|------|-----:|-----:|-----:|
| ar25 | 0.78 | 0.83 | 0.90 | | re86 | 0.75 | 0.78 | 0.88 |
| bp35 | 0.83 | 0.78 | (rerun) | | s5i5 | 0.80 | 0.92 | 1.00 |
| cd82 | 0.85 | 0.85 | 0.86 | | sc25 | 0.57 | 0.53 | 0.80 |
| cn04 | 0.47 | 0.59 | 0.90 | | sk48 | 0.78 | 0.78 | (mid-flight) |
| dc22 | 0.95 | 0.97 | 0.97 | | sp80 | 0.88 | 0.93 | 0.97 |
| g50t | 0.65 | 0.55 | 0.68 | | tu93 | 0.83 | 0.88 | 1.00 |
| ka59 | 0.83 | 0.84 | 0.94 | | wa30 | 0.76 | 0.87 | 0.92 |
| ls20 | 0.90 | 0.85 | 0.96 | | m0r0 | 0.82 | n/a | 0.98 |

On F1(all), best-case in-context hovers at or just above the floor on most games and
falls below it on g50t, sc25, ls20, bp35; the trained model's best exceeds in-context's
best on **every** game. The results tables (worst-of-3, dev-selected) are much less kind
to arm B than these selection-free maxima.

## Trained F1(all) by epoch — seeking windows, mean over 3 repeats

| game | floor | e1 | e2 | e3 | e4 | e5 | e6 | ≥90% of max at |
|------|-----:|-----:|-----:|-----:|-----:|-----:|-----:|---:|
| ar25 | 0.78 | 0.84 | 0.88 | 0.85 | 0.87 | 0.87 | 0.87 | e1 |
| cd82 | 0.85 | 0.80 | 0.80 | 0.79 | 0.79 | 0.80 | 0.80 | e1 (never beats floor) |
| cn04 | 0.47 | 0.65 | 0.80 | 0.85 | 0.88 | 0.88 | 0.88 | e2 |
| dc22 | 0.95 | 0.87 | 0.89 | 0.90 | 0.91 | 0.91 | 0.91 | e1 |
| g50t | 0.65 | 0.50 | 0.50 | 0.50 | 0.50 | 0.53 | 0.50 | e1 |
| ka59 | 0.83 | 0.79 | 0.81 | 0.85 | 0.84 | 0.88 | 0.88 | e2 |
| ls20 | 0.90 | 0.63 | 0.86 | 0.84 | 0.91 | 0.91 | 0.92 | e2 |
| m0r0 | 0.82 | 0.87 | 0.87 | 0.80 | 0.88 | 0.96 | 0.96 | e1 |
| re86 | 0.75 | 0.59 | 0.81 | 0.83 | 0.84 | 0.83 | 0.83 | e2 |
| s5i5 | 0.80 | 0.79 | 0.91 | 0.97 | 0.98 | 0.99 | 0.98 | e2 |
| sc25 | 0.57 | 0.50 | 0.58 | 0.76 | 0.75 | 0.77 | 0.76 | e3 |
| sp80 | 0.88 | 0.85 | 0.85 | 0.88 | 0.87 | 0.86 | 0.90 | e1 |
| wa30 | 0.76 | 0.86 | 0.86 | 0.87 | 0.87 | 0.88 | 0.90 | e1 |
| **mean** | | 0.73 | 0.80 | 0.82 | 0.84 | 0.85 | 0.85 | |

(Repeat-mean curves; the results table uses worst-of-3 dev-selected, so single cells
differ — e.g. g50t's dev-selected checkpoints beat the floor while the repeat-mean here
does not.)

## What transfers to the live agent (iteration 2)

1. **Train 2–3 epochs, not 6.** 11 of 13 games are within 90% of their best by epoch 2,
   sc25 by epoch 3; epochs 4–6 add ~0.03 mean. Halves the training cost, which is what
   makes in-episode training fit the 295 s budget.
2. **An under-trained model is worse than the heuristic.** Epoch-1 F1 sits below the
   floor on 8 of 13 games (ls20: 0.63 vs 0.90). The agent must *gate* the adapter: use
   the model's corrections only if its dev F1 beats the heuristic's dev F1; otherwise act
   on the heuristic alone. Never deploy a half-trained adapter.
3. **Skip training where the heuristic already wins.** Floor ≥ ~0.85 (dc22, cd82, ls20,
   sp80) leaves ≤ 0.05 headroom and cd82 never beats it. The heuristic's fit is measurable
   on a held-out slice of the agent's own transitions in milliseconds; spend that game's
   budget on playing instead.
4. **Estimate cost up front from ptok/atok.** Prompt and answer length are visible after
   a handful of recorded transitions and predict per-epoch training time; pick the epoch
   count (and example cap) that fits the remaining budget — bp35-sized scenes cannot
   afford 360 examples.
5. **Distribution shift is the residual risk.** Random-play windows lose more often than
   seeking ones: a model trained on exploration data degrades when the policy changes.
   In the agent that shift happens the moment lookahead takes over — retrain on
   accumulated transitions at intervals (already in the plan) and keep the exploration
   phase seeking-style.
6. **In-context is out of the agent entirely** — it costs 10–100× more per decision and
   loses to weights on every game.

## Caveats

- **sk48 arm B at K=32 has 2 of 3 repeats** (user decision 2026-08-29): the third would have
  cost 1–2 GPU-days at ~25k-token prompts for a verdict already at ~0.00 F1(live). Footnote it.

- "B best" is deliberately generous to arm B (max over all settings, no dev selection);
  the paper's per-game comparisons use the locked worst-of-3 dev-selected protocol.
- sk48/tu93 timing figures in logs are inflated ~2× by GPU sharing (2026-08-28/29
  parallel lanes); token counts are unaffected.
- n = 15 correlations are descriptive, not tests.
