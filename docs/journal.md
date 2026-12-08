# Project journal

Running diary of what we tried, what happened, and why the plan changed. Newest entry at the
bottom. Written so someone joining cold — or us in three weeks — can follow the reasoning
without reading 50 commits.

**Companions:** `findings.md` (numbered technical findings, F1–F15) ·
`PRD-v2_world-model-in-weights.md` (current plan) · `experiment-protocol.md` (how we run
experiments without fooling ourselves) · `positioning.md` (what we claim and why it matters).

---

## 2026-08-17 — getting off the ground

Set up the repository, got the official game engine running fully offline, and confirmed we can
play all 25 public games locally with no internet and no cost. Verified the scoring code and
found the official rules had changed (a per-level cap of 115%, not 100%) — the plan we started
from was out of date.

Scanned the field to check the research question was still open. Verdict at the time: the
question was open, but the *architecture* we planned was not novel. Repositioned the intended
contribution onto the measurement rather than the design. User approved.

## 2026-08-18 — a real submission, and the first cracks

Packaged and submitted a deliberately throwaway agent to Kaggle purely to prove the pipeline
worked end to end. **It scored 0.09.** Low, but real — the plumbing works, which was the point.

Then the science started going wrong, repeatedly and instructively:

- Claimed images were costing 62× more than text. **False** — measured 413 vs 429 tokens for the
  same payload. The real cause was the model being unloaded and reloaded between calls.
- Claimed the model was burning 1500 tokens per call unbudgeted. **False, retracted** — the log
  numbers were cumulative, and the slowdown was caused by my own diagnostics competing for the
  GPU.
- Claimed the hardware justified itself because all models had to be resident at once. **False,
  retracted** — the experiment only needs identical *questions*, which a recording provides.

Three wrong diagnoses in one day, all from estimating instead of measuring. Response was
structural: a mandatory cost check before any long run, token accounting per decision, and
tracking of unparseable outputs.

Moved from ollama to vLLM for batched sampling (3.2× faster) and enforced output format
(malformed answers 31 → 2). Assembled a same-family model ladder.

## 2026-08-19 (morning) — the hypothesis dies

Ran the ladder properly: four model sizes, three games, identical questions. Results:

- Self-disagreement did **not** fall steadily with model size — the trend I had reported the day
  before broke as soon as a bigger model was added. Retracted.
- Predictive skill did not rise with model size **at all**. Every rung scored ~zero.

Then the decisive check: is the question even answerable? A 20-line logistic regression on the
same information scored far better than any model. So the models were failing something
demonstrably doable — but worse, a screen of all 25 games showed **19 of them could not measure
the question at all**: either almost nothing ever changed, or a trivial baseline solved them.

**Every game we had spent ~9 GPU-hours measuring was unusable.** The screen that revealed this
costs under a minute of CPU and no GPU. That is the most expensive lesson of the project.

Also found the real reason everything was slow: our *output format*. Asking for pretty-printed
JSON per candidate cost 470 tokens per answer against a 500-token limit — so a fifth of all
answers were being silently cut off. Compact lists cost 61 tokens. **11× faster, and the
truncation disappeared.** The cost was never the model.

## 2026-08-19 (afternoon) — blank page, and a much better idea

Stopped everything and re-scanned the field properly. The picture had changed completely in the
five months since launch:

- **The public games are solved.** Best systems score 99–100%.
- **They cost real money** — 660 million words and $654 for one pass at 25 games.
- **And they are all ineligible for the Kaggle contest**, because the judging computer has no
  internet and they all call a paid model over the network. They sit on a different scoreboard.
  We had been comparing ourselves to a league we were never in.
- **Every one of them writes the game's rules as a small program** and re-reads it each move.

That is the fork. Offline, on one machine, you cannot re-read a program written by a frontier
model — but you *can* change the model itself. Nobody has tried that here. And it is how this
family of competitions has actually been won twice, both times by small models.

New plan approved: **learn the game's rules into the model's weights.** Old work fenced off
behind git tag `v1-disagreement-retired`, old planning documents marked superseded, new PRD
written spec-first with a deliberate kill switch.

## 2026-08-19 (evening) — first proof of concept

Built the encoding first and proved it exactly reversible across 11,856 frames. It immediately
caught a contaminant: a status counter in the frame border ticks independently of the game
board — on some games **98% of changes were just that counter**. A model trained on it would
have learned a counter and scored well for it. Excluding two rings fixed it. Usable games:
**17 of 25 for the new question, versus 6 for the old one.** Same games, same data — measurability
depends on the question you ask.

Then three proof-of-concept runs, each teaching something:

1. **Run 1** — trained model improved from 0.000 to 0.022. Looked like progress; wasn't. The
   untrained model had produced **zero parseable answers**, so the "gain" was mostly learning the
   output format. Fix: add a control arm that puts the same examples in the prompt.
2. **Run 2** — trained model scored 0.600 against an in-context arm's 0.075. Looked like a huge
   win; wasn't. It had learned to answer **"nothing happened" every single time**, which was right
   for 60% of cases. On the 16 cases that mattered it scored **0.000**. Fix: score only on cases
   where something actually changed, print the share of empty answers, and prefer games where
   nothing is ever silent.
3. **Run 3** (re86, where something changes every step, so collapse is impossible):

   | | score |
   |---|---|
   | trivial baseline | 0.1233 |
   | cold model | 0.0000 |
   | examples in the prompt | 0.0521 |
   | **trained into the weights** | **0.1302** |

**Where that leaves us:** training the rules in beat putting the same examples in the prompt by
2.5× — the comparison the whole paper rests on, pointing the right way. But it only *ties* a
five-line baseline, so it has not learned anything useful yet. Inspecting its answers shows a
partial grasp — right structure, right colours, right amount of change, drifting out of
alignment partway through — rather than guessing.

Reasons to think it is not the ceiling: the loss was still falling after only 3 epochs, and this
is the smallest model we have.

**Honest status: the machinery works, the science is unproven.**


## 2026-08-20 — the kill switch passes, and a lesson about single numbers

Ran the experiment the last entry ended on: train for 10 passes over the data
instead of 3, scoring along the way.

> **Corrected later the same day.** This entry celebrated a number produced by a broken
> decoder — see the 2026-08-20 (evening) entry. The honest result is a tie with the baseline.

**It works.** At 10 passes the trained model scores 0.2211 against a five-line
baseline's 0.1233 and the in-context arm's 0.0521 — 1.8x the trivial baseline,
4.2x the control. Three passes had merely tied. The loss was still falling at 10,
so a 20-pass run is going now to find where it tops out.

That is the first real evidence that the idea behind this whole pivot is sound:
the rules of the game can be put into the weights, and it beats putting the same
examples in the prompt.

**But the run nearly convinced me of the opposite, twice.** At 3 passes it scored
0.0004 with 97% of answers rejected. I looked at what it was producing: correct
format, but the same handful of canned answers regardless of the board, pointing
at the wrong part of the grid entirely. I wrote that up as a failure to
reproduce. Three passes later it had recovered completely.

Then the diagnostic meant to explain the collapse failed to explain anything —
because the two runs already disagreed after pass 1, before the thing I was
testing had even happened. Same seed, same data, same order. Training on this
machine simply is not repeatable, and the fixed seed I had added bought less
than I assumed.

So the same recipe, scored at the same point, has now produced 0.1302, 0.0004
and 0.1132. **The spread between runs is bigger than the effect we are chasing.**
That is the finding with the longest shelf life here: every future number needs a
curve across checkpoints and repeated runs, never one score at the end.

Also fixed a measuring fault it exposed: an answer cut off at the token budget
was scored as if it were gibberish. Now reported as a separate number rather than
folded into the headline, so earlier results stay comparable.

Still seed 1, the workbench. Nothing here is reportable yet — it chooses the
configuration. Seeds 2 and 3 remain untouched.


## 2026-08-20 (evening) — the win was a bug

The morning's result was wrong. Not "needs a caveat" — wrong.

The model had no way to stop talking. The decoder was never given a stop token, and
separately, the stop token we were *training* it to produce sat in the one layer our training
method deliberately leaves frozen. So it wrote a correct answer, kept writing past the end,
hit the length limit, and got cut mid-item — and our scorer throws away an entire answer for
one malformed item. That is the whole story of a week of "instability".

Two things I want to remember about how it was found.

**It was found by reading, not by measuring.** Every number involved looked plausible. I had
already written up the swings as a property of training, with a paragraph about fixed seeds
not being enough. What actually gave it away was printing a prediction next to its truth and
seeing them match character for character while scoring zero.

**And it was found because I was challenged.** I diagnosed the missing stop token and was
ready to ship a one-line fix. The question "have you cross checked with web search" turned up
the second half — the frozen output layer — without which the one-line fix would have
achieved nothing, and I would have burned four hours proving it.

With the decoder working, the trained model scores 0.1207 against a baseline of 0.1233. **It
ties. The kill switch is not passed.** And the arm it is supposed to beat — the same examples
in the prompt — has never been measured with a working decoder either, so the comparison the
whole paper rests on is currently unsupported rather than merely provisional.

Also measured today, and more consequential than it sounds: the competition allows **295
seconds per game**, and a single pass over the training data costs 380. The configuration that
looked like it worked costs 3,803. We are 12.9x over. Model size is now bounded by the clock
rather than by accuracy, and batching — which we have never once used — moved ahead of
everything else.

Two gates passed today (game certification, and the encoding), one gate quantified and failed
(the clock), and one gate that I wrongly announced as passed and had to take back.


## 2026-08-21 — we were asking the right question of the wrong model

Spent the day making the instrument honest, and it eventually told us something we could not
have guessed from the scores.

Built batched training and evaluation, and proved it changed nothing but speed: identical loss,
identical generated text, plus a deliberate negative control that fails on purpose so we know
the test can see the bug it exists for. Generation got 6.8x faster. Training got no faster at
all -- and my claim that it had was itself a measurement error in the cost check I had just
written to prevent measurement errors.

Then three repeats of the same recipe gave 0.1679, 0.0397, 0.0465. A four-fold spread between
runs differing only in a random seed. I blamed the adapter configuration, and found a real
defect: we were attaching a rank-32 adapter to layers 16 units wide -- not low-rank at all, an
unconstrained rewrite of the gates that control the model's memory. Fixed it. **The variance
did not change.** Right defect, wrong culprit.

So we went looking at the architecture itself, and there it was: **18 of the model's 24 layers
use linear attention**, which is documented to be weak at exact recall and copying. Our task is
almost nothing but exact recall -- read a grid, emit precise coordinates.

And the error signature had been telling us this since the very first run. The model always got
the shape right and the addresses wrong: right stripes, right colours, right *number* of changed
cells, but coordinates shifted by three. A consistent offset. For a week I read that as "hasn't
learned the rules yet". It reads much better as "cannot reliably recall which cell it is
looking at".

The distilled model the user asked for was tested properly and is worse and slower, and shares
the same architecture, so it inherits the same problem.

**What this does and does not mean.** Nothing measured was wrong. But "learning dynamics into
weights ties a trivial baseline" was measured on a model that may be structurally incapable of
the copying the task requires. That is a much smaller claim than the one I had been writing up.

Pivoting to a full-attention model of the same size. The pleasing part: the fast kernels for
the hybrid architecture are not even installed here, so full attention should be faster as well
as more accurate -- for once, not a trade-off.


## 2026-08-21 (later) — the review, and a third start

A full audit, done by re-deriving every claim from the data rather than from the story. Two
of this week's conclusions did not survive it.

The architecture theory was already dead: the full-attention model scored the same. But the
story I had replaced it with -- "the model learned the rules and just draws them in the wrong
place" -- turned out to be mostly an artefact of how I checked it. Allowing the prediction to
slide around until it fits, the score jumps to 0.81. Impressive, until you do the same thing
to the five-line baseline (0.67) or to a prediction matched against the *wrong question*
(0.48). This game's changes are all similar stripes; shape credit is nearly free.

What the audit did show is more useful. The failures are not uniformly imprecise -- they are
all-or-nothing. Most test cases score zero; a few score 0.5, 0.6, once 1.0. The model
memorised the configurations it happened to see, out of a 60x60 board it cannot hope to cover
with 359 examples. We asked one small model to see, reason and draw at once. Only the reasoning
needed learning.

So: third start. Perception by code, rendering by code, and the model asked only the small
question in the middle -- this object is here, this button was pressed, where is it now. And
this time a gate we skipped before: a toy game whose rules we wrote, so that "the method
failed" can be told apart from "the game is hard". One week to that decision.

Retired, tagged `v2-raw-delta-retired`. Twelve fair repeats across two architectures is a
fair test. Kept: everything that was honest about the instrument, which is most of what this
week actually built.


## 2026-08-22 — the kill switch passes

The toy games were built so that "the method failed" and "the game is hard" could be told
apart. They did their job twice over before they could do it once: the first recordings never
exercised their own rules (one push in 319 steps, no toggles at all), and the second revealed
that a constant learning rate with a single end checkpoint lands on either side of a collapse
by chance. Both were recorder and recipe faults, both found because the gate failed.

With coverage and the recipe fixed: **all three toy games pass.** Worst of three repeats
0.950 / 0.925 / 0.750 against floors of 0.700 / 0.633 / 0.467, and in-context with eight
worked examples cannot match any of them. Inside the competition's clock, unoptimised. A 3B
model learns written-down object dynamics from ~360 interactions into its weights. That is
the claim the whole project rests on, demonstrated where the rules are known.

re86 is not there yet -- 0.54 to 0.71 against a floor of 0.69 -- but that is five times what
the raw formulation ever managed, and the diagnosis is specific: its sprites fragment under
perception and the move vocabulary cannot compress the result. I also caught the harness
about to declare re86 passed against a floor that had weakened *because the representation
changed*. The bar is the strongest floor on the same cells, whichever representation produced
it. Written into the finding so the next person does not trip on it.


## 2026-08-23 — the evidence sprint, and an honest verdict

Four real games, three arms, in-context given 8 and 32 worked examples, every score against the
strongest model-free heuristic, and a second playthrough to separate a learned rule from a
memorised recording. The standard was written down before the first run.

Nothing passed it. Not one game.

But the reasons are specific, and that is the difference between a dead idea and an unfinished
instrument. On one game the thing that moves got a different letter after a layout change and
the model kept predicting the right move for the old letter. On another, two thirds of the
held-out transitions contained events random play had never produced, and both arms failed on
exactly those and nowhere else. On the third, the sprites fragment under our perception. These
are faults in how we describe the game to the model, and each has a fix I can name.

The uncomfortable headline is the other one: a ten-line heuristic beats both learned arms on
every real game. I think that is the most useful thing this week produced. It says the object
layer already captures most of what is predictable, and the model should be asked only for what
the heuristic gets wrong -- which, on the toy games, is precisely the thing it learned and the
prompt did not.

One more bounded week, with a stop rule I cannot argue my way around afterwards.


## 2026-08-25 — the bounded iteration reports

Stop rule: pass. Three of four real games -- ar25, sp80, re86 -- have the trained arm's worst
of three repeats beating the ten-line heuristic on both frozen playthroughs, with in-context
at eight and thirty-two examples reported beside it. m0r0 collapsed to agreeing with the
heuristic on every object it was asked about, and scores exactly the heuristic: the failure
mode I named before the run, on the one game where the heuristic was already strong.
Numbers in F26. Next iteration is the user's call.


## 2026-08-25 (later) — second iteration, and the question about the original test data

Re-ran the twelve training runs with a practice set that actually contains mistakes, saved
every model this time, and scored everything on the original random-play windows as well.

Three of four real games still beat the rule-of-thumb on the exploratory playthroughs. On the
random-play windows only one does, so the claim is narrowed, exactly as the rule written before
the run said it would be. m0r0 remains the failure -- and for a reason I could not have fixed
by balancing anything: the kind of correction its tests are full of never makes it into the
practice pool, so no practice set can see the model learn it. One repeat did learn it (0.96
against 0.84). The selection procedure, not the model, is what fails there.

The user's correction earlier today was the right one: the rules are there to stop me arguing
with numbers, not to stop a better selection procedure. Saved adapters made the better
procedure cost ten minutes instead of four hours.

---

## Recurring lesson

Nearly every error in this project produced a **confident, plausible, wrong number** rather than
a crash. Base rates, collapsed predictions, formatting mistaken for knowledge, tool settings
leaking into metrics, a counter in the border. None threw an error; all looked like success.

The only defence that has actually worked is making the failure visible in the instrument
itself — floors printed next to every score, collapse warnings, parse rates, settings recorded
in every result file — rather than relying on noticing. That, and screening before spending.

## 2026-08-24 (continued) — it3 lands 4/4; endgame plan; step 4 in parallel
- **F28 committed**: dev-before-train type-balanced selection applied to all four games —
  **4/4 beat the heuristic on both seeking windows** (was 3/4); random-play stays 1/4 (ar25);
  12/16 windows beaten. m0r0 flips because selection finally sees the override cases.
- **Endgame plan** (`docs/plan-2026-08-24_endgame.md`): breadth sweep (last necessary
  experiment) → agent tuning capped at two iterations → packaging → paper. ~1 week to full stop.
- **Step 3 running**: 13 missing certified games being recorded (s1–s3, 4,000 steps, CPU);
  the it3 sweep queued behind recordings + GPU.
- **play_v2**: 5 levels (v1: 3), 5 games improved vs baseline, mean 0.134 — but 7 games
  over 295 s. Cause found: a lookahead generation near the deadline costs 30–60 s against a
  15 s margin. Fix = adaptive guard (2× last generation's cost); this is capped agent
  iteration 1; play_v3 queued behind the sweep. sp80 lost its level to play stochasticity —
  worth remembering when comparing single playthroughs.
- **Step 4 built in parallel**: v1 Kaggle agent (PlayAgent under the starter-kit interface,
  3 retries then v0 fallback), private-dataset staging (model hardlinks + peft wheel + pkg),
  v1 notebook, offline smoke test simulating the Kaggle mount exactly.
- Standing rule extended: the paper is submitted only after the user reviews the draft.

## 2026-08-24 (later) — the 0.00 was ours: Swarm concurrency; v2 fix proven end-to-end
- User pushed on "is packaging the issue?" — correct. The competition framework
  (`ARC-AGI-3-Agents/agents/swarm.py`, primary source) starts ALL 25 games as concurrent
  threads in one process. v1 loaded a 3B model per thread on one GPU: the run died, 0.00 in
  ~45 min. My single-game smoke test could not see it.
- Fix (v2, kernel version 2 + dataset v2): one process-wide model slot (ARC_MODEL_SLOTS=1);
  other games heuristic-only — locally as good as v1-with-model anyway (0.235 vs 0.134).
- Proof: rebuilt the full Kaggle path locally (gateway server in competition mode + real
  main.py, online protocol). Result: 25/25 games played, 25,025 actions, 5 levels, nonzero
  scores, ~45 min — same duration fingerprint as the failed rerun.
- Approved retry at 00:15 UTC submits kernel v2 automatically.
- Lesson for the guide: an integration smoke test must reproduce the CALLER's concurrency
  model, not just the callee's interface.

## 2026-08-24 (evening) — the 0.00 was ours: Swarm concurrency; v2 proven under the real framework
- **Kaggle v1 smoke scored 0.00** (COMPLETE, ~45 min). No-model control locally scored 0.235 →
  not a dead model path. User pushed on packaging vs mechanics; that was the right question.
- **Root cause, from the competition's own framework source** (`ARC-AGI-3-Agents/agents/swarm.py`
  in the competition zip): every game is a thread, all started at once, one process. v1 let 25
  threads each load and train a 3B model on one GPU. The local smoke test had run games one at a
  time and could not see it. Rerun logs are NOT exposed to competitors (verified: the visible
  log is the save run), so the score is the only Kaggle readout.
- **v2 fix**: process-wide model semaphore (`ARC_MODEL_SLOTS`, default 1); other games play
  heuristic-only. Kernel v2 + dataset v2 pushed; tonight's approved retry submits the latest.
- **Proof under the real framework**: local gateway (`arc_agi.server.create_app`, competition
  mode, `scripts/local_gateway.py`) + the real `main.py --agent myagent` in ONLINE mode, 25
  threads: **score 0.354, 5 levels (ar25 cd82 lf52 r11l vc33), 25,025 actions, no tracebacks**
  (`results/logs/framework_test_v2.log`). Offline-mode Swarm (no gateway) crashes before the
  agent runs — `observation_space` is None until reset — so the gateway path is the faithful one.
- Two name-pattern incidents today (pkill self-match; PID of a setsid wrapper). Rule 10 again.
- DGX crashed once (~09:30 UTC); all runners now launched under `setsid`. Recordings and bp35
  survived; sweep resumed at cd82.
- **Later, same day — the actual 0.00 chain, from a visible probe run on Kaggle:** datasets now
  mount at `/kaggle/input/datasets/<user>/<slug>/`, not `/kaggle/input/<slug>/`. Every kernel used
  the old path → package not found → PlayAgent import failed → the v0 fallback import ALSO failed
  (module next to my_agent.py, not on sys.path) → constructor crash → 0.00. The concurrency bug is
  real but was never reached. The faithful local framework test passed because it used correct
  local paths: it tested the code, not the artifact (guide rule 18). Fixed all kernels (submission
  v3, probe v2, visible-rerun); a listing kernel now establishes the mount layout before anything
  depends on it.
- **Kaggle model path, unblocked step by step (visible save-runs, no submission slots):**
  (a) `torchao 0.10` on Kaggle's image makes transformers 5.0 refuse to load any model → all
  earlier Kaggle runs were heuristic-only; fixed by `pip uninstall -y torchao` in cell 0.
  (b) With that, the model loads — but the default save-run GPU is a **Tesla P100**, and Kaggle's
  torch 2.10 (cu128) ships no sm_60 kernels: `no kernel image is available` at the first matmul.
  Also `torch.cuda.is_bf16_supported()` returns True on P100 (emulation); replaced with
  `including_emulation=False`. (c) Save-runs moved to **T4** via `kaggle kernels push
  --accelerator NvidiaTeslaT4`. Visible rerun v3 on P100: 25 games, 24 min, 3 levels, 0.036 —
  the pipeline works end to end on Kaggle; the model path is what the T4 runs now test.
  Open: which GPU the *hidden* rerun uses is unknown; only the score can hint at it.
- **T4 numbers, finally measured (probe v6, gradient checkpointing on GPUs < 24 GB):** base model
  6.2 GB in fp16; training peak **8.8 GB** (was 15.2 → OOM); re86 120 pairs × 2 epochs in 178 s
  (0.74 s/example), ar25 3 epochs in 177 s (0.49 s/example); lookahead 8.5–9.5 s per step. The
  loop fits 295 s on a T4 but leaves only ~5 model-guided decisions per game. Preceding fixes the
  same afternoon: base model loaded once at import (slot holder was starved to t=1385 s by 24
  heuristic threads + a slow /kaggle/input load); one model slot per process. Visible rerun on
  T4 with all of this queued; submission kernel v6 + dataset v5 live for tonight's retry.
- **Visible rerun v6 on T4 (barrier): first Kaggle run where a game trains inside its budget.**
  Slot game sk48: explore done t=4 s, trained 120 pairs (1 epoch, 175 s, 1.46 s/example) at
  t=181 s; 24 heuristic games waited on the barrier then played. 31 min total, score 0.035,
  3 levels (ar25 r11l vc33). Kaggle scores across the heuristic-dominated visible runs:
  0.036 / 0.139 / 0.368 / 0.162 / 0.035 — run-to-run noise dwarfs any single-game model effect,
  which is the measurement problem iteration 2 must design around (paired per-game comparison,
  repeats). Submission kernel v7 = this version; tonight's retry submits it.
- Local real-framework run of the same v4 agent (DGX, sweep sharing the GPU): slot game sp80
  explore done t=9 s, trained 116 pairs × 3 epochs in 225 s (0.65 s/example) at t=240 s; score
  0.388, 4 levels (`results/logs/framework_test_v4barrier.log`). Barrier behaves identically on
  both machines; tonight's retry (kernel v7) is the first blind submission of a version proven
  end to end.

## 2026-08-25 — the auto-retry never went out; v7 submitted by hand
- `resubmit_v1.sh` omitted `-v` (code competitions require kernel version); the CLI refused and
  the poller matched the old row → "RESOLVED" with nothing submitted. A retry that reports
  success without a submission id is the "silent nothing" of guide rule 15 again. Fixed (script
  demands `KVER`); poller now matches the submission id it created.
- **Submission 55768025** (kernel v7: one slot, preload, barrier, checkpointing) PENDING at
  10:24 UTC. Sweep 9/17 (ka59 next); play_v3 queued.

## 2026-08-27/29 — 0.06 scored; sweep parallelised; game atlas; agent iteration 2 coded
- **Submission 55768025 scored 0.06** — packaging proven end to end on the hidden set; single-run
  noise vs the 0.09 clicker, not signal. Paper rubric fetched and mapped (`docs/paper-rubric.md`);
  user widened pre-approval: leaderboard submissions no longer need a per-submission ask, the
  **paper** is the only approval gate (draft → user review → approval → submit).
- Sweep: ka59, ls20, s5i5, sc25, wa30 landed. Tally 12/13 games beat the floor on both seeking
  windows (cd82 the only miss), 5/13 on both random windows. ka59's "mid-flight row" was the
  incremental JSON write — harmless, now the known pattern.
- **Parallel lane** (`scripts/run_step3_tail.sh`, user-approved 08-28): works the list backwards
  (wa30 → tu93 → tr87 → sk48) with a stub-JSON claim so the main loop's exists-check skips it, and
  a log-exists check so it never takes a game the main loop started. Two ~10-15 GB processes on the
  121 GB GB10, ollama undisturbed. F1 numbers unaffected; timing lines inflated ~2×. sk48 and tu93
  turned out to be the two slowest games (arm-B rambling; one 32k-token generation), so the gain
  was partly eaten — still ~1 day ahead.
- **Game atlas** (`docs/game-atlas.md`): games differ along dynamics verbosity (9–435 answer
  tokens), scene size (83–2362 prompt tokens), heuristic explainability (floor 0.36–0.94) and
  in-context viability (0.00–0.87). Shot size predicts in-context failure on F1(live)
  (Spearman −0.53, n=15) but sc25 fails in-context with short shots — not merely context length.
  cd82 reframed as a headroom story (floor 0.85).
- **Metric lesson, made twice in one day:** the sweep's locked metric is F1(all) = mean of
  per-transition changed-cell F1 over ALL held-out transitions; F1(live) averages only the ones
  with a change. I first wrote the atlas on F1(live) without saying so, then described the pair
  as "all cells / changed cells". Both fixed; rule now in the atlas: state the metric wherever a
  number appears, never mix them.
- **Epoch curves** (F1(all), seeking, repeat-mean): e1 0.73 → e2 0.80 → e3 0.82 → e6 0.85; 11/13
  games within 90% of max by epoch 2. Epoch-1 sits BELOW the floor on 8/13 games.
- **Agent iteration 2** (`agent_play.py`, commit 322365c): adapter gate (deploy only if dev F1 >
  heuristic dev F1 on the same type-balanced dev), skip training when the heuristic's fit on a
  natural held-out tail ≥ 0.85, 3 cost-aware epochs (subsample if a full epoch will not fit).
  `ARC_AGENT_ITER=1` = iteration-1 behaviour for the ablation. CPU check on 10 games: the
  type-balanced dev reads the heuristic at 0.15–0.83 — nothing like the window floor — so the
  skip decision was moved to a natural (unbalanced) slice; in the agent's 120-explore-step regime
  even that reads 0.22–0.77, so the skip will rarely fire. Fine: harmless when it does not.
- **Queue reordered** (`scripts/run_agent_chain.sh`): sweep → play_v3 (iter-1) → play_v4 (iter-2)
  → bp35 rerun. Old waiters killed before launching anything. Submission path no longer waits on
  the paper-only bp35 rerun. ETA: sweep Sun AM, agent evals Sun PM, visible rerun Mon,
  submission Mon/Tue if G6 + visible rerun pass.
- Paper draft skeleton (`docs/paper-draft.md`) written per rubric: abstract, prior work
  positioned vs Akyürek TTT, approach, Theory section around g50t; results placeholders.

## 2026-08-30 — G6 verdict: iteration 2 fails; the policy, not the model, is the bottleneck
- Night: play_v3 hit CUDA OOM because the SIGSTOPped sweep lanes kept 98 GB; one OOM poisoned
  every later game (LoRA layers left in the shared base). Fixed both: sk48 lane dropped for
  memory (resumed after with `--resume`), agent strips the adapter on failure (10c5161). A
  `pgrep -f` matched my own shell and killed it mid-command — the name-pattern lesson again;
  redone with explicit PIDs.
- Competition kernel v8 (iteration 2) staged: agent code shipped by writing over the package
  copy in /kaggle/working (no 4.6 GB dataset re-upload); save-run complete 00:10. Not submitted.
- **F29 / G6 FAIL**: v4 0.002, v3 0.000, no-model 5.864 (one r11l level = 4.76 of it). Levels
  5/4/2 across 25 games. Gate deployed on 10 trainings, rejected ~30, skip on 13 games — all
  sensible — and none of it matters because the lookahead objective does not finish levels.
  Surfaced to the user; kernel v7 (0.06) stays the linked submission for now.
- Sweep: tu93 last repeat, tr87 arm B r2, sk48 arm C r0 (relaunched 03:49); bp35 after.
- **Goal track (F30)**: LM goal hypothesis + BFS planner, heuristic-only play, 6 games: 4 levels vs
  4 control. Four debug rounds to get the mechanism honest (unstable ids → track by appearance;
  holes outvoting the sprite; greedy → BFS; touch → overlap). Vision memo written: Qwen3.5-4B reads
  ar25 as "grey L to the white exit, avoid the yellow L" in 1–8 s. Sweep lanes stopped 08:00 by
  user (memory note: resume for completeness later). Decision pending: goal vocabulary + vision.
- **Fit-the-piece build (F31)**: regions.py (outlines/cups), fit_policy.py (probe → affine fit →
  invert → structural click), colour pairing, cursor exclusion. r11l level 1 is vacuous (random
  clicks win it); level 2 not solved (two rods, cursor switching). Generalisation check on 6 games:
  2 levels vs control 4; machinery engaged only on r11l/tn36; tn36's button is a *trigger* class
  the affine pointer model cannot represent. Stopped per the user's "continue only if it
  generalises" rule. ~6 h. Sweep lanes still on hold.
- **Direction (user)**: stick with the small model; frame the work around inference engineering.
  Assessment memo written (prefix-KV reuse, constrained decoding, repetition guard, KL fidelity;
  weights-vs-KV debate as paper framing; trillion-parameter serving tricks n/a). F32: the
  dynamics adapter flips goal hypotheses on 10/13 games and shifts continuations (facts intact) →
  adapter isolation rule. Tagged `v2-goal-mechanics-f31`. Sweep lanes resumed.
- **Inference engineering integration (F33 → F34)**: play_v5_small on 6 games, four launches, three
  stopped at the first defect and fixed (zero-step retrains / untrained adapter deployed / 47-candidate
  lookahead → retrain-skip on measured cost, discard, cap 32; natural-tail skip misfiring on ar25 →
  skip needs both views, skips are not trainings). Run 4 stopped by the user after ar25 for a
  synthesis. Levels table (`scripts/levels_table.py`): no agent has ever completed more than level 1
  of any game; heuristic-only leads (5); the gate on ar25 is a coin toss at DEV_N=24. Gut call given
  and recorded: no inroads on winning levels; recommend paper on the real result. User: no 25-game
  run before that discussion (memory note). Lanes resumed 13:40.
- **User override → level-2 mandate.** Blind-spot pass (level-up transition discarded; GAME_OVER =
  level reset; counters; 8 level-ups in 340k recorded steps; per-process hash seeding). Chose tu93
  by inspection; diagnosis BFS solved level 1 in 18 actions and exposed the level-2 enemy. Built
  `nav_agent.py` (generic keys-game loop) → **level 2 of tu93 in 3/3 clean runs, 22 actions vs human
  16** (F35). Ablations confirm the mechanism. Transfer to other games not yet working.
- Later: hazard-relative death rules keyed by hazard appearance, budget deaths + voluntary RESET,
  tested-edge frontier → **tu93 3/9 on all seeds (L2 15 actions, L3 32; human 16/34)**. Level 4 =
  moving hazard synchronised to player moves + 21-action budget → needs a predictive enemy model in
  the planner; stopped there to report. No transfer to the other 14 key games (goal vocabulary).
- **Second goal type (F36).** Controlled probes on re86: crosses occlude squares, centres are
  off-lattice, the four same-colour squares share one row+column → "cover all same-colour targets
  with the mover's mask". GoalAgent (static layer, mover masks by shift-consistency frequency,
  colour compatibility, coverage search, learned switch cycle) → **re86 level 2 in 3/3 runs, level-2
  actions ≤ human**; tu93 regression intact. Bugs found on the way: cursor colour shared by movers,
  baked static layer, cursor jump learned as a step vector, HUD growth colour as budget.
- **re86 level 3 (F37).** Verified by interaction: three same-colour sub-shapes, period-3 switch,
  degenerate colour cue, one geometric assignment. Rewrote GoalAgent around object-level movers
  (changed-pixel shift estimate, leading-edge identity, frequency masks) and a joint assignment
  search over target classes → **re86 3/8 on all seeds (L3 0.7× human) and tu93 3/9 on all seeds
  with the same binary**. Eight learning-code defects fixed from traces on the way (periodic-track
  phantom shifts, HUD heuristics, stale masks, dropped passability features, per-level cycles).
- **Click modality (F38).** Probed r11l: hand = pointer (k = 1), bead = mean of its rod's ends
  (k = ½ / ⅓), a press on a green end exchanges it with the hand, red = wall (inert, free), dark
  obstacle = strike (third strike resets the level), HUD column shares the hand's colour. Built
  `click_control.py` (objects by rigid matching, pointer / coupling / press / clickability /
  obstacle-corridor tables, inverse-and-clamp planning, discovery presses) under the unchanged
  assignment layer → **r11l level 2 in 3/3 clean processes (22/21/27 clicks vs human 33)**; re86
  and tu93 ceilings preserved on all seeds. Nine trace-driven fixes on the way. Boundary: r11l
  level 3 strikes on the first probes.
- **Program triggers (F39).** tn36 probed: the button runs a 5-slot program (glyph = bar/stem
  colour bits = down/left/right/no-op), the animation attributes each slot's step to the piece,
  the piece returns unless it lands in the cup. Built `program_control.py` (cursor-visited slots,
  glyph state → step table reusing the key-step learner, toggle transitions, Dijkstra over
  states, write-and-run) → **tn36 level 1 deliberately in 32 actions on 3/3 seeds (= human)**;
  random never. Level 2 = two selectable stored programs + preview arrow + composition: 0/3, a
  vocabulary boundary (program semantics), documented. Regression suite intact (r11l 2/6, re86
  3/8, tu93 3/9, all seeds, identical counts). LoRA test: not the right first target; tu93 L4 is.
- **tu93 level 4 (F40).** Probed L4: a 5-cell column patroller moving one cell per player
  displacement (bouncing, deterministic after reset), a droppable collectable guarding the exit
  approach, exit colour 14, ~20-action attempts. The untouched agent fails on identity/budget,
  not prediction. Added a compact autonomous-object model (rigid single-component tracking per
  attempt clock, replay + period + reversal extrapolation, joint (cell, time) Dijkstra,
  predicted-collision deaths, reset re-anchoring) → **tu93 4/9 on all seeds, L4 in 40 actions
  (human 42)**; ablations (no model / random prediction) both fail L4; full regression suite
  bit-identical after three found-and-fixed perception regressions. **LoRA gate: not passed —
  the frontier was cheaply system-identifiable; no adapter used.** L5's failure looks like goal
  selection, not prediction.
- **tu93 level 5 (F41).** Probes: four merging colour-12 patrollers orbit the exit, one cell per
  player displacement, deterministic and replayable; the old failure was representational
  (single-component tracker blind → offset-rule poisoning → random-safe deaths). Generalised
  autonomous objects to occupied-cell SETS per attempt tick (replay + set-period prediction,
  collision on sets, collision-aware frontier) with strict occlusion discipline (coverer-colour
  rule, moved-with-player rule, border-bar rule) — the last three each found by a regression
  (re86 0/8 twice, colour-0 poisoning). **tu93 5/9 on all seeds, L5 = 251 actions (2.04×
  human)**; single-component ablation fails L5; suite otherwise bit-identical. LoRA gate again
  not passed: deterministic action-clocked replayable dynamics, even multi-object, are cheap.
  L6: goal/passability-shaped failure, undiagnosed.
- **tu93 L6 diagnosis + per-object tracks (F42).** L6: two same-colour patrollers (periods 4 and
  12; the row-18 crossing parity-impossible) and six eye-dotted conditional traps guarding the
  southern corridor. Fixed the controlled-colour poisoning (the patroller had accumulated
  player-level move counts) and generalised autonomous tracking to per-object tracks (nearest-
  comp matching, per-track replay/period/reversal, mobility tie-break occlusion) → **L5 fell
  from 251 to 108 actions (0.88× human), 5/9 on all seeds, suite identical**; single-component
  ablation fails L5. L6 itself remains open: the direction-conditioned trap-rule refinement
  broke L1–L5 when applied globally and was reverted; the remaining work is specified precisely
  in F42. LoRA gate again not passed (deterministic, replayable dynamics).
- **Breadth screen + cn04 (F43).** Screened wa30/cn04/s5i5/su15/r11l-L3 cheaply: all explicit,
  none passes the LoRA criteria. Chose cn04 (rotation = pose as mover state; the goal is the
  existing cover-assignment; hand-script wins L1 in 14). Added avatar groups (poses of one
  object, exclusive in assignments, switch-cycle-reachable, virtual anchors), colour-matched
  contact ranking, probe round-robin. **cn04 L1 deliberately on seed 0 (40 actions, 1.38×
  human); seeds 1–2 blocked by discovery-order pose-slot duplication.** The frame-read pose
  representation that fixed it broke tu93/re86 and was backed out — the specified boundary is
  the perception unification (F37 masks ⇄ F38 component objects). Suite bit-identical on all
  seeds at the banked state.
- **Perception unification attempt (F44).** Built the frame-read primary / frequency-fallback
  object layer with directional passability and blocked-edge memory; the regression suite caught
  five real seams in sequence (frequency masks were load-bearing against scene churn; the
  lead-share identity condition assumed noise-grown masks; junk movers stealing `active`;
  colour-pair passability aliasing; exploration-path entanglement). tu93 reached L1–L2 under the
  unified layer but L3 stalled invariantly — declared stop, controlled revert to `7f8b1a2`,
  restoration verified exactly. The work is banked as `docs/patches/f44_unified_perception.patch`
  + an ordered seam list; the unification is real but must be resumed seam-by-seam with suite
  gates, not as one migration.


## 2026-08-31 (continued) — F45: seam-by-seam resumption after the F44 revert
- **Stage 1 banked.** Directional passability (`74b0ab5`) and per-attempt blocked-edge memory
  (`7ecc2a3`) landed as independent commits, each validated against the full suite on all seeds;
  the second is bit-identical on current games (needed by uniform boards per F44 seam 4).
- **Stage 2: the tu93-L3 stall is solved as a question.** Differential trace established → 
  frame-read: identical L3 entry feasibility; then 364 false "blocked" attributions (player
  demonstrably moved) vs 0; blocked-edge/passability poisoning; planner starvation. Micro-cause:
  single-tick colour absorption put board colours into the mover's colour set, so vacated cells
  satisfied the churn guard; exact single-tick shapes are brittle (8 vs 9 px). One-line causal
  fix in the branch: L3 943 → 39. F44 seam 5 ("exploration entanglement") is retracted; the F37
  `rel_count` is a temporal co-movement filter separating mover pixels/colours from traversed
  board.
- **F45c bridge** (`7ce0b92`): pose-pattern identity at replacement switches only (old mover
  vanished from anchor: measured 0.94 vs 0.53 separation), full-pose flood-fill reconstruction,
  pattern dedupe before slot creation. Suite bit-identical everywhere; cn04 slots 34–45 → 10–24,
  seed 0 L1 held. cn04 seeds 1–2 still 0/6 with the boundary **relocated to assignment placement
  enumeration** (the mating placement is absent from the 1–4 enumerated solutions; execution and
  identity are clean). wa30 diagnostic not run this session — superseded mid-mandate by the
  sharper cn04 finding; it remains the standing junk-mover diagnostic.
- Sweep lanes (tu93/tr87/sk48/bp35) still paused per the finish-levels priority — resume at the
  next natural pause.

## 2026-08-31 (continued) — F46: cn04 win relation decoded; L1 deliberate on seeds 0–1
- The cn04 win is a **complementary interlock** (pose sinks into the receptacle's void;
  quantified from win frames: 36/45 void filled, 18 static covered; unique argmax of
  void-fill − collision), not tab coverage — the exact-cover placement demonstrably does
  nothing. Wins trigger while the switch cycle replaces poses at the right position.
- Landed: fit placement candidates (per-subset second candidate kind; inert on solid-member
  games — suite byte-identical) and in-place pose cycling on placed-no-effect (load-bearing:
  seed 1 0/6→1/6 by ablation). cn04 L1 deliberate: s0 64, s1 94 (first ever), s2 0/6.
- Seed 2 = G5 scheduling starvation: unbounded (8,1) pose-pair assignments because the avatar
  vanish threshold (0.5) straddles the measured still-there fraction (0.35–0.53). Two principled
  fixes flipped s1 while helping s2 (class rotation; grouping unified with the F45c gate +
  F43 reachability pruning) — reverted per the rabbit-hole rule; the interaction is documented
  as the next bounded task on cn04.
- Committed d7b6972; suite intact on all seeds.

## 2026-08-31 (continued) — F47: seed-2 starvation quantified; exclusivity banked; cn04 closed at 2/3
- Instrumentation replaced the "class order" story: seed 2 starves on (a) physically-impossible
  pose-pair assignments (grouping misses) and (b) ~70-action slot-id chases that also defeat the
  attempted-filter (identity fragmentation re-offers refuted hypotheses as fresh slot ids).
- Banked (`9e96e56`): pose-exclusivity components from replacement transitions (merges only
  across vanish-unevaluable edges — measured-redirect edges never merge, protecting r11l), DFS
  co-placement pruning, and group-level hypothesis identity for the attempted record (key +
  click paths). Suite at established counts on all seeds; cn04 stays 64/94/0.
- Two executor reworks (group re-keying; pattern-recurrence tour) falsified as interacting-rule
  churn and reverted — the mandated stop condition. cn04 closed at 2/3; the isolated resumption
  item is a single executor rewrite (position-keyed group assignments + tour semantics) that
  L2's traces show would also unblock L2 (~half its actions are the same chases).
- Next: breadth (wa30 with the F45c pose layer is the standing top candidate).

## 2026-08-31 (continued) — F48: wa30 identity fixed by extending the pose read to moves; game decoded as grab/carry/deliver
- The banked F45c read didn't fire on wa30 (junk movers 77/44/61 ≈ the old ~62) because its
  shape changes happen on moves, not switches. Extending the read to identity-failed moves behind
  the same vanish gate cut identities to 17/18/28 with dedupe live; suite byte-identical
  (`76fa6c9`).
- Manual probes decoded the mechanics: floor row = ~217-action timer; contact highlight is
  transient; key 5 at contact attaches a box; the compound co-moves; boxes dock into the bar
  receptacle (overwriting its colour-2 interior). L1 = attach/carry/dock ×3.
- Blocker classified W2/W3/W6 (attachment control + delivery goal), all deterministic — a full
  new mechanism set, banked as a concrete spec rather than attempted in this bounded iteration.
  Composition note: docking looks like F46 net-fit with "void" generalised to traversable
  colours; the compound is already perceptually stable under the pose machinery.
- Status: productive breadth / neutral for the LoRA gate; third consecutive representational
  frontier — next selection should favour candidates with plausibly hard dynamics.

## 2026-08-31 (continued) — F49: dynamics screen (negative), carry vocabulary, wa30 L1 on seed 2
- One bounded dynamics screen across 10 candidates: everything deterministic, reset-replayable,
  action-clocked; the only hidden state anywhere is a budget-timer phase counter (all apparent
  transition conflicts falsified as 1-px bar ticks). No LoRA frontier exists in the current
  portfolio; oracle-gate work not warranted.
- Implemented the generic attach/carry/dock vocabulary (contact highlight → press probing →
  co-move confirmation → cached-receptacle void-fill docking). wa30 L1 deliberate on seed 2 in
  97 actions (human 71); ablation 0/9 without it. Seeds 0/1 blocked by residual identity drift
  (blocked-bump anchor misplacement) — a perception seam, closed per the stop rule.
- Suite intact (re86 +1..7 actions from harmless one-time contact probes; levels hold everywhere).
- Next: the cn04 executor rewrite and the wa30 s0/s1 anchor-drift repair are both known-shape;
  sweep lanes (tu93/tr87/sk48/bp35) still awaiting resumption.

## 2026-08-31 (continued) — F50: one-seam attempt, controlled revert, corrected wa30 blocker
- Implemented the departure-evidence invariant (anchor moves only when the vacated mover cells
  visibly changed) + a creation churn guard. Worked as designed on wa30 (junk 18→5, s2 win
  intact) but flipped cn04 seeds in every configuration (64/96 → 0/96, 50/0, 0/96) with no
  capability payoff — reverted per the hard stop rule; restoration verified byte-exact.
- The REAL wa30 s0/s1 blocker: contact is FACING-dependent (the orientation strip is the active
  face; highlight only fires face-on; failing seeds arrive wrong-facing, seed 2's rng arrives
  facing). Facing-aware approach = a small explicit control-vocabulary item for a future
  iteration; also logged as a wa30-facing checkpoint for the frozen-LLM retrospective benchmark.
- Established state unchanged: cn04 64/96/0, wa30 0/0/97, full suite intact.

## 2026-08-31 (continued) — F51: facing capability + frozen-LLM gate
- Facing rule verified and landed (`ae778c2`): face-on entry + bounded discovery tour. All wa30
  seeds now run the deliberate attach→carry→dock loop; s2 wins at 114; s0/s1 die on the level
  timer from approach-path thrash (the next characterised blocker). Suite + cn04 intact after
  narrowing tour turn-ownership (the unbounded version wiped cn04 — bound is load-bearing).
- Frozen-LLM retrospective gate (qwen2.5:7b-instruct, temp 0, one schema, five pre-discovery
  packets): top-1 hits on wa30-attach and tn36-program (goal/mechanism gaps), misses on
  re86-coverage and cn04-poses (representation gaps), wa30-facing hit but the packet leaked.
  Verdict: PROMISING BUT INSUFFICIENT — no online integration; niche noted as goal/mechanism
  ranking only.
- Submission recommendation: SUBMIT EXPLICIT NOW as deployment baseline (needs GoalAgent
  adapter in submission/my_agent.py + user approval per standing rules).

## 2026-08-31 (continued) — F52: deployment checkpoint
- Froze the explicit GoalAgent (ae778c2 lineage) and rebuilt the submission path: v5 thin
  adapter over the same source local eval uses; self-contained 212 KB notebook (package as
  writefile cells, no dataset, no GPU, no internet); boundary audit clean.
- Equivalence through the real framework + local gateway: tu93 5, re86 3, r11l 2, tn36 1,
  wa30 0 — byte-level agreement with native on levels, zero step errors, worst 153 s/game.
- READY FOR EXPLICIT SUBMISSION; not submitted — user approval required. Next research item
  (wa30 approach-path efficiency) parked until the submission decision.

## 2026-08-31 (continued) — F52b: SUBMITTED (approved)
- User approval received; pushed kernel `raoulbiagioni/arc-action-economy-v1` **version 9**
  (save-run COMPLETE) and submitted to arc-prize-2026-arc-agi-3: **submission ref 55913836**,
  status PENDING. Frozen agent ae778c2, adapter 0023858, HEAD 8ddfdac; audited subject unchanged
  (working tree clean before push; only mechanical push of the prepared notebook).
- Submission history context: v0 model-free clicker 0.09; v1 LoRA smoke 0.00; v7 LoRA one-slot
  0.06. This is the first explicit-GoalAgent submission — the deployment/generalisation baseline.
- Poller running (poll_55913836.log). Score interpretation rules per the standing mandate
  (A material / B small / C ~0.09-or-worse corrective).

## 2026-08-31 (continued) — F53: score 0.02 (regime C), local discriminator, failure taxonomy
- Submission 55913836 resolved: **0.02**, below the 0.09 uncapped random scaffold. Kaggle
  withholds both the rerun log and the rerun parquet for this competition (all API/MCP/browser
  routes exhausted and documented in findings F53).
- Bounded discriminator on 7 frozen untouched public games through the real framework +
  offline gateway: GoalAgent 1 level (sp80), v0-capped-at-1000 0 levels; both clean runs,
  no errors, no fallback. Classification: **CLEAN RUN / GENERALISATION FAILURE**, with one
  deployment-config factor — v9's 1000-action self-cap vs v0's uncapped budget explains
  "worse than random" as a budget artifact (at equal budgets the explicit agent is >= random).
- Cross-game failure structure: no global no-progress detection / no budget reallocation
  across action channels and hypotheses; plus a hard channel gap (ACTION7 absent, ACTION5
  context-gated). v0's one generic novelty rule out-explores GoalAgent in 5/7 games.
- Three prospective frozen-LLM checkpoints frozen pre-investigation (ft09, dc22, sp80-L2),
  same F51 schema, outputs recorded unscored. 5k-action budget-scaling A/B still running.
- Status: STALLING / corrective audit delivered. Journal entry before 5k addendum lands.

## 2026-08-31 (continued) — F54: exploration manager + budget answer + prospective LLM probes
- 5k budget runs: GoalAgent >= random at every matched budget (1k 1-0, 5k 2-1); ft09 is the
  only budget-limited audit game; the rest are exploration-limited.
- Landed the F54 exploration manager (stall-triggered generic probe bursts, inert-pair memory,
  channel coverage incl. ACTION5/7). Suite byte-intact on all won levels, all seeds. cd82 L1
  won for the first time (during a burst, ACTION5); sp80 L1 3.5x faster. dc22/ft09 expose the
  state-novelty signal's blind spot (ambient animation masks stalls).
- Executed the three prospective LLM experiments: dc22 = clean evidence-level causal hit
  (colour-8 clickable mechanism found in 9 clicks; explicit arm provably never clicks there);
  sp80 inconclusive; ft09 not discriminating. Verdict: APPROACHING FROZEN-LLM GATE.
- Awaiting user decisions: cap-corrected resubmission vs F54-manager submission (fresh approval
  + quota needed either way).

## 2026-09-01 (early) — F55: robust stall clock, online LLM A/B, v6 package ready
- Evidence-growth clock 2 landed (ambient churn can no longer mask stalls); suite byte-intact
  all seeds; cd82 3054; dc22/ft09 now stall correctly. _auto_pos memoized (wa30 s1 planner
  hang fixed, pure cost fix).
- Online frozen-LLM escalation wired behind ARC_GOAL_LLM=1; clean A/B on dc22: LLM sweep
  verifies the colour-8 mechanism at s599 vs A's random-burst discovery at s1616 (2.7x), but
  A does find it in budget and neither exploits it. Verdict: APPROACHING FROZEN-LLM GATE.
- v6 uncapped-manager submission package built, audited, equivalence-verified. READY FOR
  APPROVAL — awaiting explicit user approval and quota.

## 2026-09-01 — F56: frozen-LLM thread closed
- Terminal experiment (no new code): dc22 colour-8 mechanism characterised — a real persistent
  click-lever (80-px permanent change + repeatable position toggle + 1-px counter). LLM sweep
  verified it 2.7x earlier than the strongest generic manager (s599 vs s1616), but the
  evidence caused zero planning transition in 4,400 subsequent actions; exploitation requires
  a forbidden new bridge. Classification: PROMISING ASSISTANT, NOT AGENT CAPABILITY. Thread closed.
- Submission artifact unchanged at 625b485, READY FOR APPROVAL (uncapped F55 manager).

## 2026-09-01 (continued) — F57 terminal: LLM AGENT ROLE PROMISING; thread closed
- Ambient-denoising landed and validated knowledge-free; final qwen3.8:27b run produced the
  first genuine discover->remember->localize->reuse chain (both dc22 triggers identified and
  recorded with coordinates; lever toggled deliberately both ways; coherent goal hypothesis
  and plan in the final notebook) but 0 levels — understanding did not convert into play.
- Classification LLM AGENT ROLE PROMISING; affordance/prompting-gap audit recorded in F57.
- Submission artifact 625b485 (uncapped F55 manager) unchanged, READY FOR APPROVAL.

## 2026-09-01 (continued) — F58 terminal: LLM AGENT ROLE PROMISING
- Spec-completion fixes validated deterministically and committed (331e8c3); corrected B run:
  48 actions / 28 calls / 50 min / 0 levels, but the full reasoning chain worked for the first
  time - rediscovered both levers, derived a finite-state model of the lever-driven counter,
  rejected contradicted hypotheses, and was systematically mapping the transition table toward
  a win-condition hypothesis when the call budget ended. Wasted calls 15+ -> 6; zero stale
  references. Remaining gap = call economy/batching, not reasoning. Thread closed per mandate.

## 2026-09-01 (continued) — F59 terminal: program batching used well; two observation confounds found; PROMISING
- Judgement upheld (call granularity was dominant); run_program grammar validated by replaying
  F58b strategies deterministically; B used 18 programs (4.5 actions/call, 2.7x F58b), built a
  new agent/collectibles/unlock goal frame, 0 levels. Key discoveries: the denoiser masks the
  player's own agency (frequent mover = ambient), and churn-spawned labels go ambiguous.
  Verdict: LLM AGENT ROLE PROMISING. No further engineering without a new mandate.

## 2026-09-01 (continued) — F60 terminal: LLM line closed as PROMISING
- Gate GO (trace-evidenced); both fixes validated and used natively by the model; final run
  built and deliberately pursued a complete exit-condition theory - constructed on the timer's
  autonomous drift miscredited to clicks (the mover/autonomous same-colour dilemma), never
  null-tested. 0 levels; A also 0. Terminal: LLM AGENT ROLE PROMISING; no further iterations.
- Next pending decision returns to the frozen 625b485 uncapped-manager submission (approval).

## 2026-09-01 (closeout) — F35–F60 decision memo
- LLM line closed (PROMISING, preserved without overclaim in both directions). Decision memo
  written (docs/decision-memo-f60-closeout.md): submission 625b485 = SUBMIT WHEN APPROVED;
  project ranking: consolidate > breadth-validation experiment > new agent research; story =
  explicit generalisation arc + harness-modulated frozen-LLM semantics with a disciplined
  negative on conversion; load-bearing lesson = causal attribution is the critical interface.

## 2026-09-01 (continued) — F55-manager external test SUBMITTED (approved)
- Pre-push integrity: frozen vs 625b485 (0 diff lines, clean tree), MAX_ACTIONS=200_000,
  LLM flag-gated off, no GPU/internet/datasets. Kernel v10 pushed, save-run COMPLETE,
  submitted: **ref 55947359**, PENDING. Comparators frozen in advance: random 0.09 /
  capped v9 0.02; classification regimes pre-registered (>0.09 PROGRESS, 0.02-0.09 PARTIAL,
  ~0.02 FAILURE). No research, tuning, or further submissions while pending.

## 2026-09-02 — External result: 55947359 = 0.02 -> EXTERNAL GENERALISATION FAILURE
- v6 uncapped F55-manager (frozen 625b485, kernel v10) scored **0.02** - identical to the
  capped v9, below the 0.09 random scaffold. Pre-registered classification applies:
  EXTERNAL GENERALISATION FAILURE. The budget-cap removal and the exploration manager
  (locally: cd82 first-ever win, sp80 3.5x, matched-budget >= random) did not materially
  transfer to the hidden set. Per the frozen discipline: no tuning, no quota spend, no
  reopened lines. Phase closes on this measurement; consolidation is next.

## 2026-09-02 (continued) — F61 terminal: explore-first tested once, agent line closed
- Prelude validated the early-breadth principle on channel-gated games (cd82 first-ever 1k win
  at 928, sp80 76) but added nothing at depth and broke the dev suite (13 -> 8/8/9). Decision:
  LOCAL RESULT INTERESTING, NO SUBMISSION. Agent research line closed permanently; next phase
  is consolidation (paper/portfolio) per the closeout memo.

## 2026-09-02 (continued) — evidence-tier correction pass
- Adaptive-overfitting audit committed (docs/evidence-tier-corrections.md): dev/regression vs
  frozen-public vs external tiers; claims re-labelled (12 levels = dev capability; cross-game
  validation dropped; manager transfer = quasi-adapted + one clean ar25 win; LLM ladder =
  one adapted frontier); revised verdict = case study of capability-vs-transfer gap; decision:
  reframe supplied, write on it.

## 2026-09-02 (continued) — paper argument architecture (binding)
- docs/paper/argument-architecture.md: thesis, 3 claims, claim ledger with allowed/forbidden
  wording, lean structure, frozen external-score wording, 5 reviewer objections answered,
  output split (LoRA -> separate note; LLM strand -> main, one section; harness detail ->
  appendix/portfolio), 5 figures, abstract skeleton. Readiness: READY - WRITE.

## 2026-09-02 (continued) — F62: CID-v1 run and closed (NO-GO)
- Implementation + synthetic validation committed; frozen six-game experiment run once.
  Zero spurious causal operators (F60 failure mode fixed), 3 autonomous processes validated,
  ~54 unreliable causal claims demoted, 5 plans executed and correctly aborted - and zero
  usable CAUSED operators anywhere: the deterministic-unconditional causal slice of these
  games is empty; state-conditionality is the dominant mechanism form. 0 levels both arms.
  Pre-registered verdict: NO-GO — CLOSE CID. Back to consolidation.

## 2026-09-02 (continued) — F63: Phase A = A-NO-GO, causal-ID direction closed
- Frozen retrospective test: 0/54 conditional rules survive the untouched temporal holdout;
  permutation control shows 84% false discovery at these sample sizes (train separability is
  chance); reverse-temporal diagnostic fails everywhere. Pre-registered closure applied.
  Consolidation (paper skeleton) is the sole remaining track.

## 2026-09-02 (continued) — v1 tree FROZEN; new mandate: IV-1 (intervention-first rebuild)
- User mandate: v2 rebuild first, paper deferred (argument architecture stays frozen/binding).
- Housekeeping commit fc201f5: all outstanding evidence committed (2087 files); bulk raw dumps
  gitignored (visible_v7 recordings, screen n4000 probe dumps, embedded ARC-AGI-3-Agents clone).
- Tags: v10-submission-frozen @ 625b485; research-close-f63 @ fc201f5.
- FREEZE (by convention, from this entry): src/arc_action_economy/ and all existing scripts/
  are read-only. Only paper-figure-regeneration bugfixes allowed, each explicitly flagged in
  its commit message. The new line lives in src/arc_intervene/ + scripts/iv_*.py + docs/iv/
  and never edits the frozen tree.
- IV-1 premise: invert observational -> interventional. Data primitive = twin rollouts via
  deterministic RESET (F49): replay identical prefix, vary one action, diff = controlled
  experiment; attribution by intervention, not colour/ambient heuristics. Spec + prereg
  before any code (docs/iv/design-spec.md, docs/iv/prereg.md); user reviews spec before
  implementation.
- Standing reminder surfaced: sweep lanes tu93/tr87/sk48/bp35 paused 2026-08-30;
  tr87/sk48/bp35 since consumed by F62 as CID games — user to rule whether those lanes are
  dead or resumable (contaminated for IV-1 either way, like all 25 public games).

## 2026-09-02 (continued) — F64: IV-1 built, gated, verdict IV1-PARTIAL
- Full line executed in one session under carte blanche: spec+prereg -> mocks (4/4 PASS) ->
  preflight (7/7 DET) -> dev (82 validated ops, 2 bugfixes) -> freeze e771282 -> frozen four
  + arms -> gates verbatim: A PASS, B PASS, C FAIL -> IV1-PARTIAL. Judgement pass in
  docs/findings.md F64. Identification breakthrough (83 scoped operators vs CID-v1's zero);
  play conversion still absent (0 levels vs arms' 1). Line paused pending user mandate;
  next agreed step: user-supplied unseen mock game vs the frozen agent.

## 2026-09-02 (continued) — F65: held-out grading, retraction recorded
- Author-graded: task 0/3, mechanism 1/6 (partial credit for the clock + phase suspicion).
- "Planner gap is the whole story" retracted: ACTION5 was the interaction verb, gated on
  adjacency x phase; validated-as-inert because the condition was never sampled. Gaps named
  in F65: relational atoms, context-coverage exploration, scoped inertness. IV-1 stays
  paused (IV1-PARTIAL); continuation needs a fresh mandate.

## 2026-09-02 (continued) — IV-2 implementation checkpoint: core solid, context-supply layer needs redesign, iteration paused for report
- Built and mock-hardened this session: relational distance atoms, neighbour-colour atoms
  (directional blocking as C1), phase-residue coverage with parity handling, request-driven
  state construction, exploit chaining, per-state mirror detection (pad self-reference),
  inertness-guarded pad demotion, level-desync guards.
- REAL bugs found and fixed by the mocks (each verified): nested-validation level desync
  poisoning cross-level evidence (the CondToggle UNSEPARATED mystery); reference-frame
  inconsistency between evidence paths; pad election on all-singleton screening; pad
  demotion wiping interaction-verb discoveries; grid-parity obstruction to odd phase delays.
- Mock ledger: best configuration reached 9/9 once (AdjPhase full WIN at 6,942 actions,
  exact authored semantics) but is not stable; current tree = 7/9 (CondToggle fully green
  incl. both exact door rules; AdjPhase rule+win failing after the semantically-correct
  absent-colour distance default exposed sep churn).
- Diagnosis: the principled core (twins, event rules, permutation, validation) is solid;
  the CONTEXT-SUPPLY stack (coverage + construction + requests + mirror interplay) has
  accumulated interacting heuristics beyond predictability. Needs a unified experiment
  scheduler, not more patches. Iteration paused per anti-rabbit-hole discipline;
  user decides: redesign, revert-and-regress-test, or pause.

## 2026-09-02 (continued) — IV-2 scheduler v2 done; gates applied; verdict IV2-NO-GO as
## written, with exploratory evidence pointing at gate calibration, not capability
- Scheduler redesign complete + evidence architecture cleaned: immutable raw pair-diff
  records; pad rules as derived 2/3-majority analysis over fully-tested states; targeted
  pair-runs (6x side-demand throughput); demand queue with rotating kind priority, bucketed
  fairness + completion bias, sleep-until-(rules-change|pool-grows); mirror-copy demand
  suppression; reliable-reference rules (resolvability-gated pad demotion, NO-TARGET
  reference guards, bg-click fallback in padding).
- Mock gates: 9/9 ALL PASS (AdjPhase full WIN at 32.7k, both rules canonical).
- Gate 2 (heldout#1 @8k frozen): FAIL. Gate 3 (dc22 >=20 @4k): FAIL (8; 12 @8k).
- Exploratory heldout @24k: movement scopes exactly canonical; pad stable = ACTION5; the
  derived pad view tracks ALL THREE objects, obj4's request sep IS the authored rule
  (cx2>2.5 AND d1_4<=1.5); dc22 families clean, one state short of bars at 4k.
- Reading: gate constants (8k budget; >=20 count) were frozen under the old economics and
  duplicate-counting semantics; the redesigned system is slower per rule but converges to
  exact semantics. Amendment decision (budgets/bars) belongs to the user.

## 2026-09-02 (continued) — F66: IV-2 verdict IV2-NO-GO under Amendment 1
- Gates: 1 PASS (9/9, AdjPhase fully solved end-to-end), 3 PASS (dc22 12>=10), 2 FAIL
  (heldout#1 @48k: movement + occlusion exact, no ACTION5 rule, 0 levels).
- Residual gap localized: evidence-supply economics for rare interaction-verb events vs
  many cheap competitors; super-linear cost in object count + feature interference.
- Stopped per one-implementation discipline once changes became policy tuning. User to
  decide: IV-3 mandate, consolidation, or blind gate at demonstrated difficulty.

## 2026-09-02 (continued) — F67: heldout#2 graded 18/100; analyst-layer causal errors owned
- Hash-verified clean grade. Ground truth: phase-gated Sokoban (pushable 3/4, pads 5/6,
  80-action episodes, no death/autonomy). Agent found the true push window of 4 exactly
  but missed 3's; analyst (me) committed four one-way-correlation causal errors in the
  frozen report (per-move reward, consumption, fleeing, proximity death) - F60's failure
  mode, mine this time. Adapter dropped the reward channel from agent evidence. Zero
  post-terminal calls (author's audit question): 1,992 twin episodes, 62 timeouts.
  Standing lesson adopted: causal-falsification pass (counterfactual null probes +
  converse checks) before promoting any correlation - in agent scheduling AND analysis.

## 2026-09-02 (continued) — IV-3 checkpoint: identification COMPLETE on heldout#2 with
## rewards; lock-conversion still open; iteration halted at user stop
- Reward channel end-to-end (twins, composite per-object events, adapter fixed - the
  F67 reward-blindness fully closed). Sound sufficient-condition rules (C1-C3, zero
  false positives, permutation-controlled against the same fit procedure). Null probes
  live before validation. Activity-fraction pad demotion; wait-as-delay when the pad is
  measurably inert; sep-guided chain targeting.
- Mock suite: 10/11 stable (only PushPhase WIN pending). Gate 3 PASS (dc22 12>=10).
- Gate 2 on heldout#2 @48k: requirement (a) PASS - 6 validated positive-reward push
  rules covering BOTH objects and BOTH complementary windows in canonical form
  (e.g. push-3 iff cx7<=3.5 AND player-below-3); requirement (b) FAIL - no lock ever
  achieved (no +1 observed). Chains now fire real pushes but direction-to-pad selection
  is luck: pushes wander instead of driving an object onto its target pad.
- Honest frontier: mechanism identification on the graded blind game is essentially
  solved (compare 18/100 report vs current: every core rule now validated, incl. the
  author's "biggest missed rule", both windows). The open problem is goal-directed
  MULTI-STEP exploitation: choosing WHICH validated push-direction to repeat, toward
  WHAT square - i.e., the first genuine micro-planning question of the project, now
  reached with a correct world model in hand (the F67 revision's precondition).

## 2026-09-02 (continued) — Submission 55969638 (v11): F61 prelude, first external test
- User-directed use of the daily slot ("its free and why not give it a shot"). Kernel v11 =
  frozen F55 manager + ARC_GOAL_EXPLORE_FIRST=1 (the F61 breadth prelude, never externally
  measured; F61's local no-submission verdict superseded by explicit user direction).
- Smoke-verified through the packaged import path before push: cd82 L1 won ~step 892 with
  the flag live (reproduces F61-B exactly). Kernel v11 pushed, save-run COMPLETE, submitted
  with file+version per code-competition API. Comparators: random 0.09, F55 uncapped 0.02.
  PENDING.

## 2026-09-03 — IV-3 lock-conversion campaign: STOPPED at stop-rules; status recorded
- Fixes landed this stretch, each unit-verified: observed-floor planning (frequency-bg
  had walkability INVERTED on heldout#2 - walls-majority board), mover-size filter,
  single-object Sokoban push planner (unit test: exact [up x2]/[down x2] routes),
  direction decoder inversion fix, import-scoping crash fix, reward-adapter fix.
- Mock suite stable 10/11 (identification checks all green incl. PushPhase reward rules;
  only PushPhase WIN open). Heldout#2 @48k: identification complete (canonical push rules,
  1,111 real pushes) but chains still execute ZERO actions there (byte-identical traces
  across builds) and no lock ever - one more undiagnosed gating layer between rule
  adoption and plan execution remains.
- Verdict on the campaign: every component works in isolation; the composition does not
  convert; ~15 iterations. Per anti-rabbit-hole discipline, halted for user decision:
  (a) continue the hunt (next probe: why by_tc/plan phase yields no actions on both
  targets despite decodable validated rules), (b) run heldout#3 blind NOW with the
  identification-strong agent (mechanism-score claim, task-score likely 0), (c) pause.

## 2026-09-03 — heldout#4 diagnosis complete; blind report FROZEN (d9407d7)

Trace-only diagnosis (source sealed): the game offers actions {1,2,3,4}; a1=up,
a3=left, a4=down, a2=zero visible effect in 861 presses covering all reachable
positions. **No rightward action exists**, so the reachable visible space from the
start is exactly the 18 states the agent visited (rows 1-9 x cols 1-2). Every
(position, action) pair fully deterministic — no hidden state ever expressed itself
visibly. Pool exhaustion at ~2,527 actions was CORRECT behaviour, not a bug; all
three runs identical. Uncovered dimension: long same-episode a2 sequences (max 6
tried). Frozen blind report: docs/iv/heldout4-blind-report.md — no win, 0 options,
0 compositions, self-graded NO-GO if ground truth holds >=2 mechanisms; 0 wrong
causal claims in the validated ledger. Awaiting user grading vs ground truth.

## 2026-09-03 — V5 graded GO CONFIRMED (terminal); paper argument updated to v2

User graded the frozen V5 report (c5f5c1f) against ground truth (commitment
f63f8c7a...): GO CONFIRMED - compositional exploitation transferred on an
independently authored blind synthetic environment. Ground truth required, in one
episode: set reversible A, use it to access a region, create persistent B,
preserve B, deliberately reverse A, exploit B+reversed-A, trigger final C - plus
an irrelevant persistent decoy. The frozen winning trajectory necessarily executed
this. V4 ground truth revealed: environment depended on action ID 0, which the
frozen adapter did not expose - V4 INVALID, not evidence either way. Known
limitation kept open per prereg (no fix, no rerun): 0/21 option-ledger
certifications despite empirical reproduction; discovery cost ~40k calls for a
99-step solution. Blind-composition line is now TERMINAL. Paper argument
rearchitected (docs/paper/argument-architecture.md v2 + new outline.md): thesis =
negative transfer + one prospective capability recovery; top-3 claims = capability
!= transfer / blind evaluation localizes failures / diagnosed capability repaired
prospectively; LLM strand demoted to supporting subsection; F62/F63 to methods;
V4 to methods footnote; new evidence tier "independently authored synthetic blind
transfer"; figure set revised (blind-diagnosis panel + V3->V5 figure in, timing
panel + LLM ladder to appendix). Readiness: ARGUMENT IMPROVED - READY FOR PROSE.

## 2026-09-03 — Phase CTRL implemented; mock gates ALL PASS; ARCHITECTURE FREEZE

Controllability-first option graph built per prereg 2cca390 (src/arc_intervene/
ctrl.py, scripts/ctrl_eval.py; old IV-4 loop untouched). Implementation lessons:
mover election must require aid-DEPENDENT displacement (a sliding clock marker
otherwise wins the vote); locomotion must be filtered at the TRANSITION level,
not the cell level (cells crossed by both player and box are never "transit");
autonomy = far-changes (changes while mover >=3 away) + rate, not rate alone
(hard-pushed box cells otherwise classify autonomous and boxes go invisible);
req learning must tolerate missing keys (early successes predate variable
discovery); exploit must rank by AVERAGE reward (totals let a hundred +0.05
pushes outrank one +1.0 lock). Gate results (sanity efficiency vs old loop):
OneWay 38, CondToggle 111 (20 levels), TwoLatch 570 (was 15,500), AdjPhase 330,
PushPhase 9,526 with full WIN (was 1 level @70k), NonDet excluded. Architecture
FROZEN at commit 0f0528b before V6 bundle receipt. Next: V6 blind gate @8,000
budget per prereg success bar; binding terminal stop applies.

## 2026-09-03 — V6 blind gate: NO-GO; agent research line CLOSED per binding stop

Frozen phase-CTRL agent (0f0528b) on heldout V6 (commitment 7fda236e...) at
8,000 budget: no win, 0 levels, 364 resets, 69 timeout GAME_OVERs, no reward
channel. Blind discoveries (trace only, source sealed): mode-typed avatar with
one-way colour chain 7->2->6 (tile- and device-triggered), mode-conditioned
gate passability (gate 10 passable only as mode-2; gate 11 never opened),
reversible 8<->9 toggle, target 12 inert at distance 1 in two modes. 13/14
options certified in <=3 trials each - certification was NOT the bottleneck.
Failure mode: the mode-typed avatar breaks the single-mover abstraction and
its colour trail floods the variable set (1,335 valuations over a ~3-bit true
abstract space); 33% re-execution; exploit drive never armed (no reward before
win); no deliberate >=2-option composition. Frozen bar verbatim: NO-GO. Report
frozen a890ffc BEFORE reveal. Per prereg 2cca390 the agent research line closes
permanently: no second blind game, no threshold tuning, no retry. The project
returns to writing with V5 (GO CONFIRMED) as the terminal positive result and
V6 as an honest bounded negative: the efficiency architecture generalized its
mock suite (5/5 wins, 25-180x speedups) but failed to transfer blind to a
mechanic class (mode-typed avatar) outside its abstraction.

## 2026-09-03 — Phase ABST implemented; ALL pre-freeze bars PASS; ARCHITECTURE FROZEN for V7

Induced control-state abstraction built per prereg bb52137 (src/arc_intervene/
abst.py + abst_mocks.py + scripts/abst_eval.py; ctrl.py untouched as the V6
artifact). Implementation lessons this pass: attribution must snapshot the
action target's PRE-value (post-update reads made options unexecutable);
LEVELUP-step re-init diffs must be boundary-tagged, never action statistics;
clock lamps flipping in lockstep fake MOVE translations (autonomy check before
MOVE emission); interact verbs need per-target fire experiments; composition
chains must survive the WIN exception; re-transformation into a KNOWN mode
colour must still emit the Z key; reachability is a requirement satisfied by
mode-switch producers, not a context predicate. Gates: 17/17 PASS (legacy 6 +
G1-G5 invariants; classifications 100% correct on ResetRestore/ModeGate; 29x
compression on PosFlood; ModeGate 2-level WIN @212 with deliberate depth-2
composition). V6 diagnostic replay (bookkeeping only): seal correctly
persistent+reset-restored; 14 abstract states vs 1,335 raw (95x). FROZEN at
6a3b906 before V7 receipt; V7 gate frozen in prereg (GO WIN<=8k + composition
+ <=100 abstract states + <=20% re-execution; stretch <4k). V7 is terminal for
agent research regardless of outcome.

## 2026-09-03 — V7 blind gate: NO-GO; AGENT RESEARCH ENDS (absolute terminal rule)

Frozen phase-ABST agent (6a3b906) on heldout V7 (commitment cba161d2...) at
8,000 budget: no win, 0 levels, 446 resets, 12 timeout GAME_OVERs, no reward
channel. What transferred: state abstraction held (14 abstract states vs 236
raw; V6's position flooding did not recur); 3 persistent+reset-restored
variables and 1 reversible identified with converse checks; 8/11 options
certified in <=8 fires; both gates traversed; target cell stood upon. What
failed: the load-bearing RARE transition ((2,8) 8->9: 4 fires in 285 visits,
enabling condition unlearned - plausibly a slow 2-bit counter phase) never
reached the certification floor, so the planner never owned it and the
candidate winning conjunction was never attempted; the stall-reset policy
thrashed (57.3% re-executed prefixes, mean episode 17.9). One agent-internal
classification error ((1,1) fast counter bit) was caught and corrected by the
analyst converse check in the frozen report. Bars verbatim -> NO-GO. Per
prereg bb52137's absolute terminal rule: no V7 patch, no V8, no relaxation -
the agent research line is CLOSED. Final line score across blind gates:
V5 GO CONFIRMED (composition), V6 NO-GO (abstraction diagnosed), V7 NO-GO
(rare-transition certification/exploration frontier exposed). The project now
returns to consolidation and writing with V5 as the terminal positive result
and V6/V7 as bounded, well-instrumented negatives.

## 2026-09-03 — LLM-as-latent-abstraction-proposer: NO-GO; idea closed on evidence

Frozen spec (8386241: packet/DSL/trigger/verifier/baseline/metrics) then ONE
V7 retrospective (b76b264). Result: the factorisation-failure trigger correctly
never fires - the single existing variable (1,1) alone predicts all three
downstream effects with perfect precision in the collected evidence (seal-write
2/2 vs 0/283; gate-10 entry 169/169 vs 0/1211; gate-11 entry 72/72 vs 0/4);
the joint ((1,1),(1,2)) tuple adds nothing and is dominated by the complexity
penalty; the whole DSL space is 10 combinations, exhaustively enumerable, which
upper-bounds any proposer including an LLM. The real V7 gaps were (a) the rare
seal-write (2 masked events) sat below the certification floor and (b) the
architecture cannot express variable-conditioned passability (enterable is
per-(mode,value), not per-control-state) - neither is a proposal-generation
problem. LLM-abstraction idea CLOSED; findings banked as paper material (the
remaining frontier is targeted rare-event experimentation + state-conditional
reachability, both deterministic). No new phase; consolidation/writing resumes.

## 2026-09-03 — Phase ACTV implemented; ALL bars B1-B9 PASS; frozen pending future prereg

Active-controllability layer built per prereg a13be5e on top of the frozen ABST
representation (actv.py; abst.py/ctrl.py untouched). Implementation lessons:
null visits and blocked entries at known-enterable values are load-bearing
NEGATIVE evidence (without them no hypothesis can form passively); an object-
translation reading of a change must not erase its cell-variable reading
(consumed MOVE cells keep vstats - this also fixed the V7 (1,1) internal-ledger
class error); hypothesis tie-breaks should prefer testable (reversible/
autonomous) variables over persistent ones; a frontier-exhausted agent must
retry the STALEST experiment, not replay an identical decayed trajectory
(determinism aliases hidden phases). Results: T1a WIN@238 (4 deliberate trials,
depth-4 chain), T1b WIN@409 (2 trials, clock-window waits), T2 zero false
contexts, T3 WIN@145 with entry_cond ((1,2),4) adopted and condition-switch
routing, T4 WIN@186 across forced resets, T6 decoy bounded; reexec 4-11%
everywhere; full 17-gate ABST regression green; V7 diagnostic replay: seal
candidate ranked 1 with hypothesis (1,1)=2, gate-10 condition (1,1)=2 adopted
from passive evidence. Per prereg this phase requests NO blind game; a future
blind gate needs a further frozen preregistration.

## 2026-09-03 — V8 blind gate: NO-GO (terminal); the phase closes on a methodological finding

V8 bundle received (commitment cd0c0d70…4000f2 logged in runner 92a35dc before
interaction; selftest PASS; source sealed throughout). One 8,000-call run of
the verbatim frozen agent 6159f2e: no win, 0 levels, 648 steps + 7,352 resets.
After the single GAME_OVER at call 656 the agent livelocked: experiment
launches with hypothesis None counted "deliberate trials" (293,728 of them,
zero executed attempts) and claimed progress without consuming actions,
starving explore; 7,343 consecutive no-op resets burned 91.8% of budget.

What the blind analysis established (full converse checks, frozen in
heldout8-blind-report.md, commit d50b19b, BEFORE reveal): action map R/U/L/D;
(1,1) an autonomous 1→2→4 phase cycle; entry rule "value-10 cell (7,5)
enterable iff (1,1)=2" adopted by the agent and analyst-confirmed 25/25;
single-event persistent+reset-restored writes (2,7) 8→9 and (8,8) 12→15; the
agent's four "reversible" cells rejected as avatar-colour masking artifacts
(likely the (1,1)→7 flicker breaking unique-avatar identification).

Two findings matter beyond the verdict:

1. EVIDENCE RETENTION, not evidence acquisition, was the binding capability
   failure this time: the trace contained a perfect discriminating pair for
   the (2,7) write (null visit at clock=4, write at clock=2, 8 calls apart)
   and the condition was UNLEARNABLE because pre-success negative evidence is
   only attached to already-existing options. Active certification had
   nothing to establish (hypothesis None) — one design decision upstream of
   everything ACTV was built to do.

2. The prereg's bugfix-rerun path was attempted and is CLOSED honestly: three
   minimal spec-conformant repairs of the livelock all fail frozen bar B3
   (one also B6). Diagnosis: B3's pass at freeze was coupled to the
   accounting bug (phantom launch-counts fired the decoy decay that muted the
   false candidate); with honest accounting, active confirmation establishes
   the false context before each fire and entrenches it — the frozen
   falsification rule (3 in-context FAILURES) can never fire against a device
   that always eventually succeeds in-context. So the frozen agent never
   robustly had the T2 anti-false-context capability, and under the ACTV
   prereg's own stop rule the phase would not have qualified for a blind
   request. Rerun precondition (all bars re-pass) unmet → run 1 stands.

Gates verbatim: GO fail (no win); PROMISING fail (0 certifications, 0
compositions) → NO-GO. Terminal rule of e028d14 engages: no patch, no V9, no
threshold moves. actv.py verified byte-identical to 6159f2e; rejected patch
archived as results/iv/heldout8_bugfix_v2_rejected.patch. Awaiting user
ground-truth grading; then consolidation/writing.

## 2026-09-03 — Phase CONTR: bounded contrastive affordances; verdict SIMPLE CONTRAST BASELINE IS ENOUGH

User mandate reopened research on exactly three post-V8 opportunities
(negative-evidence memory, contrastive experiments, actuator discovery).
Prereg 0b7f1d5 frozen before implementation; contr.py (d5ba4ab) copy-extends
the frozen V8 artifact. ALL bars pass: C1–C9 on the new T1–T8 suite, C10 full
ABST+ACTV regression, C11 baseline sweep. Key mechanism validations:

- FalseCorr (V8/B3's structurally-unfalsifiable false context) now passes BY
  MECHANISM: one deliberate converse trial (fire with the suspect toggle at
  its other value) succeeds out-of-context, rejects the hypothesis, and the
  out-of-context success feeds succ_ctx so the frozen req() self-cleans.
- T8 (V8-replica: candidate observed once then sealed forever + GAME_OVER):
  WIN via the open route, zero phantom trials, 98% of env calls real steps -
  the livelock class is structurally excluded (trial-iff-attempt, no-attempt
  is not progress, watchdog, sum(trials)<=steps halt assert).
- T4 (true clock, rare 3/24 window): entry condition adopts with full
  converse (2/2 vs 10/10) and the new wait-based routing retry drives levels
  2–4 deliberately (wait_routes=3) - V8 gap #3 closed.
- T3 actuator: when the phase variable does get autonomous-classified, C-ACT
  replicates the tile-touch twice, promotes advance-edges as producers, and
  the winning chain composes them.

C11 verdict (mock-tuning note: T4 window hardened to 3/24 and 4 levels, and
its gate aligned to the displayed frame, to make the wait-routing bar
dischargeable - recorded here per the prereg's re-freeze rule): the full
scheduler ties the simple comparator on 7/8 games and LOSES on T3 (1285 vs
507 actions over 4 levels) - its trial overhead delays the win enough to
trigger the very autonomy misclassification its actuator mechanism then
rescues; the simple configuration never enters the trap. Recommendation:
SIMPLE CONTRAST BASELINE IS ENOUGH - keep C-NEG + one converse trial +
C-ACCT safety + wait-routing (these fixed everything V8 exposed), drop the
queue-3/runner-up/pair-escalation/cond-promotion elaborations (never load-
bearing; conds adopted only vacuously) and leave C-ACT off by default.

Known upstream defect (out of scope per mandate §23, recorded): pre-election
avatar trail contaminates mhist (line ~457 observe), creating phantom
"reversible" variables near the start cell - the exact artifact class behind
V8's four false internal claims; lives in the frozen ABST perception layer.

## 2026-09-03 — CONTR frozen in the simple configuration; V9 blind prereg

Per the C11 verdict, the frozen canonical agent is ContrAgent(simple=True)
(run_contr default flipped; full scheduler retained in code, off by default,
unrecommended). The complete bar suite re-run IN THIS CONFIGURATION: C1–C9
ALL PASS (C3's actuator-mechanism clause discharged by the full-mode run and
re-scoped in simple mode to the capability itself — WIN with the phase
advance in the winning chain and zero C-ACT trials; disposition recorded, not
silent) and C10 full ABST+ACTV regression ALL PASS, including FalseCorr by
mechanism. V9 blind-gate prereg committed before any bundle exists; V5–V8
declared contaminated (V8's trace was CONTR's design evidence). Awaiting a
fresh independently authored V9 bundle + commitment hash.

## 2026-09-03 — V9 blind gate: NO-GO (terminal); mechanisms held, adoption rule cracked

V9 bundle (commitment d4c0bfd9…12ffb logged pre-run; selftest PASS; source
sealed). One 8,000-call run of frozen CONTR simple config: no win, 0 levels,
49 timeout GAME_OVERs (150-step limit). Structural health was NIGHT-AND-DAY
vs V8: 99.3% real steps, 7 attempt-tied deliberate trials, zero phantom
trials, zero accounting violations, no livelock — the V8 failure class did
not recur. The mechanisms fired: 13 null signatures retained, 3 spurious
contexts ACTIVELY rejected by converse trials, gate-12 passability
((1,2)=11) adopted and analyst-confirmed 97/97 vs 66/66 with one deliberate
wait-route, (9,8) unconditioned write certified 23/23.

The two live failures, both precisely localized (frozen report 266d0a1):
1. WRONG CONTRAST ADOPTION: (3,7) 14->15 is truly a conjunction (entry
   (1,1)=4 AND (1,2)=11; 2/2 vs 63/63 with both single-conjunct converses in
   the trace). The frozen rule took the most-recent minimal-diff failure
   context, ignored in-context nulls ALREADY IN ITS OWN STORE that refuted
   the single-variable hypothesis ((1,1)=8), and simple-mode accepted after
   one converse trial. Missing piece: an in-context-null consistency screen
   before adoption (would have forced the pair immediately at zero extra
   action cost — the evidence was already stored).
2. NO GOAL GRADIENT HANDLING: with zero levelups/reward ever observed,
   exploit stayed empty, zero novel-state compositions were attempted, the
   right chamber was never visited with the device set, and re-execution
   drifted to 37.1% across 49 identical timeout episodes.
Also: gate-13 is a two-VALUE window ((1,1) in {2,3}) — inexpressible in the
single-value entry-cond formalism; and the pre-election avatar-trail
artifact produced four phantom 'reversible' cells again (known upstream
defect, out of frozen scope, now seen in V8 and V9).

Gates verbatim: GO fail, PROMISING fail (novel-state comps 0; reexec 37.1%;
the one contrast-resolved condition incorrect) -> NO-GO. Terminal rule
binds: no patch, no V10. Awaiting user ground-truth grading; then
consolidation/writing per the terminal rule.

## 2026-09-03 — Submission 55969638 (v11) scored 0.10: NEW BEST external score

The F61 explore-first prelude (F55 manager + ARC_GOAL_EXPLORE_FIRST=1, kernel
v11) scored 0.10 on the hidden set — above the 0.09 random scaffold for the
first time, and 5x the explicit agent's 0.02. Small delta (~one game) so
stability unknown. User approved today's daily slot; direct submit returned
"0 submissions remaining" (rolling/day-boundary quota), so a scheduled
replicate of the identical kernel v11 is queued for the quota reset
(stability check of the 0.10; no new packaging risked). Comparator ladder
now: v0 heuristic 0.09, v1 smoke 0.00, v7 0.06, v5/v9-explicit 0.02, v6
uncapped 0.02, v11 explore-first 0.10.

## 2026-09-04 — V9 ground truth revealed and graded; daily submission held per user

Commitment verified (d4c0bfd9…12ffb). NO-GO stands. Grading of the frozen
report (user + trace verification): gate-12 rule CORRECT; gate-13 two-value
window CORRECT; wait-route mechanism CORRECT; 18->19 unconditioned CORRECT
(a deliberate decoy); (3,7)=MARK conjunction ((1,1)=4 AND (1,2)=11 at entry)
CORRECT incl. both single-conjunct converses; null-before-success retention
CORRECT; wrong-single-adoption diagnosis CORRECT (real architecture failure);
three spurious-context rejections CONFIRMED meaningful.

TWO ANALYST ERRORS, owned: (1) "colour-6 cells inert" WRONG - the 6-tiles
are the remote actuator toggling (1,2) (verified post-reveal: 426/426 mode
toggles on 6-entry steps, 0/7,516 elsewhere - deterministic); (2) "(1,2)
autonomous" WRONG - it is manually controllable via the 6-tiles. Shared
root: neither the frozen simple config (C-ACT off per C11) nor the analyst
pass attributed REMOTE effects to interactions; the agent's actu table had
the 100%-share evidence and every C-ACT trigger condition was met - the
mechanism was simply disabled. Ground truth also reveals 16->17 LATCH
(requires MARK set AND mode=0) and colour-20 exit; the level-1 chain was
toggle mode -> gate 12 -> MARK at beacon phase -> gate 13 window -> toggle
back -> LATCH -> exit. New analyst invariant: every "autonomous" claim needs
an interaction-attribution converse check (not just far/rate).

Sharpened problem statement (user): evidence is often already present; what
is missing is (a) consistency-based rule selection against retained
negatives, (b) remote action->state effect discovery, (c) goal-directed
composition, (d) set-valued window expressibility. Daily v11 replicate
submission STOPPED before firing per user direction (task killed pre-23:00Z;
slot unused today; 0.10 result stands as best).

## 2026-09-04 — Phase CONS complete: all bars pass; V9's failures repaired on V9's own trace

Prereg 7e23a49, implementation 2eb2f38. The four mandated mechanisms all
land, and N8 (bookkeeping-only replay of the revealed V9 trace) shows each
V9-graded failure fixed on the exact data that exposed it:
- CONS-SCREEN: both wrong singles for the MARK device are rejected against
  stored negatives WITHOUT trials, and the surviving hypothesis is the
  ground-truth conjunction ((1,1)=4 AND (1,2)=11) at the entry frame.
- CONS-ACT (on in the canonical config, value-level signatures): the
  colour-6 -> mode actuator attributes at 426/426 (share 1.0, zero
  interaction-free changes).
- CONS-SET: gate-13's two-value window {2,3} is adoptable.
- CONS-GOAL: U4 (V9 level-1 replica: toggle -> mode gate -> conjunction MARK
  -> window gate -> toggle back -> LATCH -> exit) is WON in 1,124-4,047
  actions under a 150-step timeout; the standing-progress frontier crossing
  (spend rare persistent progress on reachability BEFORE local
  re-measurement) was the 8x lever.
Three deeper defects found and fixed en route: visit evidence must snapshot
the ENTRY frame (departure-frame scrambles conjunctions under variable visit
lengths); the null store must evict by LOWEST SUPPORT (LRU discarded the
screen's best negatives); the stalest-retry fallback had made the frontier
stage unreachable since ACTV. Two dispositions recorded (G3 depth ->
discharged by B1/U4; U4 write-clause -> discharged by U2's composed device
chain). One perception observation for a future phase: autonomous-cell value
collisions can alias device writes into phantom MOVE translations (found via
a mock; V9's author avoided it with disjoint palettes).

OPEN FRONTIER (next mandate's candidate): deliberate cross-level chain
REASSEMBLY fails under a fast deterministic clock - phase-aligned firing is
parity-locked (closed grid walks have even length, so a fixed-cell wait
samples one parity class of a period-even clock, and a deterministic agent
repeats the same parity on every retry: 10/10 confirm trials missed the
phase identically). Needs predictive phase timing (the agent already holds
the successor map) or parity-breaking wait primitives. Deferred per the
bounded-scope rule; U4's 2-level variant is the ready-made test.

## 2026-09-04 — A/B workbench experiment: PROMISING BUT NOT ENOUGH; branch not opened

Frozen comparison (prereg 0a8a9db, refreeze 8ae4c63, final commit above):
F60 scientist vs evidence-workbench, same qwen3.8:27b/params/budgets, three
completed pairs (ChainLevel skipped per user instruction; pilot banked
separately). Both arms 0 levels everywhere. A reproduced the F60 dc22
confabulation exactly (click->T4-progress exit theory, no null test). B
never confabulated anywhere and produced the only mechanism progress of the
experiment (CondPassage: crossed the conditional gate, evidence-grounded
notes), but stalled at perception on the other two tasks; its python tool
degenerated into 19 near-identical whole-trace dumps - fresh-context turns
cannot build on prior analysis. Verdict: PROMISING BUT NOT ENOUGH - ONE
DESIGN GAP: cross-turn analysis persistence. No refactor; production agent
untouched; LLM remains out of all gated paths.

## 2026-09-04 — Variant C (persistent workspace): early stop; local-Qwen workbench CLOSED

Prereg 1845860. The single tested gap (cross-turn analysis persistence) was
fixed and verified in vivo: 60% of C's analytical calls built on persistent
workspace objects, repeat-refusals eliminated B's 19-dump pathology, wall
time dropped. Capability did not move: 0 levels, C/CondPassage strictly
worse than B (mover/action map never resolved), C/RemoteToggle interpreted
its own avatar's motion as "swap operations" and never touched the actuator
tile. Decisive negative: in 28 python calls the model never once used the
one-line counterexamples()/remote_effects()/record_hypo affordances
documented in every prompt (mover() 9x was its only instrument use). Per the
frozen early-stop rule dc22 was not run. Verdict: MODEL LIMIT REACHED -
CLOSE LOCAL-QWEN WORKBENCH. Banked positives stand: workbench arms produced
zero confabulations across every run while F60 reproduced its dc22 false
narrative; evidence-grounded observation is real but non-generative at this
model scale. No production-agent changes; LLM remains out of all gated
paths. A future revisit would need a materially stronger model, not another
harness layer.

## 2026-09-04 — Model-triage screen: packet rescues both models; gpt-oss:120b selected

8-snapshot frozen screen (graded moments from V7/V8/V9/dc22/CondPassage/
ChainLevel; rubrics committed pre-run). qwen3.8:27b: 6/8 correct WITH the
proactive evidence packet - the same model that made zero such judgements
inside three agent harnesses; its one dangerous failure is the dc22 null
test (rejects the true drift hypothesis against its own counterexample
data). gpt-oss:120b: 7/8, zero unsupported claims, cleanly solves the null
test and the conjunction; one efficiency miss (S4 mass-repetition design).
The decisive reframe: A/B/C failed on evidence ASSEMBLY, not judgement -
"the model receives answers, not tools" is the architecture. Verdict: CLEAR
MODEL UPLIFT - gpt-oss:120b is the proactive-hybrid controller candidate
(fits Spark at 65GB, ~30s/decision). Next per mandate: smallest
proactive-hybrid controller test; no full refactor.

## 2026-09-04 — Proactive hybrid: early stop, no action-level gain; idea closed on this evidence

Prereg 5b19793. The thin bridge (CONS -> packet -> sparse gpt-oss ->
directive) behaved exactly as designed - 0 spurious calls on solved tasks,
authority intact, zero unsupported judge claims - and still added nothing:
DecoyForest identical to CONS (triggers never fired), ChainLevel2 WORSE
(0 vs 1 level; 10 calls, none HIGH VALUE; cross_12 repeated 6x without
memory of its futility). Structural lesson, sharper than the verdict: packet
judgement converts to capability only where the binding constraint IS a
judgement bottleneck. Our current failure inventory contains execution-layer
gaps (parity-locked phase alignment) and solved mechanisms - not judgement
gaps. The model-screen result (packets rescue judgement, gpt-oss 7/8) stands
unrefuted but unconverted. Open honest question for any future revisit:
does a TRUE judgement-bottleneck diagnostic exist for this domain, or does
the deterministic line's frontier already cover goal inference at mock
scale? dc22-class games (click actuators) remain outside the substrate's
action space - a substrate gap, not a judgement gap. No new mechanisms
added anywhere; all bans respected.

## 2026-09-04 — Gap analysis: click channel is an integration gap; parity is local; submit-first with one integration

Root causes pinned. Parity-lock: mechanism and condition fully represented
(MARK pair known, req correct); the executor cannot request arrival at a
cell under a chosen temporal residue - closed walks are even, deterministic
retries repeat the parity class; a route-length-modulo/odd-insertion
primitive is the missing piece; observed on exactly ONE synthetic. Click
gap: cons.py excludes aid 6 in all three action-enumeration sites, while
twins.py (the IV line's own env layer) already supports ACTION6 with
coordinates and arc_action_economy has a full proven ClickMixin (pointer,
coupling, clickability, click-death learning) that won r11l/vc33/lf52
externally. The scientific layer simply never enumerates the channel: pure
integration, broad external relevance (multiple public/hidden games are
click-based). Common abstraction ("world state x execution context") is
descriptively valid but implementing it as one mechanism now would be
over-general. CONS/IV line has NEVER been externally measured. Decision:
ONE SMALL ENGINEERING INTEGRATION (click channel into CONS via existing
plumbing, as generic parameterised touch experiments - no new science) THEN
SUBMIT; parity/residue deferred (fails the >=2-distinct-failures bar).

## 2026-09-04 — v11 replicate disclosure + v12 CONS-C SUBMITTED (first IV-line external test)

Disclosure: the Sep-3 v11-replicate submission (55995262) was ACCEPTED at
22:39 UTC despite the CLI printing "0 submissions remaining today" (the
message means the slot was consumed by that very submission); the scheduled
retry I stopped was redundant, and my report that nothing went out was
wrong. Result: v11 replicate scored 0.10 - the explore-first score is
STABLE across two identical-kernel runs.

v12 SUBMITTED (56013636, PENDING): CONS-C, the first external measurement
of the IV/CONS deterministic-scientist line - null-evidence contrasts with
consistency screening, converse trials, remote actuator attribution,
conditional + set-valued reachability with wait-routing, standing-progress
frontier, and the newly integrated click channel; CPU-only kernel v12,
packaged-path smokes green on r11l (clicks) and cd82 (arrows). Comparators
pre-registered: random 0.09, v11 explore-first 0.10 (best, replicated),
v6 explicit 0.02.

## 2026-09-05 — Model-confound audit: v11 vs v12 use NO model; difference is purely architectural

Mandate: before any architectural tests, verify whether v11 and v12 ran
different underlying models, and treat model choice vs architecture as
separate experimental variables.

Audit of the shipped artifacts (not memory):
- v12 (kernel v12, ae674d0, submission 56013636): ships
  arc_intervene/{__init__,twins,consc,kaggle_adapter}. Zero model/LLM/network
  code (grep over shipped modules: only the phrase "world model" in comments).
  Kernel metadata: enable_gpu=false, enable_internet=false, no dataset.
- v11 (kernel v11, d6e7baf, submission 55969638, scored 0.10): ships
  arc_action_economy/{__init__,nav_agent,click_control,program_control,
  goal_agent}. goal_agent.py CONTAINS a dormant F55 LLM-escalation hook
  (XM_LLM = os.getenv("ARC_GOAL_LLM")=="1", default URL localhost:11434
  ollama, qwen2.5:7b-instruct) — but the v11 notebook run cell sets only
  ARC_GOAL_EXPLORE_FIRST=1, never ARC_GOAL_LLM, so the hook is off; and it
  could not have fired anyway (internet off, no ollama server in the rerun).

Verdict: NEITHER submitted agent uses any model, reasoning setting, prompt,
or inference parameter. Both are deterministic CPU-only Python. The mandated
controlled comparison is degenerate: arm 1 (v11 original config) and arm 2
(v11 with v12's model config) are byte-identical programs, since v12's model
configuration is "none" — same as v11's. Arm 3 (v11 architecture + gpt-oss)
is materially the already-run proactive-hybrid experiment
(results/goal_probe/hybrid/FINAL.md): sparse gpt-oss judgement over
deterministic evidence packets, NO action-level gain; and the model screen
(results/goal_probe/model_screen/GRADING.md): gpt-oss:120b 7/8 vs qwen 6/8
judgement on frozen snapshots — better judgement that did not convert,
because the binding gaps are execution-layer.

Frozen baseline for all subsequent primitive / world-model / graph /
Dijkstra / min-cut / adaptive experiments: MODEL-FREE deterministic CONS-C
(consc.py @ 155945e, simple=True). Model-free earned this empirically:
every LLM arm closed with no action-level gain, and both external
measurements (v11 0.10, v12 pending) are the model-free line. Any v11/v12
score difference is architecture (+ the v12 queue-inversion adapter), not
model. The behavioural instrumentation list (unique-action count, entropy,
coverage, transition diversity, first-progress/commitment latency, revisit
rate, hypothesis persistence, evidence-conditioned behaviour change) is
banked for the v11-vs-v12 ARCHITECTURAL comparison, where it measures the
real variable.

## 2026-09-05 — Gating correction: LNX (LLM-native explore-first, iteration 1) built, verified, ablated

Mandate: an LLM must be an operational, causally influential part of the
agent from now on; audit the current solution, build the smallest genuine
LLM-native explore-first, prove causal influence, compare to v11.

AUDIT (blocking issue confirmed): the intended-next-submission solution
(v12 CONS-C) invokes no LLM anywhere in its executable path; v11's F55
hook was present but disabled (flag unset) and unfirable on Kaggle
(localhost ollama, internet off).  Model-free candidacy is closed per
mandate.

DEPLOYABILITY RESET: competition page "Upgraded accelerators" — RTX 6000
(96GB, g4-standard-48) machines added to the ARC-AGI-3 pool; GPU notebook
<= 9h, internet off, freely-available pretrained models allowed.  Ship
path for big models exists (dataset staging already proven with
qwen2.5-3b in the v1-v4 line).

MODEL BENCH (real LNX packet, temp 0, 2 reps): qwen3.8:27b (Qwen3.5-27B
Q4, think=false + format=json) 12s/call, 2/2 valid JSON; gpt-oss:120b
20-32s/call, 4/4 valid via regex extraction (format=json breaks gpt-oss —
cannot disable thinking); gpt-oss:20b unreliable (2/4 broken under
format=json, variable latency).  All three converge on the same directive
on the bench packet.  DEFAULT MODEL = gpt-oss:120b (7/8 frozen-screen
judgement vs qwen 6/8; deployable on RTX 6000); qwen3.8:27b first
alternate (fastest, schema-enforced JSON).

LNX (src/arc_action_economy/lnx_agent.py, subclasses GoalAgent):
v11 phenotype inherited (explore-first prelude forced on, F54 probe
machinery, policy); from prelude completion the LLM is consulted in-loop
(first consult immediately, then every 150 steps, <=10/game): evidence
packet (F55 packet + progress + ALL prior consults with measured
outcomes) -> strict-JSON directive {clicks|click_colours|press|explore|
policy} -> deterministic legality/bounds compilation -> directive actions
PREEMPT the policy via the probe queue -> per-action changed-px
verification -> outcomes fed to the next packet.  Ablations hold all
machinery constant: ARC_LNX_MODE=llm(default)|random|frozen|off.

ADAPTIVE CHECK (gpt-oss:120b, temp 0): same observation block, two
histories -> different interpretations AND different directives (null
history -> spatial click sweep incl. out-of-bounds cells the compiler
drops; colour-4-VERIFIED history -> colour-targeted plan citing the
verified effect).  PASS.

A/B + ABLATION (cd82+r11l, 1500 actions, seed 0, results/logs/lnx_ab1.log):
  arm     cd82 lvl/score  r11l lvl/score  cd82 cover/trans/revisit%/lvl@
  off      1/6  0.02       1/6  1.88       557/ 838/62.5/920   (v11 control)
  frozen   1/6  0.02       1/6  1.88       557/ 838/62.5/920   (== off exactly)
  random   1/6  0.08       1/6  4.76       943/1366/36.5/409
  llm      1/6  0.04       1/6  1.52       962/1413/35.3/611
Causal influence: PROVEN (frozen==off; llm executed 115/77 directive
actions with verified px effects; different action streams; on cd82
coverage +73%, transitions +69%, revisit 63->35%, first level 920->611 vs
control).  Belief revision: real (cd82 consults 1->10: clicks -> explore
-> press discovery -> "action 4 toggles a hidden mode" [correct] refined
and retested; r11l: responsive-colour narrowing, colour-2 inertness).
Task-level gain: NOT established — every arm completed exactly 1 level
per game; efficiency mixed; the random-directive ablation captures much
of the exploration benefit (any bounded injected diversity helps cd82).
v11 exploration preserved (prelude byte-identical; off arm reproduces
control behaviour).

BOTTLENECK: the directive vocabulary is exploration-only.  The LLM forms
correct mechanism hypotheses but has no exploit channel — no goal
formation, no routing to targets, no verified-primitive reuse — so
hypotheses cannot convert into level completions.  SMALLEST NEXT
EXPERIMENT: add an exploit directive that invokes the deterministic
goal/route machinery (LLM names the target/sequence; Dijkstra-class code
executes), test on cd82 whether the mode-toggle hypothesis converts.

No Kaggle submission (per mandate).  Kernel packaging of LNX (staged
weights + offline inference server in the rerun) is the open engineering
item before any external measurement.

## 2026-09-05 — LNX iteration 2: exploit directive; verdict WEAK SIGNAL (conversion works, progress doesn't yet)

Mandate: smallest exploit capability; test whether LLM judgement converts
into progress beyond injected diversity.  Added ONE directive:
{"type":"exploit","sequence":[ids or [x,y] clicks],"repeat":r,"predict":
"levelup"|"change"} — verbatim macro, deterministic legality/bounds
compile, 20-action cap, early stop on level-up, abort if first pass
inert, per-attempt prediction check reported back in the next packet.
Gated by ARC_LNX_EXPLOIT (arm C = 0 is byte-identical to iteration 1).
Unit tests: compile, levelup-stop, inert-abort, packet feedback ALL PASS.
Level source fixed to latest.levels_completed (self.level is stale while
the queue drains).

MATRIX (cd82 seeds 0/1, 1500 actions; + D on r11l; results/logs/lnx_ab2.log):
  arm            levels s0/s1  score s0/s1  first-level s0/s1
  A off           1 / 0        0.02 / 0.00     920 / -
  B random        1 / 1        0.08 / 0.49     409 / 172
  C llm explore   0 / 1        0.00 / 0.01       - / 1068
  D llm+exploit   1 / 1        0.05 / 0.02     524 / 887
  D r11l: 1 level, 4.76 (matches random's best; C was 1.52 in ab1), lvl@19,
  revisit 15% (lowest measured).

CONVERSION CHAIN (D_s1 cd82, consults 5-10 all exploit, all deliberately
re-using action 4): c05 toggle-only predicted change -> NOT CONFIRMED ->
c06 REVISED (toggle + click) -> CONFIRMED -> c07-c10 refined to "only the
FIRST click after a toggle changes the board", 5/6 predictions confirmed,
abort machinery fired once.  Deliberate mechanism re-use, prediction
verification, and evidence-conditioned revision ALL WORK.  Levels gained
by exploit blocks: 0 — every cd82 level-up came from the deterministic
policy phase.

VERDICT: WEAK SIGNAL.  Judgement-to-action conversion is now real
(hypotheses execute, predictions verify, plans revise), but LLM-selected
exploitation produced no progress advantage: random directives (B)
matched or beat C and D on levels, first-level latency and score at equal
action budget.  The confirmed mechanism (mode-toggle px changes) is not
goal-relevant on cd82, and NOTHING IN THE PACKET says what IS: the
evidence representation carries no level-up attribution (what the agent
did in the window before each level completed), so the LLM cannot aim
exploitation at progress-producing mechanisms.  Bottleneck has MOVED:
exploit channel -> goal-relevant evidence.

Failure modes: (1) exploit sequence ambiguity on click games — r11l
attempt compiled 0 actions (ints are action ids; model meant clicks);
(2) consult starvation under carry (D_s0: only 5/10 consults — carry
guard blocked the rest); (3) temp-0 run variance across seeds is large
relative to arm effects (C: 0 vs 1 levels).

NEXT SMALLEST TEST (needs mandate): add LEVEL-UP ATTRIBUTION to the
packet (the last ~10 action signatures + board delta before each level
completed — pass_tab already records the winning move; probe_dump
machinery exists), so exploitation can target what actually advanced the
game.  Secondary: disambiguate exploit clicks ({"click":[x,y]} form).

## 2026-09-05 — LNX iteration 3 (level-up attribution): verdict FAIL, with a precise new failure mode

Question: is goal-relevant evidence the missing bridge?  Answer: NO — the
LLM used the attribution exactly as intended and still could not convert.

MATRIX (A/B/C/D x seeds 0-2 x cd82+r11l, 1500 actions,
results/logs/lnx_ab3.log): total levels IDENTICAL across arms (5 each of
6 runs).  Mean official score: A 1.34, B(random) 1.95, C(llm no-attr)
1.39, D(llm+attr) 1.16.  Only arm A ever reached 2 levels on r11l (s1,
6.07) — the deterministic policy, not the LLM.  D's worst case (r11l s1
0.55 vs 4.76 elsewhere): exploit replays consumed budget.

WHAT D ACTUALLY DID (the interesting part): the attribution worked as
designed and the LLM used it DELIBERATELY — r11l s0: exact replay of the
attributed final click(36,20) x3, then x5, then the full attributed
10-click window verbatim, 6 exploit attempts, all predicting levelup;
s1/s2 same pattern with their windows.  15/15 levelup predictions NOT
CONFIRMED, 0 further levels.  The failure mode is now precise:
SUPERSTITIOUS LITERAL REPLAY.  The attribution presents the pre-levelup
window as coordinates; the hypothesis class the model forms is "this
exact sequence causes level-up"; literal coordinates do not transfer to
the next level's state; and after refutation the model revised its
RATIONALIZATION ("perhaps needs repetitions/buildup") but re-issued the
SAME plan (same sequence in c5,c7,c8,c10 of s0).  It discovers real
mechanisms (colour-5 -> colour-10 shifts), identifies the progress-
proximal trace, but cannot abstract "which PROPERTY of the final click
mattered" from one example.  cd82 additionally showed consult starvation
at its worst: D_s0 deferred=1023 blocked attempts (carry task), so
attribution there was barely consulted.

Conversion ladder: (1) real mechanism discovered YES; (2) progress-
proximal correlate identified YES; (3) exploited into another level NO.

Direct answer: NO — LLM reasoning with goal-relevant experience still
contributes nothing beyond random exploration diversity (B >= D on every
aggregate).  Three iterations, same outcome vs random.

Smallest next intervention (needs mandate; both address the OBSERVED
failure): (a) STATE-RELATIVE ATTRIBUTION — describe each window click by
the properties of its cell (colour, remaining-count-of-that-colour
before/after, last-of-its-colour flag) so the inferable class is "click
the remaining colour-X cells", not coordinates; (b) REFUTED-REPLAY
REFUSAL — the compile layer rejects an exploit sequence identical to one
whose levelup prediction was already refuted, forcing plan revision (not
just rationalization).  If a fourth iteration with (a)+(b) still loses
to random, the honest conclusion is that LLM-native control does not
beat this game class's requirements and the deterministic line's
state-relative machinery (CONS options/entry conditions) is the right
substrate with the LLM above it — reassess then.

## 2026-09-05 — LNX iteration 4 (state-relative attribution + refuted-replay refusal): WEAK SIGNAL; mandatory reassessment triggered

MATRIX (same arms/seeds/games as ab3; results/logs/lnx_ab4.log):
  levels: D 7 > C 6 > A 5 = B 5.  Mean score: D 3.52 > C 3.29 > B 1.95 >
  A 1.34.  Paired D vs B: wins 2 cells, ties 3, loses 1.  Decisive cell
  r11l s2: A 0 levels, B 1, C and D BOTH 2 (11.50, L2 at step 80).

BOTH FIXES WORKED AS MECHANISMS:
- Abstraction shift is REAL on r11l: hypotheses moved from iteration-3's
  coordinate replay to class/adjacency rules ("click a background
  colour-5 cell adjacent to a colour-10 cell; colour-0 clicks create
  colour-10 cells") — exactly the transfer-shaped form the srel evidence
  was designed to license.
- Refusal guard: 4 replays rejected; every post-rejection consult
  proposed a materially different plan (new orderings, colour-0 reset,
  switch to colour-10 accumulation); iteration-3's budget-collapse cell
  is gone (all D r11l >= 4.76).

BUT THE CONVERSION STILL DID NOT HAPPEN: 16 executed levelup-predicted
exploit attempts, 0 confirmed; no exploit block produced a level
anywhere.  Causal decomposition of D's aggregate win: r11l s2's two
levels both fell BEFORE consult 2 — the only LLM influence was consult
1's "explore" choice at s3 (LLM-selected exploration, not exploited
abstraction); cd82 s2's D>B is B harming itself (0 levels vs
deterministic 1) while D's consults were starved (deferred=1023).  On
cd82 the srel evidence did not separate goal mechanisms from timers
(model still built an "exact 10-press pattern" theory + "clear colour-12"
— colour 12 is plausibly the budget display).

VERDICT: WEAK SIGNAL.  Direct answer to the mandate question: NO — the
LLM does not yet contribute progress BECAUSE of state-relative
abstraction; the abstractions form but never convert.

MANDATORY REASSESSMENT (per mandate, after 4 iterations of
raw-evidence->abstraction prompting all <= random on conversion): stop
this line.  The LLM's demonstrated strengths across ab1-ab4 are
STRATEGIC (when to explore, what class of experiment, revision after
refutation); its demonstrated weakness is DERIVING executable
abstractions from raw traces.  The deterministic line already owns
state-relative abstraction (occupancy-masked control variables,
options with entry conditions, actuator signatures, certification —
the CONS lineage).  Next architecture to test:
  explore-first prelude (v11, preserved)
  + deterministic state-relative abstraction/world model (earned CONS
    machinery, not CONS revived wholesale)
  + LLM strategic control over a MENU of verified abstractions: the
    packet lists certified options/goals/experiments with stats; the
    directive SELECTS among them (plus explore/policy), rather than
    authoring raw click/press sequences.
Speed constraint: existing goto/BFS routing (no Dijkstra unless exact
routing is genuinely required); bottleneck/min-cut-style analysis only
where identifying critical unlocks beats path optimality.  Control
ablation stays: LLM-selector vs random-selector over the same menu.

## 2026-09-06 — LNX5 (strategic selector over verified abstractions): architecture PROMISING, LLM's marginal value over a trivial rule = zero

MATRIX (V=plain v11 / A=det rule / B=random / C=gpt-oss:120b selector;
identical abstraction+menu+execution machinery in A/B/C; seeds 0-2,
cd82+r11l, 1500 actions; results/logs/lnx_ab5.log):
  mean score: A 5.53 = C 5.53 > B 3.48 > V 1.34
  levels:     A 7 > V 5 = B 5 = C 5
  cd82 levels V 2, A 2, B 1, C 0(!); r11l levels V 3, A 5, B 4, C 5.

TWO SEPARATED FINDINGS (per mandate §5):
1. The deterministic abstraction/certification + selector layer is the
   LARGEST single improvement of the whole programme: V 1.34 -> A 5.53
   (4x) with a 6-line fixed rule as selector and zero model compute.
2. LLM vs random selection (decisive comparison): C > B on mean score
   (5.53 v 3.48), C >= B in 5/6 cells, levels tied.  YES, narrowly — but
   C exactly ties the det rule A on score and loses to it on levels, at
   ~10 LLM calls (~250s) per game vs A's ~0s.

DECOMPOSITION (do not over-credit): every r11l level in EVERY arm fell
by step 51 (one at 137); consults 2-10 (the certified-option
exploitation phase) converted ZERO additional levels in any arm.  The
selector arms' r11l advantage over V is consult 1's tiny perturbation
(2 candidate-test clicks at s3 accelerate the policy's early levels);
C's advantage over B is that LLM/det both choose "test a candidate" on
an empty menu while random often picks worse.  On cd82 (levels from the
policy at s330-1011), intervention has OPPORTUNITY COST: A's
lightest-touch rule kept 2/3 levels, C's reasonable-looking tests +
explore bursts cost it L1 in all 3 seeds.  No LLM-selected verified
option directly caused a level-up anywhere (mandate #14: none).

END-TO-END VERIFICATION (§10): PASS — traces show menu -> LLM decision
-> execution -> stat update -> revised decision ("O2 no longer yields
level-ups, so probe a new colour"); certified options per game 3-8;
entry conditions enforced (invalid ids -> policy, logged).

VERDICT: WEAK SIGNAL for the LLM-as-selector (beats random, ties a
trivial rule); PROMISING for the architecture (abstraction layer + any
sensible selector).  Decisive answer: with machinery held constant, LLM
strategic selection DOES outperform random selection (score, repeatable
on r11l) — but the same advantage is fully captured by a free
deterministic rule, so the LLM's marginal value at CURRENT menu richness
is zero.

BINDING CONSTRAINT (mandate's If-NO diagnostic applies to the margin):
the menu's abstractions saturate — click-by-colour/press-by-id options
exhaust their value in the first ~50 steps of r11l and are irrelevant to
cd82's policy-driven levels.  Selector intelligence cannot matter when
the menu holds nothing that converts.  NEXT (needs mandate): enrich the
menu with the deferred capabilities, testing individually which
amplifies the proven selector layer — (a) richer state-relative
primitives (adjacency/position-class click options, short certified
sequences), (b) graph/transition memory feeding frontier/bottleneck
items into the menu, (c) adaptive decision frequency (consult less when
the policy is progressing — the cd82 lesson).  The selector experiment
re-runs unchanged on any enriched menu (det vs random vs LLM), and the
LLM re-earns its seat only if menu complexity outgrows the fixed rule.

## 2026-09-06 — AB6 enrichment quick-tests (rich primitives / graph memory / adaptive cadence): menu richness does NOT buy the LLM its seat; cadence is the one keeper

Pre-registered LLM-seat threshold: C beats det rule A by >=1 total level
or >=25% mean score, repeatably.  RESULT: NOT MET in any enrichment.

MATRICES (A=det, B=random, C=gpt-oss:120b; seeds 0-2, cd82+r11l, 1500
actions; results/logs/lnx_ab6.log; ab5 references: A 5.53/7lvl,
C 5.53/5, B 3.48/5, plain v11 1.34/5):
  Er rich primitives:  A 5.53/6  B 3.46/6  C 3.97/5
  Eg graph memory:     A 5.53/6  B 3.46/5  C 3.97/4
  Ec adaptive cadence: A 5.53/5  B 3.46/4  C 5.49/5 at 6 calls/game
     (vs 10) and ~40-55% less wall time (99-211s vs 150-330s)

MECHANISMS ALL WORKED; TASK EFFECT NULL:
- Er: adjacency/seq/drain primitives were derived from evidence,
  certified, surfaced and EXECUTED (149 clickadj + 64 seq + 20 drain
  actions across arms) — zero conversions past the early levels; the det
  selector gained nothing either (6 lvls vs ab5's 7).
- Eg: astate=(level, colour-set) transition memory + UNTRIED-here
  annotations + articulation bottleneck note ran; the astate graph is
  2-6 nodes at this abstraction granularity — no bottleneck item ever
  mattered; neither exact min-cut nor proxies earned any cost.
- Ec: consults on {level-up, new certification, 300-step stall} kept
  outcomes equal at ~60% of the calls.  KEEPER (PRIORITY).
- Disagreement metric (shadow det logged at every C consult): 94/150
  consults (63%) diverged — LLM diversifies candidate testing, rotates
  options, explores at stalls vs det's repetitive first-choice — and
  ALL of that divergence was outcome-neutral or slightly harmful
  (cd82 explore choices).  Neither branch of any disagreement found
  anything that converts.

DECISION TABLE: Er DROP (as selector amplifier), Eg DROP (as tested),
Ec PRIORITY.  Smallest supported combination = Ec alone (already
tested); no combo run justified by the combine-only-signal rule.

DECISIVE ANSWER: NO.  The competing hypothesis stands: at this problem
complexity a cheap deterministic selection heuristic is sufficient;
menu enrichment did not widen the LLM-vs-rule gap (it stayed
zero-to-negative through 63% decision divergence).

PROGRAMME-LEVEL CONCLUSION (ab1-ab6): the binding constraint was never
selection intelligence OR menu richness — it is the EXECUTION-LAYER
CONVERSION CEILING.  In 33 runs across ab5+ab6 nothing in any arm
(policy, options rich or plain, any selector) converted r11l L3+ or
cd82 L2+; cd82 L1 itself is fragile (~40% of runs).  Those levels need
deeper mechanism handling (cd82 carry/assign tasks, r11l post-L2
structure) that class-level options cannot express and that lives in
the deterministic policy's territory.
RECOMMENDED LLM ROLE (keeping it operational per standing mandate):
Ec-cadence-gated strategic selector — sparse (~6 calls/game), causally
active, near-zero harm, currently redundant with the det rule; its one
distinctive defensible niche is stall-time strategy when the rule's
list is exhausted.  RESEARCH PRIORITY should move back to the
conversion ceiling, where the Kaggle score actually lives.

## 2026-09-06 — Execution-ceiling attack, phase 1 (cd82 L1): two livelocks fixed with mechanical proof; reliability unchanged at ~60% — residual is chaos + churn-corrupted anchor attribution

Selector research FROZEN per mandate (LLM stays as Ec-gated selector).

WHY cd82 L1 FAILS (trace forensics, 10-seed batteries, mode off = 6/10):
1. PROBE-AXIS LIVELOCK: when no anchor can be learned, the
   characterisation probe loop has no exit (the >=12-probe trust escape
   requires an anchor) — losing runs show 1400+ consecutive 'probe axis'
   steps.  FIXED (F62): evidence-stagnation futility bound (120 probes
   with no growth in slots/moves/vectors/anchors) -> forced discovery
   switch to another mover; full characterisation restart when no switch
   key exists.  Proof: seed 3 escapes at s309 and characterises.
2. PLACEMENT-SWITCH PING-PONG (exposed by fix 1): when the switch cycle
   never reaches an unplaced mover (phantom/unswitchable slot), placed
   movers alternate 'switch towards' forever (2500 observed steps).
   FIXED (F62b): after 16 rounds toward the same unplaced set, drop
   those movers from the assignments, proceed best-effort.  Proof:
   seed 3 now completes L1.
3. RESIDUAL (unfixed, precisely identified): (a) anchor attribution
   corrupted by cd82's ambient churn — some rng trajectories never
   stabilise any anchor (endless probing or fallout to reach-mode
   'no plan: random(safe)' for 1300 steps); (b) carry-task fixation
   ('carry: to member' loops).  These need churn-robust displacement
   attribution (perception-layer surgery, suite-wide regression risk) —
   NOT more control-flow bounds.

RELIABILITY: mode-off 6/10 -> 6/10 (composition changed: s3+s0 win, s2
flips out — outcomes are CHAOS-DOMINATED around a ~40-60% base rate;
single 2-action perturbations at s13 flip results).  >=90% NOT
achievable without the attribution fix.  Candidate architecture
(det+cadence+busy-guard): 2/10 -> 3/10; even one consult's 2 probe
actions reshuffles cd82, so intervention layers structurally cost
reliability on characterisation-fragile games.  Busy-guard added
(carry/switch/path/slots-active defer) — helps r11l stay clean, cannot
recover cd82 parity.

BENCHMARK: frozen candidate on cd82+r11l seeds 0-2 = 5.53 mean —
unchanged vs baseline.  r11l regression: byte-identical rows.  Suite
spot-check (re86 3, tu93 2, tn36 1, lf52 0, wa30 plays): healthy.

cd82 L2 MECHANISM (from winning traces): assign/cover toward the
colour-8 class + the carry/contact task ('carry: to member'); L2 work
is blocked behind L1 reliability and the carry-fixation defect.
CONS-C machinery NOT reused this phase: the defects are in goal_agent's
tracking loops; CONS-C's intervention/actuator-signature machinery is
the right future tool for churn-robust attribution but is welded to the
twins env interface.

VERDICT: WEAK SIGNAL — real defects found and mechanically fixed
(s3 conversion proven), no aggregate capability gain; no new level
anywhere.  NOT ready to spend a submission (mandate bar: new level
capability, not variance).  NEXT BOTTLENECK unchanged: churn-robust
anchor attribution (cd82-class), then carry fixation, then r11l L3.

## 2026-09-06 — Attribution mandate: the churn theory is FALSE; real fixes = wedge escape + evaluation-window reframing; F63 built, falsified, removed

MANDATED DIAGNOSIS OVERTURNED BY MEASUREMENT.  Action-conditioned
frame-differencing census (300 driven steps) + a fully instrumented
failing seed show cd82 has NO ambient churn: the "churn" mass (colours
2/5/15, thousands of px under keys 3/4) IS the mover — a 68-px
colour-{2,15} object jumping 8 cells per press (vec (±1,∓8)/(±8,±1))
over colour-5 background.  Attribution was never broken: the
instrumented failing run characterises 11 movers with coherent masks,
{identity: 1.0} tracking, and correct jump vectors.

F63 (per-arrival-colour shift votes, the CONS masked-effect idea) was
implemented anyway and TESTED: cd82 6/10 -> 6/10 (no gain), tu93
2/9 -> 0/9 (phantom-attribution identity poisoning).  Bisect-confirmed
and FULLY REVERTED.  Negative result recorded: the single global shift
vote is already correct on this suite; extra per-class attributions are
harmful.

WHAT ACTUALLY FAILS on cd82 L1 (trace-proven):
(a) the two F62/F62b livelocks (fixed earlier);
(b) a WEDGED ABSORBING STATE: mover in the death-edge corner, every
    movement key blocked (all poses), level unrecoverable except by
    RESET — which the policy never pressed.  F64: voluntary level reset
    after 150 consecutive fully-blocked moves + >=2 distinct blocked
    keys + 150-step evidence stall, <=3 per level, positional beliefs
    cleared.  Threshold tuning mattered: at 40 (ungated) the reset
    killed winners (2/10); the late-fire evidence-gated version is
    outcome-neutral on winners and rescues true wedges;
(c) mostly: SLOW CONVERGENCE mismeasured by the 1500-action local
    window.  cd82 L1 completion: 6/10 @1500, 8/10 @3000, 9/10 @5000
    (sole persistent loss: s4, a slow non-wedge probe/carry loop that
    evades every honest futility gate).  Kaggle's per-game budget is
    ~200k actions — at deployment-relevant budgets L1 reliability is
    ~90%, meeting the target without game-specific code.

REGRESSIONS (final config = F62+F62b+F64, no F63): none — tu93 2/9,
re86 3/8, tn36 1/7, r11l byte-identical across 3 seeds.

Carry fixation: REMAINS (present in the s4 slow loop; not
attribution-caused).  L2: no progress yet — now unblocked by reliable
L1 at budget.  NEXT: cd82 L2 mechanics (carry/assign interactions),
the s4-class slow loop, then r11l L3.

VERDICT: WEAK SIGNAL on new capability (one genuine new mechanism, the
wedge escape) — but the blind-spot pass the mandate asked for is the
real product: the defect was never attribution; it was two control-flow
livelocks, one absorbing trap, and an evaluation window that
under-measured a working mechanism.

## 2026-09-06 — cd82 L2 BREAKTHROUGH (branch-harness sprint): mechanism found, minimized, falsified, and repeatable across entries

HARNESS: env deepcopy works and is deterministic -> true branch-and-
compare experimentation (scripts/l2_sprint.py, phases A-C12).  ~120
branched experiments total.

DISCOVERY CHAIN:
- C0: 1/12 policy-continuation branches completed L2 -> dissect the
  winner instead of theorising.
- C3/C4 (suffix minimization + prefix bisect on the deterministic
  1185-action winning branch): minimal completing suffix =
  click(47,2)-on-device + press 5; requires the state built in the last
  ~70 actions; every 3-press macro from raw entry DIES (entry is
  lethally close in all directions).
- C5/C6 (falsification forks): position tolerance is HUGE (4 jumps away
  still wins) but every combo whose LAST move is key 1/3 fails and every
  2/4 ending wins, incl. the decisive (2,1)-returns-to-same-cell-FAILS
  test -> not position: POSE.  Box specificity: any cell of device box
  (44-48, core colour 12) works; the other device (9,12) does NOT;
  colour-3 control clicks do nothing.
- C9 (boundary diff): fail-vs-win states have identical censuses; the
  grids show the avatar is SHAPE-SHIFTING — diagonal staircase (fail)
  vs folded vertical bar (win).  Keys 2/4 fold, 1/3 unfold.
- C10/C11 (growth stage): fresh-entry fold+click+5 fails; census
  bookkeeping shows the avatar GREW by ~the 50 colour-0 cells consumed
  (+51 colour-15 px).  The winning branch's post-death-reset tail (74
  actions, incl. intermediate click+press-5 pairs that are ALSO
  load-bearing) is a complete FROM-ENTRY recipe: replayed from fresh
  entry -> +1 level.
- C12 (generalisation): the saved 74-action recipe completes L2 from
  seed 6 and seed 9 entries too -> level layouts are deterministic;
  the mechanism is causal and transfers across entry variants.

MINIMAL CAUSAL RULE (operational): grow the avatar (consume colour-0
cells / intermediate click+interact operations) -> fold it into the bar
pose (last move in {2,4}) -> click the correct device box (the colour-12
-core object at (44-48,2-6); the other device does not work) -> press 5.
Recipe: results/goal_probe/cd82_l2_recipe.json (74 actions).

NEW cd82 CEILING: L1 (policy, ~90% at budget) + L2 (recipe, 3/3
entries) = 2 levels deterministic locally; L3 unexplored.

GENERIC CAPABILITY IMPLIED (integration = next step, not done):
(1) click+interact COMPOSITES — the agent has never coordinated a click
with a subsequent key press; every load-bearing operation in the recipe
is a click->press-5 pair; (2) level-entry macro record/replay (layouts
are deterministic — a once-discovered completion transfers); (3) pose
as a state variable (fold/unfold under movement keys) — currently
invisible to the mover ontology.

VERDICT: BREAKTHROUGH per the sprint bar (L2 completed via a newly
understood mechanism, repeatably, causality shown by falsification).
Not yet integrated into the live agent and NOT submission-ready:
the discovery used local cloning; live play needs the composite-
experiment capability + RESET-retry discovery.

## 2026-09-07 — Breakthrough-loop run closed: final state

CAPABILITIES (all committed through fca5f3a):
- cd82 L1: 10/10 @8000 actions (was ~40-60%) — F62 futility switch, F62b
  ping-pong bound, F64 wedge reset, F68 per-level/death keys-only
  prelude, F70 guarded reset-free attempt loop.  All generic.
- cd82 L2: causally solved in clone-land (locked breakthrough: arm ->
  grow/state -> fold pose -> device click -> interact; 74-action recipe
  converts seed-5/6/9-class entries; oracle macro executor completes it
  LIVE through the standard queue).  Autonomous live conversion NOT
  achieved: L2 entry states fall into classes; the seed-1 class converts
  0/18 clone attempts and 0/12 continuations — per-class rediscovery
  needed, which random attempt cycling cannot supply within budget.
- tu93: attempt loop recovers the line's all-time best 5/9 (31.92) on
  seed 2 (deterministic-repeatable; other seeds 2/9).
- r11l L3: 0/24 branches @3000 — no random toehold; needs directed
  discovery.  r11l L1/L2 preserved exactly (1.88/6.07/0.00).

LOCKED BENCHMARK (6 games x 3 seeds, 4000 actions, mode off):
  means 3.69 / 4.68 / 8.28 (avg 5.55); levels 8/8/10.
  Per-game: re86 3 lvls ~14.2 stable; tu93 2-5; tn36 1 all seeds;
  cd82 1 (efficiency ~0 at this lens); r11l 0-2; lf52 0.
REGRESSIONS: none in the final config (r11l/tn36 breakage from
  unguarded F70 found and fixed same-day; suite spot-checks clean).

FALSIFIED THIS RUN: RESET-based attempts (destroy policy progress);
  attribution-corruption theory (F63 reverted); dryness-gated triggers
  (fire during healthy characterisation); fixed-coordinate recipe
  transfer to all entry classes; random toehold on r11l L3.

SUBMISSION ASSESSMENT: the candidate (LNX5 mode-off deterministic core;
  Ec-gated LLM present in architecture, inert without a local server)
  carries broad generic reliability gains over the 0.10 v11 baseline —
  livelock/wedge/prelude fixes apply to every key-mover game in the
  hidden set, macro memory replays completed levels after deaths, and
  the attempt loop adds level conversions on tu93-class games.
  CONSEQUENTIAL DECISION FOR THE USER: ship deterministic-only (small,
  low-risk, CPU kernel like v11/v12 — the LLM path stays in the code
  but cannot run without packaging a model), or first package
  gpt-oss:120b (RTX 6000 + staged weights; heavy engineering, no
  measured score benefit in ab5/ab6).  Recommendation: deterministic
  submission now, LLM packaging only if a judgement-bottleneck
  reappears.

REMAINING BOTTLENECK: per-entry-class mechanism discovery at level
  scale (cd82 L2 classes, r11l L3) — the clone harness solves instances
  offline but the live agent lacks an online equivalent (RESET-replay
  state reconstruction + directed per-class experimentation).

## 2026-09-07 — AUTONOMOUS cd82 L2: first genuinely new live level capability

The full breakthrough-loop cycle closed: clone-discovered mechanism ->
minimised -> falsified -> generalised -> LIVE, with two live conversions.

CHAIN THAT CONVERTED IT (each step forced by a falsification):
1. C19 progress-signal search on the "unsolved" seed-1 entry class:
   5/24 attempt-style branches convert (policy 0/24) — the class was
   never unsolvable, the probes were wrong.
2. C20-C22 minimisation: 90-action winner = arm(5) + ~80 wander +
   pose move-2 + click the (47,3)-class device + press 5 — the SAME
   causal rule as the seed-5 class.  Decisive falsifications: pose
   moves 1/3/4 fail where 2 wins; device (10,8) alone fails where
   (47,3) alone wins; and the (47,3) device DOES NOT EXIST at level
   entry — it appears during the wander phase.
3. Live-gap diagnosis: F70 compiled sweep targets at ENQUEUE time
   (pre-wander, device absent) -> two-phase attempts (sweep compiled
   from the current grid at execution time).  Still 0/10: the wander
   also mints new tiny colour classes (8/9/11/14) that displaced the
   device class from the 2-rarest targeting, and the pose x target x
   interact cross-product blew the action cap before reaching the
   winning combo.
4. _ci_sweep restructured to the clone-proven grammar: ONE rotating
   pose per sweep (pose persists across clicks), then [click, interact]
   pairs over per-component representatives of the FOUR rarest
   colours.  1+2T actions covers every target per pose.

RESULT (battery v9 = auto8, 10 seeds x 8000 actions, mode off, no LLM
needed, no clone, no coordinates): cd82 L2 completed autonomously on
seeds 1 and 6 (2/10); both L2 windows end click(46,4) -> press 5 — the
device-commit grammar executing live.  L1 9/10.
REGRESSIONS: none — r11l 1.88/6.07/0.00 exact (s1's L2 recovered),
tu93 2/9, re86 3/8, tn36 1/7, lf52 0/10.

The queued v13 Kaggle artifact (tag v13-queued) is untouched; this
capability (commits 12712f3 + this one) is the NEXT submission's
candidate delta.  NEXT TARGETS: raise the 2/10 rate (pose/target
coverage per attempt), then cd82 L3 and r11l L3 via the same loop.

## 2026-09-07 — F71 10-seed result + failure taxonomy

Battery v9 (identical seeds): L2 2/10 (s0 NEW by-design conversion — two
clean appearance fires; s1 held; s6 lost its former lucky win). L1 9/10.
Regression: clean (r11l 1.88/6.07/0.00 exact; tu93/re86/tn36/lf52
historical).  Failure classes (F71-aware audit): s2,s3 = A0-true (0
blink steps in 5-6k L2 steps: the device NEVER appears — blink likely
action-conditioned, these trajectories never induce it); s7,s8,s9 = A1
(blinks occurred — 3/12/83 steps — but the watcher never fired: hunting
gate not yet active / queue busy / single-step freshness threshold);
s6 = A2 (fires missed the windows); s5 = B/C boundary (3 fires DURING
blinks but the clicked new components were other classes — single-step
freshness cut the device cells out of the target list); s4 = no L1.
NEXT smallest fixes implied: accumulated-new targeting (new-since-last-
fire, not single-step fresh) kills A2+B/C; watcher active whenever at a
level with blinks (drop the hunting gate) kills A1; A0-true needs the
blink INDUCER (why do arm/wander actions cause the device to appear in
some trajectories and not others).

## 2026-09-07 — NEW GAME MECHANIC (A0-true resolved): device appearance is INDUCED by clicking the existing device

Hypothesis (from C19 ingredient list): something in the winning attempt
generator induces the blink.  C23 (seed-2 zero-appearance entry, 6
programs x 3 branches x 600 steps): policy / random moves / arm+moves
NEVER induce (0/12); programs containing clicks on entry colour-12
components induce (full generator 3/3 at s84-177).  C24 falsification
(4 variants x 4): click12only 4/4 at s5-47 (fastest); click12+5 4/4
slower; 5only 0/4; click-non-device control 0/4.
VERDICT: clicking the ENTRY device induces the transient device;
clicks alone suffice; class-specific.  A0-true was never mysterious
non-appearance — those trajectories simply never poked the device.
RULED OUT: time-based blinking; movement/arm-conditioned appearance;
interact-driven appearance.  Grammar extracted: POKE existing
rare-class devices (induce) + F71 WATCH (respond to appearance with
pose+click+interact).  Next: F72 poke integration after battery v10
verifies F71v2 alone.

## 2026-09-07 — C25: the completability condition is the SPAWNED OBJECT'S POSITION; arm is a hard prerequisite; pose-2 universal

C25 (seed-2 class, armed variant): induction spawns an ~84-cell
colour-12 OBJECT at an rng-dependent location; with EARLY ARM (press 5
first — without it 0/8 convert), pose-2 + ANY device-class click + 5
converts 4/8 — and conversion tracks WHERE the object spawned
(right-side spawns convert in both click-target modes; mid-board never)
— the click target is irrelevant once armed+posed.  RULED OUT: click
location as the completer; unarmed conversion; poses 1/3/4 (all
conversions pose 2, matching every earlier class).  REVISED GRAMMAR:
arm early -> poke device footprints (spawn the object; respawn = new
location, so retry-induction is a strategy) -> on substantial
materialisation (>=20 cells), pose-2 + click + interact.  Live update:
fire threshold >=20 accumulated cells (kills poke-echo chasing that
exhausted the 30-fire cap), pose priority (2,2,4,1,3), cap 60.
Battery v11 in flight.

## 2026-09-07 — STOP CONDITION D: the cd82-L2 conversion model is falsified as incomplete

C27 decomposition (fresh rng bank): full arm+induce+pose2+click+5
converts 0/6 — the identical recipe that converted 4/8 (C25) and ~6/16
(C26) under other rng banks.  No ingredient ablation matters at 0/6
baseline.  Therefore the model "arm + spawn + pose-2 + click + interact
(+ right-side spawn)" is NOT sufficient; a hidden state variable set
stochastically during the induction wander governs conversion.
ESTABLISHED (still true): arm necessary (0/8 unarmed); pose-2 favoured
(all conversions); induction mechanic real (clicks on device footprint
spawn the ~84px object 4/4; controls 0/4); object respawns/relocates
same-life; click target irrelevant at conversion.
FALSIFIED: spawn-location sufficiency (x35-47 spawns fail in some
cycles); per-cycle conversion stability (~37% was a small-sample
artefact of favourable rng banks).
UNTESTED PRIME SUSPECT: the AVATAR'S POSITION/STATE at commit time —
never controlled in C25/C26/C27 (the pose move leaves the avatar
wherever the wander ended); the original seed-5-class rule had
avatar-in-template-region as the readiness condition, and rng-bank
sensitivity is consistent with wander-endpoint dependence.
Live batteries pinned at 2/10 through v11 (fires abundant, 60-211 per
seed) — consistent with a low true per-cycle rate once the favourable-
bank illusion is removed.

## 2026-09-07 — HIDDEN COMMIT PAD: avatar position at commit is CAUSAL (paired intervention); the pad is a fixed, entry-invisible level location

Stage 1 (C28, 20 cycles, 4 banks, recipe unchanged): pre-registered
template-region test NEGATIVE (converters d=11, failures 7-12,
overlapping).  Perfect separator in the same data: ALL converters
committed with the avatar at exactly (42,49); every failure elsewhere.
Stage 2 (C29 paired intervention, matched rng cycles, only avatar state
changed): natural 0/10, nav-to-(42,49)+pose2+commit 7/10, nav-away
0/10 — incl. 4/4 in the formerly 0/24 bank.  CAUSAL.  Nav-depth
control: same 7/10 at 14 jumps (misses 701/802/804 are not
reachability).  Relational test: spawn-centroid 0/10; below-centroid
converts only where it coincides with (42,49) -> the pad is ABSOLUTE
for this level and INVISIBLE at entry (pure background in the entry
frame).  Completed causal chain for cd82 L2 (seed-2 class):
  arm (press 5 early) -> poke device footprint (spawn object) ->
  navigate avatar to the hidden commit pad -> pose-2 -> click -> 5.
Cross-bank replication: banks 700/800/1000.  Residual: 3/10 cycles
still fail with everything controlled (left-side spawns x18-24 in 2 of
3) — one more factor for those, likely spawn-position interaction.
NOT yet coordinate-free: how the pad is identified without discovery
remains open (candidates: transient visibility during blinks, level
geometry, or live systematic pad-search via nav x commit sweep).
v14 remains blocked; live policy unchanged per mandate.

## 2026-09-07 — Pad-acquisition loop closed at STOP CONDITION D: no viable acquisition model at current observables; F73 gated off; v11 config restored (with an incidental r11l gain)

C32 cue test: the pad has NO pre-commit observable (pure background;
the only signal is the followed object arriving there during a
successful approach).  Geometry: nothing structural at the location.
C33: the spawned object FOLLOWS the avatar (centroid tracks within 2-3
cells) — conversion is a DELIVERY of a carried object to an invisible
zone.  C34 clone tile-search: 4/12 conversions at ~54-60 actions but at
SCATTERED tiles (incl. (10,10), contradicting nav-away 0/10 on other
cycles) — location remains partly a correlate of an uncaptured
per-cycle factor.  F73 live tile circuits: battery v12 = 1/10 (worse
than v11's 2/10) — gated off (code preserved, unverified).
FALSIFIED ACROSS THE PROGRAMME: pre-commit visible cue; structural
derivation; fixed-location sufficiency; tile-search viability at
current understanding.  The conversion is governed by internal game
state none of our observables capture (candidates for a future pass:
hidden counters over interact events, induction click identities,
object-internal state).
FINAL CONFIG: v11 machinery (arm/poke/watch/fire), F73 off.  cd82
2/10 L2 stable; regressions clean; r11l aggregate IMPROVED (s0 2
levels 12.83, total score 17.6 vs 7.9 historical at equal levels) —
the watcher machinery incidentally converts r11l L2s.

## 2026-09-07 — r11l L3: NEW GAME MECHANIC (stop-condition B) — a budget/conversion economy, causally mapped

Baseline (10 seeds, 6000 actions): 5/10 reach L3 within ~100 steps,
then ZERO progress in ~5900 L3 steps each.  R1 branch search: every arm
suffers a death per ~20-35 steps, no anomalies.  R2 one-action grid
from clean entry: NO single action kills — the deaths are BUDGET
EXHAUSTION: colour-0 (n=76) is a per-life action budget; every action
drains >=1 cell, expensive clicks (colour-6: 13, some colour-0/15
clicks: 7-13) drain more; zero budget = death.  R5a: death RESETS level
progress (one-life constraint).  Conversion pipeline mapped: colour-10
clicks convert 10->1 (+9..+20 ones, -11..-22 tens); colour-1 clicks
remove whole 1-components (sometimes ADDING 1s via neighbour
conversion); colour-6 (exactly 2 cells) is an expensive transformer
({0:-13, 1:+5, 10:-2}).  R4: full class-1 clearance achieved within
one life (2/4 runs, component-targeted clicking) — NO level; colour-3
drops as a side effect (60->37).  R5b: clear-then-click-6(+5) — no
level.  L2's completions (srel windows) were positional background
clicks — L3's economy is a NEW mechanics family for this game.
OPEN: the L3 goal predicate (what the budgeted economy must achieve);
candidates: multi-class clearance beyond 1s (3? 14/15?), a specific
conversion state, or a positional goal under budget pressure.

## 2026-09-07 — r11l L3 round 2: colour-3 goal FALSIFIED (it regenerates); adjacency-kill operator discovered; exact-60 death boundary observed

R6: null programs (40 presses) drain 43 budget — presses cost ~1.075;
colour-3 is NOT action-clocked.  Operator costs: most clicks ~1.1;
colour-0 self-clicks ~2.1; 14/15 variable to ~2.6.  R7 paired
adjacency test: click 1-ADJACENT-to-3 removes 3s (4/4, to -13);
1-nonadjacent removes ZERO (4/4) -> ADJACENCY-KILL operator:
click(1 adj X) removes adjacent X-group at ~1.1 budget.  R8 (random
adj targeting): all runs die @60 with ~40 threes left — infeasible.
R9 (largest-component targeting): d3 oscillates +3/-3 — REMOVED 3s
REGENERATE (net ~0); every run dies at EXACTLY step 60 (R8 too),
suggesting a fixed per-life action limit at L3 distinct from the
colour-0 count (R4's lives varied 30-80 under different click mixes —
limit may be min(60, budget-derived)).
PRE-REGISTERED HYPOTHESIS VERDICT: colour-3 reduction/elimination is
NOT the goal — it cannot be net-reduced (regeneration) and partial
reduction produces no progress signal.
NEW MECHANICS (stop-B): adjacency-kill; 3-regeneration; exact-60
boundary.  Revised frame: L3 resembles a defence/entity game (mobile
regenerating 3s, converters, a 2-cell colour-6 entity, hard time/budget
limit) — goal candidates: survival-to-time, protect-something, or
kill-the-colour-6-entity (untested via adjacency-kill).

## 2026-09-07 — r11l L3 round 3: hard 60-action lives; click-history-dependent invisible hazard; all observable death models falsified

R10 (cost regimes): EVERY arm dies with abundant budget (bg-clicks @25-31
with ~50 colour-0 left; 1-clicks @19-22 with ~55) — budget-death
FALSIFIED; colour-0 drains ~1/action regardless (a clock display, not
the killer).  R12 (prefix replay + no-op padding): every padded life
dies at TOTAL ACTION 60 exactly (prefixes 0-12 all die at 60) — a HARD
60-action per-life horizon is real; and the captured run's 13th click
kills mid-prefix — instant-kill clicks exist alongside the horizon.
R13: the killer cells are SAFE as first actions (static invisible mines
FALSIFIED).  R14: killer cell safe after 12/19 no-ops (deterministic
(cell,time) hazard field FALSIFIED) — the kill requires the PRECEDING
CLICK SEQUENCE: our own clicks construct/move an invisible lethal
state.  Survival to the 60-boundary produces no transition (no goal
signal from survival).
STATE OF THE LEVEL MODEL: lives = min(60 actions, first contact with a
click-history-dependent invisible hazard); goal predicate still
unidentified after rounds 1-3 (clearance goals falsified; colour-6
untested via adjacency-kill — no 1-adj-6 states arose naturally).
META: second game in a row (after cd82 L2's commit pad) whose decisive
variable is INVISIBLE.  The programme-level lesson is hardening: the
suite's later levels are governed by hidden state that pixel-census
observables cannot capture; the next architectural asset should be a
click-consequence memory (per-click delayed-effect bookkeeping) or an
equivalent hidden-state probe, which is a directional decision.

## 2026-09-07 — HIDDEN-STATE OBSERVABLE BREAKTHROUGH: the r11l L3 hazard is a per-ZONE click counter (4 tolerated, 5th kills)

A3 minimisation of the 12-click lethal prefix (R15): exactly FOUR
clicks are necessary — (29,50),(47,62),(56,52),(43,54); the other
eight are irrelevant (timing-preserving no-op substitution).  R16:
the minimal 4 + killer = death; ORDER-INDEPENDENT (6/6 permutations);
and FOUR COMPLETELY DIFFERENT lower-band cells (ALT4) + killer = death
-> not cell identities but a ZONE COUNTER.  Fifth-click map: lethal at
(25,57),(30,55),(50,58),(20,50),(40,60),(25,50); safe at (10,57),
(25,30),(57,25),(32,40) -> hidden zone approx x in [20,56], y >= 50.
LATENT RULE (minimal, coordinate-free as a FEATURE): a hidden region
accumulates the agent's click count; visually identical clicks become
lethal when the region's count reaches 4 (the 5th kills).  Non-zone
clicks do not advance the counter (8 interleaved non-zone clicks in
the original prefix were irrelevant).
HELD-OUT PREDICTION: the zone model derived from the 4 necessary cells
correctly predicted 6/6 fresh lethal probes and 4/4 fresh safe probes.
This retro-explains the "random" early deaths (5th zone-click timing)
and the click-history dependence (the counter IS the history).
GENERIC PROXY (A4): per-region interaction counters since level entry
— exactly the compact causal-history feature family the architecture
lacked.  Cross-game transfer probe (cd82) and live encoding (F74) are
the next steps; colour-6 side branch not yet run (hard-capped).

## 2026-09-07 — F74 EVENT MEMORY: stop-A achieved (hidden-state rule LEARNED from experience, 11/12 held-out); safe-life partial; hazard #2 outside current feature families

F74 (src/arc_action_economy/f74_memory.py): every click aggregates into
multi-scale buckets (tiles, row/col bands, halves, board; plus
entity-relative near-class buckets); after deaths, modal clustering
finds (bucket, count) pairs constant across >=3 deaths and never
reached in safe lives -> rules "region R tolerance N".  NO game
coordinates, thresholds or prefixes encoded.
VALIDATION (R17): from 10 self-generated experience lives (7 deaths),
the learner recovers EXACTLY the ground-truth rule (bottom row-band,
tolerance 4) + one sub-band refinement; held-out prediction on the
R16 ground truth: 11/12 (7/7 lethal recall, one conservative boundary
false-positive at the zone's x-edge - rectangle abstraction limit).
Noise control matters: pooled-constancy failed (deaths have mixed
causes); modal clustering with support>=3 and c>=4 is the working
learner.
SAFE LIVES (R18): guarded play survives to the 60-action horizon in
7/20 lives vs ~1/5 unguarded — the FIRST full-length L3 lives of the
programme; the remaining deaths are a SECOND hazard whose death
profiles do not cluster under rectangle NOR entity-relative count
buckets (falsified for radii d2/d5 over classes 1/3/6/14/15) — a
mechanism outside count-of-clicks families (candidates: temporal
patterns, pairwise interactions, moving-entity contact).

## 2026-09-07 — r11l L3 round 5: colour-6 test → STOP-B, world-model revision (R19–R30)
Mandate step 2 (capped colour-6 A/B/C test) produced a novel transition on the first replication and
was escalated to full dissection per the stop clause. Findings (all clone-controlled, BASE md5-stable
across processes):
- The two colour-6 cells are CORES of two entities: a colour-14 diamond (27,15) and a colour-15
  diamond (44,37). "Colour-6 = 2-cell transformer" is dead.
- Colour-1 cells are TRAILS/routes, not pellets: they connect the 14-entity to 3-ringed stations
  (14/15-cored diamonds at (34,9),(39,16),(23,21),(37,34),(52,40) + hidden 0-ringed station (14,16)).
  Clicking the 15-core lays a dotted 1-route across the board toward the 15-entity (10→1 where it
  crosses the colour-10 field).
- STARVATION CLOCK, not hard horizon: eating trail crumbs REFILLED the budget clock (0:+11 in one
  action). The "hard 60-action per-life horizon" (7d29d40) is falsified as stated — it is the
  starvation limit of a non-eating life. (Stop-E co-triggered.)
- Station clicks toggle 12-cell rings 3<->0 (two-state select mechanic, uniform over all stations).
- Movement is click-caused (move/bg-click controls null) but the snake-like head/tail dynamics are
  not yet fully modelled; greedy drives toward the 15-entity stall at chebyshev 14 at the 10-field
  edge; carving 10→1 did not unblock.
Open: exact movement semantics; goal predicate (reach-15-entity vs visit-stations vs 0-ring station).
F74 v1 untouched (frozen per mandate). Phases R19–R30 in scripts/r3_sprint.py.

## 2026-09-07 — r11l L3 SOLVED in clone (R31–R58): RTS unit-control grammar
L3 completed for the first time (lv 2→3, R58). The level is a unit-command game:
- UNITS ("sheep") = 12-cell diamond-ringed cores, colour 14 (ours, 4 of them) and 15 (2, other player's
  — also orderable). Ring colour shows selection: 3 = unselected, 0 = selected. BASE always has one
  pre-selected unit (L3: (14,16); L4: (23,20)).
- CONTROL: click a core (or its ring, chebyshev ≤2) = SELECT (no movement, toggles rings). Click open
  ground = ORDER: the selected unit relocates to the clicked cell in ONE action. Orders have a range
  cap (~32 chebyshev) and silently fail in other unmapped conditions (failed order = selection ring
  does not move; costs 1 fuel). Clone-tested candidate orders with jitter are a robust executor.
- GOAL (proven causal): move all six units into the colour-matched post-diamond PENS in the south
  (14-pen ~(55,53), 15-pen ~(34,57)); order clicks near parked units re-select instead of ordering,
  so pen slots must be pairwise ≥3 apart. Completing the sixth unit fired the level-up.
- The 14-entity "dog" (6-core in a filled 14-diamond) obeys separate physics on ground clicks:
  mv = pull(click−head) − pull(tag−head), tag := click; pull per-axis, ~d/4, cap ±3 (R44 table).
  It is NOT needed for the goal.
- FUEL = colour-0 column at x=0 (63 cells): drains 1 per ineffective click only; effective
  moves/orders free... mostly. Death at 0 = the old "60-action horizon" (falsified as a timer).
- FALSIFIED: the e63be58 "hidden-zone click counter" semantics — R54 died at 4 nominal zone clicks,
  R55 survived the same count; the lethal predicate is NOT a plain zone-click counter (F74's learned
  rules were a useful conservative proxy on random play, not ground truth). R54-style placement
  deaths remain unexplained but are dodged automatically by clone-testing orders.
- Colour-1 "trails" = route/ray overlay from entities toward stations; colour-3 rings = unit rings;
  the colour-6 "transformer" cells = entity cores. The entire prior operator vocabulary
  (adjacency-kill, conversions) was surface artifacts of orders/selections. Phases R31–R58.
Next: generalize the executor (unit/pen detection + select-order-verify loop), L4 continuation,
cross-seed reproduction, then live (no-clone) integration for v14.

## 2026-09-08 — Duck-harness reproduction test (architecture reset, Phases 1–3)
Mandate: faithful reproduction of Tufalabs/duck-harness (model-generated Python
analysis/action programs; won ARC-AGI-3 Milestone 1) on our 24-game local set,
vs v11's 13 levels. No hybridisation with v11; no injection of our explorer/menu/
hypmem/menu2/consult/special-cases.
- Phase 1 audit done (12-point map in session): single ephemeral `python` tool;
  sandbox = fresh `python -I -S` subprocess, 14 stdlib modules, no numpy, 30s cap;
  `action(actions)` round-trips to live arcengine game and refreshes preloaded
  state mid-snippet; batching with stop-on-terminal; letter-coded ascii +
  lazy segmentation (components, containment/adjacency, object hashes), raw grid
  hidden; carried "working world model" prompt block, wiped on level-up/death;
  32k context with oldest-block eviction (30 assistant turns persist); temp 0.6
  top_p 0.95 top_k 20 thinking on; engine GAME_OVER auto-RESET by harness.
  KEY: TAAF runs on arcengine==0.9.3 == our offline engine; our
  environment_files/ dir plugs straight in as environments_dir.
- Phase 2: upstream vLLM wheel is x86-only → served with local vLLM 0.17.1
  (aarch64) using flag-identical serve command; ninja was missing (qwen3_5 JIT)
  → installed 1.13.0 (upstream pins same). Exact upstream model
  vrfai/Qwen3.6-27B-FP8 RUNS but decodes at 3.9 tok/s on GB10 (dense 27B vs
  273GB/s LPDDR5x) → every 120s analyzer request timed out, 0 actions/8min.
  DISCLOSED SUBSTITUTION: Qwen/Qwen3.6-35B-A3B-FP8 (official, same Qwen3.6
  generation, MoE 3B-active, same template/thinking/tool format): 25 tok/s solo,
  17/stream at 4-way. Smoke on ls20 8min: PASS all 7 checks (9 python tool calls,
  segmentation-primary, batched action() executed 7 real actions, transcripts
  captured, 1 retried timeout, no unrecovered parser failures).
- Phase 3 LAUNCHED: 24 games (official minus sp80) × 1 pass × 40 min/game
  (matches m2ab arm-A 2400s timeout), concurrency 4, ~4.5h wall-clock.
  Baseline: v11 = 13 levels (m2ab arm A, seed 0, 8000 actions).
  Decision bar: STRONG >=26 / PROMISING 19-25 / FAIL <=18.
  Rig caveat: ~1.1 tool-calls/min per game → far fewer turns than upstream B200;
  a FAIL here must be checked against turn starvation before concluding
  non-reproduction.

## 2026-09-09 — Phase 3 result: Duck 3 levels vs v11 13 (FAIL bucket, compute-confounded)
24 games, 1 pass, 40min/game, concurrency 4, ~4.3h wall. Duck (A3B substitute):
3 total levels (lp85 1, ls20 1, sb26 1), 3/24 games with a level, 1853 actions,
~430k generated tokens, 86 analyzer read-timeouts. v11 arm-A: 13 levels across 9
games. FAIL by pre-registered bar (<=18), BUT the FAIL-branch faithfulness check
shows the reproduction materially differs from upstream: (1) forced model
substitution (dense 27B = 3.9 tok/s on GB10 = unusable; A3B = 17-25 tok/s);
(2) effective compute ~10-20x below upstream B200 rig (~18-24k tokens/game;
turns often 10-20/game; m0r0+g50t burned full budget in pure-analysis loops with
0 actions); (3) 4 games clipped by experiment soft-end; (4) single pass vs
upstream 20. Verdict: the architecture pipeline reproduced faithfully
end-to-end, but the compute regime did not; this run cannot falsify the Duck
architecture claim — it shows generative-action agents are hard compute-bound
and the DGX Spark cannot feed them. Strategic fact: Kaggle's actual GPU
(RTX Pro 6000, ~1.8TB/s) decodes dense-27B FP8 ~15x faster than GB10, and
duck-harness ships its own Kaggle deployment (deploy_kaggle.py + share
notebook + model/wheelhouse dataset sources). Run dir:
duck-harness/experiments/20260908_233646_phase3duck24.

## 2026-09-09 — Kaggle save-run gate: faithful Duck = 17 levels vs v11 13
Ran the UNMODIFIED upstream share notebook (their bundle/model/config: vrfai
Qwen3.6-27B-FP8, 132min/game, 28 concurrent, RtxPro6000) as a private save-run
(kernel raoulbiagioni/taaf-duck-gate v1; no submission). 25 games, 2h12m,
1.65M tokens, 3509 actions. Comparable 24 games (sp80=0): **17 levels across
15 games** vs v11 m2ab-A **13 levels across 9 games**. Mean TAAF score 1.36 vs
v11 local ~1.39 (efficiency-weighted metric ~equal). All games time-capped
(gave_up) — Duck remains budget-limited even on Kaggle.
- Compute-response curve: Spark ~20k tok/game -> 3 levels; Kaggle ~67k -> 17.
- Coverage is COMPLEMENTARY: Duck cracked 9 games v11 never did (lf52 su15 sc25
  lp85 ls20 sb26 bp35 vc33 ka59) but missed 3 v11 games (cn04 cd82 ft09).
  Both get r11l L1 (Duck in 89 actions; also tu93 L2, re86 L2).
- Verdict vs bar: FAIL (17<=18) — the 2x discontinuity does NOT reproduce under
  their own competition config on public games. The "orders of magnitude"
  premise needs revision: the June share bundle is Milestone-1-era; Tufa's
  current 11.04 private leaderboard likely reflects a much-evolved solver
  and/or private-set dynamics, not raw architecture advantage alone.
Outputs: duck-harness/kaggle_gate/output/ (summary.txt, transcripts/, diagnostics.html).

## 2026-09-09 — Forensic 6-game comparison (Duck vs v11): complementarity is SYSTEMATIC
Six parallel forensic analyses (Duck Kaggle transcripts + journal mechanics +
fresh deterministic v11 reruns). Duck wins (lf52/ka59/lp85) all share ONE cause:
v11's closed hypothesis grammar cannot express the mechanic (click->marker
dialogue; edge-triggered panel swap; global color-ring permutation) — v11 scored
0 at 18x the action budget; architectural, not compute. Duck losses split:
ft09 = pure allocation (probe-per-turn at ~95s/action; never amortized probes in
in-snippet action() loops its harness allows; v11 "win" = luck-at-volume,
non-reproducible at 2500 actions); cd82 = allocation + no-reset (discovery cost
~1000+ actions + lives vs Duck's 159 actions and one unrecovered GAME_OVER at
the 100-action timer); cn04 = architectural on Duck's side (right hypothesis in
PROSE, never compiled into enumerable placement search; carried world-model slot
EMPTY 89/97 turns; 3 timer-deaths at ~60s/action) vs v11's compiled F46
void-fill-minus-collision search. Cross-cutting: in all 3 wins Duck used Python
as a PERCEPTION/VERIFICATION instrument, not a planner; in all 3 losses the miss
was execution economics (batching, resets, compiled search), not perception.
VERDICT: real hybrid axis — hypothesis expressiveness (Duck) x action economics
(v11), orthogonal and complementary; NOT unrelated errors. Cheapest single
Duck-pure improvement supported by both failure sets and prior knowledge:
policy/prompt change making the model amortize probes and searches inside one
python call (in-snippet sweeps + self-terminating predicates), plus reset/timer
awareness. Reports in session transcripts (agents a3d632ef/a88238d5/a5b13100/
a4cc5335/a3f5ba5f/ae221be7).

## 2026-09-09 — Duck prompt-only A/B on Kaggle (action economy): BORDERLINE +3
Treatment = control notebook + runtime prompt patch (kaggle_gate/treat_patch.py:
action-economy addendum in system prompt + per-turn reminder; bundle/model/
budgets/games identical). Kernel raoulbiagioni/taaf-duck-treat v1, 2h12m.
RESULT: 20 levels vs 17 (25 games; +2 on the 24-game set), mean score 1.43 vs
1.36. Mechanism engaged hard: actions/turn 2.29->5.42, batched turns 39%->71%,
search-scale turns 310->490, actions 3509->6548. Gains (+9 over 7 games): ft09
0->3 (L1/L2/L3 via 8/7/10-action in-call sequences), cn04 0->1 (11-action batch
at action 19, before the ~75-step timer), ar25/sb26/vc33/sk48/sp80 +1.
Regressions (-6 over 5 games): re86 -2, tn36/ls20/m0r0/sc25 -1 — all from
unbounded nested brute-force loops (tn36 5x2 click sweeps repeated; lp85 5x10x10
nested click search; re86 blind move loops): game-overs 75->133, killing-batch
median 5->11, dead-board time 24.6k->38.6k s. Decision: BORDERLINE -> one
prompt-only refinement (treat_patch_v2: batch size must be earned, <=15
unconfirmed actions/call, no nested retries, abort on no-change/timer shrink,
first death caps batches at 5 until lethal condition known).

## 2026-09-09 — fit_search: first new capability inside the Duck agent
Built duck-harness/kaggle_gate/fit_search_lib.py: generic compiled placement
search (F46 idea, numpy-free, no game constants), injected into Duck's python
sandbox as a preloaded `fit_search(...)` (same injection mechanism upstream uses
for segmentation; still one tool; model chooses target/object/score/budget).
Pipeline: calibrate step vectors (one press per key; object = the shape that
TRANSLATES; HUD noise = cells that change without translating), pose scan via
pose_key with per-pose anchor deltas, static layer, target = largest receptacle
interior (bbox cells enclosed by a structure, any colour) or enclosed bg void,
score = target cells filled - collisions (same-colour overlap = alignment),
lattice enumeration over poses, BFS on the lattice avoiding solids, verified
execution with terminal/blocked stops, compact report.
LLM-free offline test (fit_search_test.py): cn04 L1 completed in 22 actions
(human 29; v11 F46 40-64) with zero cn04-specific values; L2 reaches placement
but needs more (same ceiling as v11); tr87/sk48/dc22/ls20 bow out in 4 actions
("no translating object"). Treatment v3 = v2 prompts + primitive + short usage
addendum (kaggle_treat3/). v2 (batch discipline) still running on Kaggle.

## 2026-09-09 — v2 (batch discipline) = 17 levels: prompt-tuning KILLED
Kernel taaf-duck-treat2 (control + v1 prompts + batch discipline): 17 levels
(= control 17; v1 20), games>=1: 11 (control 15, v1 14), mean TAAF score 1.64
(control 1.36, v1 1.43 — efficiency-weighted L2s on ft09/sb26). Mechanism:
actions/turn 4.50 (control 2.29, v1 5.42), batched turns 70%, game-overs 91
(control 75, v1 133) — discipline cut deaths but not dead-board time (36k s).
Stable signal across v1 AND v2: ft09 (+3/+2), sb26 (+1/+1), vc33 (+1/+1), ar25
(+1/+1) gain both times; ls20, m0r0, sc25, tn36 lose both times (-1 each);
net v1 +3, v2 +0 -> redistribution, not improvement. Pre-registered rule:
KILL (<=+1). Stop prompt-tuning Duck. KILL branch -> smallest justified
Duck + compiled-search-tool hybrid = v3b: CONTROL prompts + fit_search only
(v2's lesson: the action-economy prompts are the source of the regressions, so
the primitive must be tested without them). v3 (v2 prompts + primitive) errored
on Kaggle: cell used Path(__file__) which is undefined in a notebook cell.

## 2026-09-09 — v3b (control + fit_search) = 17 levels, but the capability was never exercised
Kernel taaf-duck-treat3b: 17 levels (= control), mean score 1.43 (control 1.36),
15 games scoring (= control). fit_search was invoked 4 times (cn04 x2, sp80 x2)
and ALL returned no_translating_object_found. Root cause = MY interface bug: the
model passes object_color='W' (Duck exposes only letter codes; numeric ids are
hidden by design) while the primitive matched numeric grid values -> filter
rejected everything before any search. The model's second cn04 call (target =
hole cells from ascii, object 'W', pose_key='SPACE') is exactly the winning
invocation offline once letters are accepted (cn04 L1 in 22 actions). Fix:
_color_id() maps letters via COLOR_CHARS; targets accept [row,col] lists;
addendum says letters. v3c = same experiment with the fix (kaggle_treat3c),
verified: cell exec without __file__, real-sandbox test with the model's call
style. Numbers-only verdict for v3b as run: KILL (+0, zero attribution) — but
it is an invalid test of the capability, not evidence against it.

## 2026-09-10 — v3c (control + fixed fit_search): 10 levels vs 17; cn04 L1 WON by fit_search
Kernel taaf-duck-treat3c: 10 levels (control 17), mean score 0.96, 10 games
scoring (control 15). fit_search invoked 7x in 5 games (ar25, cn04 x2, g50t,
ls20 x2, sp80). ATTRIBUTED: cn04 L1 completed by a fit_search call (outcome
level_completed) — the exact search-structured failure the capability targets;
no control-prompt Duck run ever cleared cn04 L1. Other gains: ft09 +1 (no call;
variance). Regressions (-8 over 8 games: ka59 lf52 m0r0 re86(-2) sc25 tn36 tu93
vc33) — NONE of these games invoked fit_search; the primitive cannot have caused
them by acting. Five Kaggle single-pass runs on near-identical configs now read
17, 20, 17, 17, 10 -> single-pass noise (sd ~3.6 levels) exceeds the +4 bar.

## 2026-09-10 — PRE-REGISTRATION: probe_sweep control-vs-treatment (frozen before any treatment result)
METRIC VERIFIED. Official (docs.arcprize.org/methodology): level = (human_baseline /
actions)^2, cap 1.15; game = weighted mean of level scores with 1-indexed level
weights, max game score = completed-weight fraction; overall = mean of game scores.
Competition client arc_agi 0.9.8 (the Kaggle wheel) == 0.9.9 (local) on
add_level/to_score/card aggregation; TAAF GameRun._compute_final_score matches
arc_agi numerically on 8 trajectories (A-H in session; e.g. one efficient L2 after
a sloppy L1 = 13.6 vs three levels at 3x baseline = 4.4). Multiple plays: arc_agi
groups runs by game_id and takes MAX per id, but the competition clone set gives
each of the 110 runs its own id (k000..k109), so the leaderboard number is the
MEAN over runs — identical to TAAF's per-pass mean. Our per-run means: 1.36,
1.43, 1.64, 1.43, 0.96 (sd 0.25). Conclusion: TAAF score is the objective; levels
are secondary. Thresholds below are on TAAF score.
HYPOTHESIS (population-level): June-Duck's execution weakness can be improved by a
selectively invoked compiled primitive that enforces a discipline the model states
in prose but does not reliably execute — here, disciplined probing.
CONTROL: faithful June-Duck bundle (vrfai/Qwen3.6-27B-FP8, 132 min/game, 28
concurrent, RtxPro6000), share notebook unmodified except bm.n_passes = 3.
TREATMENT: control + `probe_sweep` preloaded in the python sandbox (segmentation-
injection path) + a usage note in the system prompt. No other prompt changes, no
fit_search, no v11 code, no game hints.
EXACT probe_sweep BEHAVIOUR (kaggle_gate/probe_sweep_lib.py): probe_sweep(
candidates, max_actions=30, stop_on_effect=False, ignore_cells=None). The model
supplies candidates (action names, action dicts, or (row,col) clicks). For each
candidate, in order, once: execute; diff before/after; classify the effect
(none / hud_only / moved(dr,dc) / recolor / appear / vanish / mixed) with changed-cell
count, bbox, top colour transitions; stop immediately on level_completed,
game_over, run_complete, or budget; optional stop_on_effect. Returns rows + summary.
No retries, no candidate generation, no undo, no game knowledge.
POPULATIONS: I = games with >=1 probe_sweep call in ANY treatment pass (game-
level; all passes of that game included). U = the remaining games. T (a priori
structural target class, from the 2026-09-10 LLM-free scan) = the 16 games with no
translating controlled object at L1: tn36 bp35 lp85 r11l vc33 ka59 sc25 sk48 dc22
cd82 ft09 g50t s5i5 sb26 su15 tr87; T' = the other 9.
DESIGN: 25 games x 3 passes per arm (75 runs/arm, one Kaggle session each).
PRIMARY METRIC: TAAF/arc_agi score per run, statistic S = mean over games of
(mean_T - mean_C). SECONDARY: levels per run, statistic L = sum over games of
(mean_T - mean_C) (= levels-per-pass difference); deaths per run; actions per turn.
TEST: game-stratified permutation test (arm labels permuted within game, 20,000
Monte-Carlo permutations), one-sided for S and L. Bootstrap from the 5 existing
runs gives null sd(S)=0.28 (95th pct 0.46), sd(L)=1.9 (95th pct 3.0) at 3+3;
0.19 / 1.3 at 6+6. So 3+3 can only detect large effects (MDE ~0.7 score, ~4.7
levels/pass at 80% power); it is pre-registered as STAGE 1 of a two-stage design.
STAGE RULE: stage 1 (3+3): SUCCESS if p_S < 0.02 and S > 0; FUTILITY (stop) if
S <= 0 or p_S > 0.5; otherwise STAGE 2 adds 3 passes/arm (6+6, ~13h more GPU)
and the final test uses all data at p_S < 0.04 (overall one-sided alpha ~0.05).
CLASSIFICATION (on the final stage): genuine transferable = SUCCESS on S over ALL
25 games AND |I| >= 8 AND S_I > 0 with p < 0.05 AND S_U not significantly
negative (p > 0.2). specialist = S_I > 0 with p < 0.05 but |I| <= 4 or S over all
games not significant. neutral/noisy = no significant S on all games or on I.
harmful = S over all games significantly negative (p < 0.05, other tail) or
deaths per run on I significantly higher than control.
INVOCATION FAILURE: |I| < 5 games or < 8 total probe_sweep calls across the 75
treatment runs -> the primitive is not used; classify as invocation failure
regardless of S.
CAUSAL ATTRIBUTION (per gain/harm, from transcripts): invocation -> effect-table
observation -> changed model behaviour (next plan) -> outcome (level/death), and
actions/turns consumed by calls, deaths inside calls, discoveries (rows with
kind != none/hud_only) and whether a discovered probe appears in the winning
sequence.
STOPPING: control session fails to complete 75 runs -> rerun before treatment;
treatment session defect (patch banner absent, sandbox errors) -> fix and rerun,
partial log kept as _defective.
ABANDON the model-invocable-primitive direction if: invocation failure, OR
neutral on all games AND on I after stage 2, OR harmful. One attractive trace
does not rescue a population-level null.

## 2026-09-10 — probe_sweep built and falsified LLM-free; control (ctrl3) + treatment (treatps3) launched
probe_sweep_lib.py (see pre-registration): one execution per candidate, diff,
classify, stop on level/death/budget, structured rows; generic auto-HUD (cells
changing on >=75% of probes; changes confined to one row/col already hit twice).
LLM-free falsification (expectations declared first, probe_sweep_test.py):
- ft09: 6x6 lattice over the 30x30 target grid -> 36 probes, 12 recolor hits =
  exactly the outer ring of live cells (each toggles a 36-cell block), interior
  inert, zero deaths (Duck control needed 65 min / 26 turns for this).
- cd82: arrows -> mover jump (moved 7,-1) and 201-cell global 'mixed' toggles;
  icon click -> 94-cell recolor; 1-cell timer ticks flagged hud_only after 2.
- cn04 (lethal timer): 100 key probes -> game_over row at probe 75, sweep stopped
  immediately (discipline proven).
- r11l: station click surfaces a 74-cell 'mixed' effect; hidden-zone deaths need
  a click prefix so no death reached (stop-on-death covered by cn04).
Defects found+fixed were in the TEST EMULATION (component-centre clicks miss
live cells) and HUD classification, not the capability definition.
Kaggle: ctrl3 = faithful share notebook with n_passes=3 (raoulbiagioni/
taaf-duck-ctrl3), treatps3 = same + probe_sweep (taaf-duck-treatps3). Both 75 runs.
Pre-analysis correction (2026-09-10, before either 3-pass result was read): the
staged analysis mapped [finished] log lines to passes by completion order, which
is wrong when passes run concurrently. Replaced with benchmark.json game_runs
(final_score, levels_completed, pass index from the solver_analysis_html _p<k>
suffix); deaths = harness auto-RESETs in the run history. Statistics, thresholds
and populations unchanged.

## 2026-09-10 — probe_sweep 3+3 RESULT: stage-1 FUTILITY; genuine invocation failure; direction abandoned
Both sessions VALID (validity_check.py): 75/75 runs each, passes 0-2 complete, no
crashes, patch banner in the treatment log, usage note in 75/75 treatment and 0/75
control transcripts, request errors 1.04/run in both arms.
Pre-registered stage 1 (prereg_analysis.py, 20k within-game permutations):
S = -0.287 (p = 0.72; harm-tail p = 0.28); levels/pass C 16.0 vs T 16.3 (p = 0.48);
mean score C 1.666 vs T 1.379; deaths T-C +9/pass (p = 0.11) -> FUTILITY (stop).
Syntactic invocation |I| = 5 games / 12 calls -> mechanical class NEUTRAL/NOISY.
Invocation audit (every call site read): sc25's 4 hits are a function the MODEL
wrote under the same name, shadowing ours. Genuine: 8 calls in 4 games (dc22 x2,
lf52 x4 in one run, lp85 x1, vc33 x1) -> |I| = 4 < 5 = pre-registered INVOCATION
FAILURE. In 8/8 genuine calls the model wrote `for row in result: print(row)`,
iterating the returned dict's KEYS (one crashed on row['probe']); the effect table
reached the model zero times, and lf52 repeated the identical mistake 4 turns
running. Probes executed (3-20 actions per call); no death or level-up within 3
turns of any call. Interface defect is mine: the usage note said "returns rows
with ..." while the function returns a dict holding them under 'rows'.
Noise on the true metric, 5 faithful-Duck passes (gate, v3b, ctrl3 p0-p2): levels
17,17,15,14,19 (sd 1.95); mean score 1.36,1.43,1.37,1.17,2.46 (sd 0.52).
Secondary: actions/turn C 2.62 vs T 2.86; deaths/run C 1.85 vs T 2.21.
Verdict: the thesis fails at "selectively invoked" for both primitives —
fit_search 7 calls/25 runs (5 games), probe_sweep 8 genuine calls/75 runs (4 games),
though documented in every system prompt. Per the pre-registered rule: ABANDON the
model-invocable-primitive direction. A return-format fix repairs observation, not
adoption, and is bounded to the 4 invoking games; not pursued.

## 2026-09-10 — Search-tree reconstruction: the invariant is FROZEN WEIGHTS; the hidden set is 110 unseen games
External facts established (primary sources): the competition's hidden evaluation is "a
separate, private set of 110 games that your agent has never seen" (half public LB, half
private). Leaderboard (2,947 teams): median 0.28, 1,001 teams >= 1.0, 368 >= 3.0, 18 >= 5,
top 11.04 (Tufa); ours 0.10 = below median. Tufa's milestone-1 writeup: June-Duck 1.60
public-25 vs 1.21 hidden (transfers), no training, "hand-crafting specific tools did not
help", main drivers "better base models and multi-modality", "expect this approach to scale
with ... additional post-training"; their harness ships runtime-LoRA loading. ARC Prize ASTRA
post: frontier model in the same tool/code architecture = 62.7% (standard harness) / 99.9%
(adapter) semi-private, 51.7% fewer actions than humans. Human baseline actions are visible
to agents at runtime (Tufa probe, unclarified).
Our transfer: v11 1.39 public -> 0.10 hidden (x0.07); June-Duck 1.60 -> 1.21 (x0.76). Every
hand-adapted agent (v5/v6/v11/v12) collapsed to the random scaffold (0.09); the public-25
benchmark is valid for unadapted agents only.
Invariant shared by every branch since Aug 30: model weights frozen; all improvement sought
in the scaffold (code, prompts, tools, substrates) designed by us from <= 25 games. The only
weights branch (Aug 19-30) learned per-game DYNAMICS at test time and failed on
prediction != play + memorisation. Never done: cross-game post-training of the deployed
controller. Untouched asset: 178 verified level completions (141 under control prompts) from
11 Kaggle passes of the exact deployed model/harness, 22/25 games.
Next direction (pre-registration to follow): leave-games-out expert iteration (LoRA on the
model's own verified completions from other games), evaluated held-out on Kaggle vs the 4
existing faithful passes; memorisation and prompt-redistribution signatures pre-registered
as "old branch" outcomes.

## 2026-09-11 — PRE-REGISTRATION FROZEN: xgpt cross-game post-training (before any training)
Frozen at 2026-09-11T00:14:10 (PREREG.md sha256 49f6743fa17076f932109033c2b4381fc2f7a3e67c025b713e1e81b665b9f897). Epochs = 1 by the pre-declared
rule (2 if 2*(tokens_A+tokens_B)/tok_per_s <= 12h else 1; dry run 75.3 tok/s, est. 87.29 h for 2 epochs,
peak 72.7 GB). Data sha256: {"examples.jsonl": "9de1611c3b2fc9ef88d0b6ca5bc7fe552ae762a1c940499930c93b1459b54e91", "folds.json": "4181301ac0e242ba9af6436f5dd8fb00af4983e44191b36886a8686a5328302b", "system_prompt.txt": "857c8ec2a28ca976afa2534b5ca546a9c1d5767ed9189cfc2906f246b268ee27", "tools.json": "852308833f0c96180ac171723fd6a3f456048a7891af2424c35d59dec7db9659"}.
Base Qwen/Qwen3.6-27B@6a9e13bd6fc8f0983b9b99948120bc37f49c13e9; deploy vrfai/Qwen3.6-27B-FP8@70462b018261.
Git: kaggle-arc-agi 3a633938b6 (3 dirty entries),
duck-harness 7652836056 (18 dirty entries).
Code sha256 recorded for 12 files in /home/raoulbia/projects-misc/xgpt/frozen_config.json.

Hypothesis. Game-playing competence learned into the deployed model's weights from verified play on
OTHER games transfers to unseen games: a LoRA fine-tuned on the model's own successful level
completions from one set of games raises the efficiency-weighted score on held-out games, relative to
the untuned model, under an identical harness.

Control. Faithful June-Duck (vrfai/Qwen3.6-27B-FP8, Tufa bundle v4, 132 min/game, 28 concurrent,
RtxPro6000): the 4 existing faithful passes (taaf-duck-gate v1 pass 0; taaf-duck-ctrl3 v1 passes 0-2).

Treatment. Same notebook, bundle, model, budgets and games; vLLM serves the FP8 base with
`--enable-lora --max-lora-rank 16 --lora-modules xgpt=<adapter>` and every analyzer request uses model
"xgpt". No prompt, tool or harness change. Two adapters: trA (trained on fold-A games) and trB (fold B).
Each is evaluated on ALL 25 public games x 3 passes in one Kaggle save-run (so each game has 3 held-out
passes from the adapter that never saw it and 3 in-sample passes from the adapter that did).

Data (hashes in frozen_config.json). 141 verified level completions from 9 control-condition Kaggle
passes (gate p0; ctrl3 p0-2; v3b p0; v3c p0; treatps3 p0-2); v1/v2 excluded. Unit = one analyzer block;
successful segment = blocks on a completed level from its last game-over reset (or first block)
through the completing block; blocks calling injected helpers dropped; messages re-rendered under the
faithful system prompt; loss only on assistant messages carrying a tool call; example weight
clip(level_score, 0.1, 1.0); per-game cap 20% of fold weight; max_len 8192 (right-truncated).
Folds (game-disjoint, stratified by faithful-control score, snake order):
A = ar25 cd82 cn04 dc22 ft09 lf52 lp85 r11l s5i5 sb26 tn36 tr87 wa30;
B = bp35 g50t ka59 ls20 m0r0 re86 sc25 sk48 sp80 su15 tu93 vc33.

Training. bf16 Qwen/Qwen3.6-27B (the FP8 checkpoint's base), LoRA r16/alpha32/dropout0.05 on
language-model q/k/v/o/gate/up/down projections, AdamW lr 1e-4, cosine, warmup 10, grad_accum 8,
seed 0, epochs by the rule declared before measuring throughput: 2 if 2 x (tokens_A + tokens_B) /
measured tok/s <= 12 h, else 1. Text-only (grid images are not in the training context).

Metric and test. Primary: arc_agi/TAAF per-game efficiency-weighted score (verified equal to the
competition metric). S_H = mean over 25 games of (mean held-out score - mean control score);
S_T = same for in-sample runs. Within-game permutation test (held-out 3 vs control 4 values per
game), 20,000 Monte-Carlo permutations, one-sided; harm tail reported. Null sd of S_H ~0.354
(bootstrap from 5 control-like passes); minimal detectable effect at 80% power ~0.88.

Verdict (mechanical, evaluated in this order; xgpt/analyze.py:verdict):
1. KILL if harm-tail p < 0.05.
2. KILL (memorisation = old branch 2) if S_T >= 0.75 and S_H/S_T < 0.2.
3. BREAKTHROUGH if S_H >= 0.75 and p < 0.05 and min leave-one-game-out S_H > 0.4 and
   S_H >= 0.4*max(S_T,0); capped to PIVOT if Spearman rho(per-game held-out deltas, v1 per-game
   deltas) >= 0.6 (prompt redistribution by gradient) or if treatment reduces format-failure events
   (markup recovery + malformed arguments + no-action turns) by >= 1.0 per run vs control.
4. PIVOT if S_H >= 0.25 and p < 0.2 and S_H >= 0.4*max(S_T,0).
5. KILL otherwise.

Post-verdict workflow (frozen). BREAKTHROUGH: train a union adapter (all 25 games, same config),
local smoke, upload, Kaggle save-run of the competition notebook (n_passes 1, adapter active), and
submit it to the competition (one daily slot). PIVOT: stop; next experiment = this protocol with a
generated-game corpus added. KILL: stop capability research; no automatic submission.

Stopping and infrastructure. Each stage retries clear infrastructure failures (resume from
checkpoint; re-push a failed or invalid Kaggle run under the same frozen notebook); a stage that fails
repeatedly for a substantive reason stops its branch with evidence preserved; analysis requires both
arms VALID (75/75 runs, all passes, "XGPT LORA ACTIVE: True" in the kernel log). No change to data,
split, adapters, prompts, evaluation population, thresholds or analysis after results are observed.
Code changes after the freeze are recorded (hash + infra_fixes.log) and must be infrastructure-only.

Known limitations (declared). Control passes come from earlier sessions without LoRA-enabled serving
(LoRA serving is slower, which biases against the treatment); tool messages in training contexts are
reconstructed from transcript displays; training is text-only while deployment shows grid images.

## 2026-09-12 — xgpt overnight execution log (both arms trained, both Kaggle runs launched; NO results read)

Facts only. The verdict is produced mechanically by `xgpt/analyze.py` once both arms are VALID; no
score from either arm has been inspected, and nothing below was chosen after seeing an outcome.

Experiment id `xgpt-2026-09-10`, frozen 2026-09-11T00:14:10 (PREREG sha256 49f6743f…,
code sha256 set + data sha256 set recorded in `xgpt/frozen_config.json`).
Git at freeze: kaggle-arc-agi 3a63393, duck-harness 7652836.

Dataset (control-condition successful trajectories only): 141 completed levels -> 2095 per-turn
examples (2832 trainable assistant messages); 6 blocks dropped for calling injected helpers, 1 for
having no trainable turn. examples.jsonl sha256 9de1611c…
Game-disjoint folds (snake assignment on faithful-control score):
  A-train = ar25 cd82 cn04 dc22 ft09 lf52 lp85 r11l s5i5 sb26 tn36 tr87 wa30 (925 examples)
  B-train = bp35 g50t ka59 ls20 m0r0 re86 sc25 sk48 sp80 su15 tu93 vc33 (1170 examples)
Each adapter is evaluated on all 25 games; its held-out population is the fold it never saw.

Training (identical config both folds): LoRA r=16 alpha=32 dropout=0.05, targets
`.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$`, AdamW lr 1e-4
cosine, warmup 10, grad_accum 8, seed 0, 1 epoch, max_len 8192, bf16 base + gradient checkpointing,
loss on assistant tool-call turns only, per-example weight clip(level_score, 0.1, 1.0), per-game cap
20% of fold weight. Base Qwen/Qwen3.6-27B @6a9e13b; served FP8 vrfai/Qwen3.6-27B-FP8 @70462b0.
  train_A  2026-09-11 09:19 -> 14:42 (final loss 0.49, ~102 tok/s)
  train_B  2026-09-11 14:52 -> 2026-09-12 08:42 (final loss 0.452, 63.2 ks, ~102 tok/s)

Local smoke (vLLM + adapter, both PASS): adapter listed as model `xgpt`, tool call parses
(`{"code": "print(1)"}`), base vs xgpt greedy continuations differ.
  smoke_A PASS 2026-09-11 14:50, smoke_B PASS 2026-09-12 08:51.

Adapters uploaded and Kaggle save-runs launched immediately on smoke PASS (no waiting for the pair):
  A: dataset raoulbiagioni/xgpt-lora-tra -> kernel raoulbiagioni/taaf-duck-xgpt-tra v1
     pushed 2026-09-11 14:52, COMPLETE 2026-09-11 21:45.
  B: dataset raoulbiagioni/xgpt-lora-trb -> kernel raoulbiagioni/taaf-duck-xgpt-trb v1
     pushed 2026-09-12 08:53, running.
Eval notebooks are the frozen share bundle with three asserted edits only: vLLM `--enable-lora
--max-lora-rank 16 --max-loras 1 --lora-modules xgpt=<adapter>`, request routing to model `xgpt`
with a fail-fast banner, and `n_passes = 3` (eval mode; the submission notebook keeps 1).

Arm-A infrastructure validity (no scores read): VALID — 75/75 runs, passes {0:25, 1:25, 2:25},
0 crashed runs, 75 transcripts, banner "XGPT LORA ACTIVE: True" present, 0 sandbox failures,
0 tracebacks in the kernel log. Declared limitation confirmed in the log: request_errors 2.88/run
vs 1.04/run in the control condition (LoRA-enabled serving is slower) — this biases against the
treatment and is not corrected for.

Zero substantive failures so far; zero infrastructure fixes were needed after launch. Pipeline is in
`await_B`; on completion it runs await_A/await_B validity checks then the frozen analysis, and on
BREAKTHROUGH only, automatically trains/uploads/pushes the union (25-game) adapter and submits.

## 2026-09-12 — Serving-cost confound: quantified, and a contingency FROZEN before any score is read

Trigger: the "request_errors 2.88/run vs 1.04/run" limitation recorded this morning understated the
problem. Measured properly (infrastructure fields only; no `final_score` or `levels_completed` from
either arm has been aggregated or read):

| quantity (per run)                    | ctrl3 (control, 75) | xgpt arm A (treat, 75) |
|---------------------------------------|--------------------:|-----------------------:|
| wall-clock                             |            14 897 s |               14 893 s |
| analyzer turns (ANALYZER STATUS blocks)|                60.5 |                   64.3 |
| **generated tokens**                   |          **63 806** |             **45 542** |
| analyzer read-timeouts (transcripts)   |                1.04 |                   2.88 |
| analyzer read-timeouts (kernel log)    |                2.08 |                   5.76 |
| wall-clock lost to timed-out requests  |              541 s  |                3 914 s |

Both arms ran to the same wall-clock wall, so the honest statement of the confound is not an error
count: **the treatment did 29% less generation than the control for the same wall-clock**, and lost
26% of its wall-clock to requests that hit the 900 s analyzer read timeout (control: 3.6%).
A timed-out request is a total loss — `tool_agent.py:1995` returns `retryable_failure=True`, history
is rolled back to `previous_history_messages`, and no action is executed.

Turn counts are nearly equal while tokens are 29% lower, so the deficit is tokens-per-turn, not
turns. Two explanations, not distinguishable from the Kaggle logs:
  H1 LoRA-enabled serving is slower  -> infrastructure confound, biases against the treatment.
  H2 the adapter has a tail of non-terminating generations that burn the full 900 s and are
     discarded -> a real property of the treatment, and correcting for it would be laundering.
(Deployment sets `max_output_tokens: server default`, so a non-terminating generation is bounded
only by the context budget — H2 is mechanically possible.)

CORRECTION to this morning's entry: "this biases against the treatment" was asserted without
evidence. Under H2 it does not. The direction is unresolved until the diagnostic below reports.

Diagnostic launched 2026-09-12 (local GB10, `xgpt/serving_diag.py`, diagnostic-only, outside the
frozen code set): 24 held-out fold-B mid-game contexts, greedy decoding, concurrency 6, 900 s
timeout, three conditions on the same prompts — `lora_xgpt` and `lora_base` on a server with
`--enable-lora`, `plain_base` on a server without it. Because greedy base output is identical with
and without the LoRA flag, `lora_base` vs `plain_base` isolates pure serving overhead, and
`lora_xgpt` vs `lora_base` isolates adapter behaviour.

FROZEN NOW, before any score from either arm is read:
1. The primary verdict is unchanged and is still produced mechanically by `xgpt/analyze.py` against
   the pre-registered control passes. Nothing below can alter it, its inputs, or its thresholds.
2. Let O = median latency(`lora_base`) / median latency(`plain_base`) at matched greedy outputs, and
   let dL = rate(finish_reason=="length") in `lora_xgpt` minus the same rate in `lora_base`.
3. If O >= 1.25, H1 is material. Then, **and only if the primary verdict is KILL or PIVOT**, one
   matched-serving placebo arm is run before that negative verdict is accepted as evidence about the
   adapter: the frozen eval notebook, unchanged, with a zero-initialised LoRA of identical rank and
   target modules (PEFT initialises lora_B to zeros, so its output is bit-identical to base while
   paying the full LoRA serving cost). It is reported as a clearly-labelled SECONDARY result.
4. If O < 1.25 and dL >= 0.10, H2 dominates: no correction is made and the token deficit is recorded
   as a real defect of the trained adapter.
5. If neither holds, the deficit is recorded as unexplained and no correction is made.
6. On a BREAKTHROUGH verdict no correction is run at all: under H1 the handicap was against the
   treatment, and under H2 the defect was already priced into the result.

## 2026-09-12 — Serving-cost diagnostic RESULT: H1 rejected (O = 0.91). No correction; contingency closed.

`xgpt/serving_diag.py` completed (EXIT=0, result.json + two vLLM logs preserved). 24 held-out fold-B
mid-game contexts, greedy, concurrency 6, 900 s client timeout, local GB10 FP8 deployment weights.

| n=19 completed        | plain_base | lora_base | lora_xgpt |
|-----------------------|-----------:|----------:|----------:|
| median latency        |    105.9 s |    96.3 s |   132.6 s |
| completion tok median |        220 |       216 |       288 |
| completion tok mean   |      257.8 |     243.0 |     369.9 |
| completion tok max    |        475 |       553 |      1077 |
| throughput            | 2.34 tok/s | 2.45 tok/s| 2.37 tok/s|
| requests over 900 s   |          0 |         0 |    1 (/18)|
| finish_reason=length  |          0 |         0 |         0 |

**O = median latency(lora_base)/median latency(plain_base) = 0.909**, threshold was 1.25.
Throughput is 2.45 vs 2.34 tok/s. `--enable-lora` imposes no measurable serving cost on this stack;
if anything the LoRA-enabled server was marginally faster (noise). **H1 is rejected.**

Frozen rule applied mechanically: O < 1.25, and dL = 0 - 0 = 0 < 0.10 (nothing reached the 8192-token
cap in any condition, so the pre-registered dL is degenerate). That lands on clause 5: **the token
deficit is recorded as UNEXPLAINED by the pre-registered metrics, and no correction is made.**
The matched-serving placebo arm will NOT be run, whatever the primary verdict. The placebo adapter is
built and staged at `xgpt/placebo/final` (256 lora_B tensors zeroed, lora_A and config identical) but
was never uploaded or launched; it is retained only as evidence that the contingency was executable.

Post-hoc and NOT part of any decision (metrics not pre-registered, recorded for future work): the
adapter emits 33% more tokens at the median and 52% more at the mean than base on identical prompts,
with a much heavier right tail (max 1077 vs 553), and 1/18 of its requests exceeded the 900 s
deployment timeout versus 0/19 for base. This is consistent with H2 and reconciles the Kaggle
observation — a discarded timed-out generation never reaches the `solver_note` token tally, so the
adapter can generate *more* while the arm counts *less*. If this adapter family is retrained, the
length/stop-token behaviour is the thing to fix. It is a real property of the treatment, not a
handicap imposed on it.

Two honest defects in the diagnostic, both recorded rather than repaired:
1. 5 of 24 prompts returned HTTP 400 at latency 0 in every condition — prompt + max_tokens 8192
   exceeded max_model_len 16384. My bug. Identical prompt ids in all three conditions, so they drop
   out symmetrically and the comparison stands on n=19; it is not a treatment effect.
2. The identity assumption behind O failed: greedy `lora_base` and `plain_base` matched
   completion_tokens on 0/19 prompts. vLLM's LoRA-enabled path changes kernels/batching even for
   non-adapter requests, so bitwise determinism across server configurations does not hold. O is
   therefore not a matched-output ratio as designed. The conclusion survives by a different route:
   the token distributions are indistinguishable (median 216 vs 220, mean 243 vs 258) and throughput
   is equal, so latency-per-token, not latency, carries the inference.

Scope: single local run, n=19, GB10 at ~2.3 tok/s versus Kaggle's much faster GPU. The per-token
overhead conclusion transfers (it is a kernel-cost question); the absolute timeout rates do not.

Net effect on the experiment: none. The primary verdict remains exactly as frozen, and it now carries
no serving-handicap asterisk in either direction.

## 2026-09-12 — xgpt RESULT (cross-game post-training): KILL
1. Dataset/fold integrity: 2095 examples from 141 completed levels (fold A 925 ex / B 1170 ex); hashes match freeze: {'examples.jsonl': True, 'folds.json': True, 'system_prompt.txt': True, 'tools.json': True}; folds A=['ar25', 'cd82', 'cn04', 'dc22', 'ft09', 'lf52', 'lp85', 'r11l', 's5i5', 'sb26', 'tn36', 'tr87', 'wa30'] B=['bp35', 'g50t', 'ka59', 'ls20', 'm0r0', 're86', 'sc25', 'sk48', 'sp80', 'su15', 'tu93', 'vc33'] (game-disjoint).
2A. Training trained-on-A: 925 examples, 5297217 tokens, 978753 loss tokens; loss 0.6231 -> 0.4705 over 115 steps, 51326 s, 102.6 tok/s.
2B. Training trained-on-B: 1170 examples, 6533804 tokens, 1198594 loss tokens; loss 0.7744 -> 0.452 over 145 steps, 63218 s, 102.4 tok/s.
3. Held-out gain S_H = -0.848 (one-sided p = 0.9942; harm-tail p = 0.0058); held-out levels/pass delta -7.25 (p = 1.0000).
4. In-sample gain S_T = -0.696 (p = 0.9817); in-sample levels/pass delta -5.25.
5. Transfer ratio R = 1.218 (condition S_H >= 0.4*max(S_T,0): False).
6. Statistics: within-game permutation, 20,000 draws, held-out 3 vs control 4 per game; LOGO minimum S_H = -0.982; runs: {'control': 100, 'heldout': 75, 'insample': 75}.
7. Per-game (fold, d_H held-out, d_T in-sample): ar25 A +2.37/+0.12; lp85 A +0.69/+0.69; s5i5 A +0.52/-0.41; cd82 A +0.40/-1.19; cn04 A +0.00/+0.09; dc22 A +0.00/+0.00; g50t B +0.00/+0.00; sk48 B +0.00/+0.00; tr87 A +0.00/+0.00; wa30 A +0.00/+0.00; m0r0 B -0.19/-0.19; bp35 B -0.26/+0.04; su15 B -0.32/+0.64; sp80 B -0.34/+0.86; tn36 A -0.60/-1.79; sb26 A -0.77/+0.00; r11l A -0.96/-2.42; ka59 B -1.07/+0.32; lf52 A -1.11/-1.11; ls20 B -1.55/-1.52; tu93 B -1.88/-2.09; sc25 B -2.47/-0.89; vc33 B -3.59/-0.97; re86 B -4.21/-2.45; ft09 A -5.86/-5.15
8. Memorisation vs transfer: S_T -0.696 vs S_H -0.848; per-game rho with v1 prompt redistribution = +0.50; format events/run control 0.00 vs treatment 0.00 (flag False); request errors/run 1.03 vs 2.60.
9. Versus faithful Duck (4 control passes): mean score control 1.589, held-out 0.741, in-sample 0.893.
10. Verdict under the pre-frozen rule: **KILL** — harm: held-out score significantly below control.
11. Single highest-value next action: Stop capability research; submit the faithful June-Duck notebook as the floor and decide on the programme's endgame.
Kaggle: {"A": {"kernel": "raoulbiagioni/taaf-duck-xgpt-tra", "version": 1, "state": "COMPLETE", "validity": "VALID"}, "B": {"kernel": "raoulbiagioni/taaf-duck-xgpt-trb", "version": 1, "state": "COMPLETE", "validity": "VALID"}}

## 2026-09-12 — Post-mortem research: why the LoRA made the agent worse, and what the literature says

Four parallel literature reviews (LoRA/forgetting, self-training failure modes, quantized-base LoRA,
practitioner lessons) plus local verification against our actual artefacts. Verification first,
because three of the most-cited candidate causes are FALSIFIED for our pipeline:

RULED OUT locally (measured, not argued):
- Think-tag corruption. Rendered all 2095 examples: 0 with unbalanced <think>/</think>, 0 with a
  <tool_call> opened inside an unterminated <think>. The top practitioner hypothesis does not apply.
- Stop-token supervision. The trained span ends `...</tool_call><|im_end|>` — EOS is in the loss.
- eos != pad (`<|im_end|>` vs `<|endoftext|>`); no infinite-generation config bug.
- Chat template train/serve match: training used the FP8 repo's tokenizer (XGPT_TOKENIZER), the same
  template vLLM serves, with preserve_thinking on both sides.
- Length bias from token-averaged loss: we take cross_entropy mean PER EXAMPLE, then weight and
  divide by batch size. Long trajectories do not dominate the gradient.
- Missing reasoning content: all 2833 assistant messages carry reasoning_content AND tool_calls.
- Efficiency filtering: weight = clip(level_score,0.1,1.0) IS an action-efficiency weight, and it is
  well graded (median 0.41, only 29.6% at the 1.0 ceiling), not near-binary.
- Hyperparameters. Biderman et al. (arXiv:2405.09673) put optimal LoRA LR at r=16 around 1e-4-2e-4,
  and find attention+MLP targeting beats attention-only. Our r=16/alpha=32/lr=1e-4/attn+MLP/1 epoch
  is textbook, not aggressive. Per-example score weighting is plausibly PROTECTIVE
  (arXiv:2502.02797, upweighting easy/confident samples reduces forgetting).
- "Loss only on tool-call turns meant it never learned to stop": N/A here. 2832 of 2833 assistant
  turns ARE tool calls — this harness has no terminal answer turn to learn.

WHAT SURVIVES, ranked:
1. Effective sample size is 141, not 2095. Rows share long prefixes; LIMA (arXiv:2305.11206) and
   "The Finetuner's Fallacy" (arXiv:2603.16177) both target exactly this — fanning few independent
   sources into many rows inflates apparent size without adding coverage. 10 benign examples suffice
   to shift general behaviour (arXiv:2510.02833), so 141 is thin enough to do damage.
2. Zero general-instruction replay. 5-20% mixing is the best-evidenced, cheapest mitigation for
   forgetting (arXiv:2308.08747 and others). We used 0%.
3. No contrastive signal. SFT on successes alone cannot distinguish "succeeded" from "succeeded
   wastefully": it reinforces every action in a winning run equally, with no credit assignment
   (arXiv:2501.17161 SFT memorises / RL generalises; "SFT is bad RL"). This is the mechanism that
   best explains a model that got SLOWER without getting more correct.
4. No rejection-sampling breadth. RFT (arXiv:2308.01825) finds gains scale log-linearly in the number
   of DISTINCT correct solutions per problem. We kept exactly one trajectory per solved level.
   STaR/ReST-EM also restart from base each round and dedupe; we did neither.
5. Diversity collapse (arXiv:2604.16027) is the documented failure mode whose signature is
   degradation on the TRAINING tasks too - which is what we measured (in-sample 0.893 vs control
   1.589). Closest published analogue: arXiv:2606.21090, self-training rise-then-collapse where
   training-task performance craters. This is not classic catastrophic forgetting.
6. bf16-train / FP8-serve mismatch (found locally, corroborated). MEASURED: FP8 quantisation error is
   2.685% of ||W|| while our LoRA update is 0.444% — the adapter is a 0.44% correction fitted to
   weights that differ from the served weights by 2.7% (ratio ~6x, range 5.6-10.6). QLoRA's whole
   design trains the adapter AGAINST the quantised base for this reason; QA-LoRA (arXiv:2309.14717),
   LoftQ (arXiv:2310.08659) and IR-QLoRA (arXiv:2402.05445) all exist to close this gap. vLLM has
   historically warned "fp8 quantization is not tested with LoRA yet" (issue #7184), and issue #39662
   documents LoRA+FP8 producing coherent output for ~500-1000 tokens then repetition collapse — a
   close match to our verbosity-with-non-terminating-tail signature. Caveat: the quantitative
   literature is for INT4/NF4, a larger-error regime than FP8; the norm ratio is a crude proxy since
   quantisation error is near-random while a LoRA update is directed. Directionally solid, magnitude
   inferred. The FP8 base alone is fine (control scored 1.589) — the defect is the MISMATCH.
7. No KL/distillation anchor to base to bound drift.

CHEAPEST DECISIVE NEXT TEST if this branch were ever reopened: serve the existing adapter on the
bf16 base it was actually trained against and compare against bf16 base alone. If it behaves there
and only misbehaves on FP8, item 6 is the cause and the fix is procedural (train against the exact
served checkpoint). If it misbehaves on bf16 too, items 1-5 dominate and the branch is dead on
method, not on plumbing. No compute has been committed to this; it is recorded as an option only.

Honest ceiling statement: no source found reports SFT on 100+ of an agent's own long-horizon
multi-turn successes working with one epoch, no dedup and no RL follow-up. The recipes that work
(ASTRA, PACT) pair SFT with RL or process-reward filtering. Our hyperparameters were fine; the
method was structurally under-powered. KILL stands.

## 2026-09-12 — Faithful Duck SUBMITTED (ref 56188449) — the floor was never banked

Discovered while planning next steps: **we had never submitted Duck.** All 10 prior submissions were
our own v-line agents (best v11 = 0.10); leaderboard rank 2406/2984. Meanwhile the faithful Duck
reproduction scores 1.589 on the local 25-game bundle, at parity with Tufa's June-Duck (1.60), which
transferred to 1.21 hidden (x0.76). A validated asset was sitting unbanked for four days.

Submitted kernel `raoulbiagioni/taaf-duck-gate` v1 (save-run COMPLETE). The notebook is Tufa Labs'
openly shared submission notebook, UNMODIFIED — cell 12 (the customization hook) is empty. In a real
rerun `KAGGLE_IS_COMPETITION_RERUN` sets TRUE_SUBMISSION, which plays the live competition Arcade via
the Kaggle gateway (the hidden 110 games) at `bm.n_passes = 1` and writes submission.parquet.
The description credits Tufa Labs explicitly and states this is not our own solver.

Expectation (recorded before the score lands): ~1.2 hidden if transfer matches June-Duck's x0.76.
That would be ~12x our best submitted score. This is banking someone else's open work as our floor,
NOT a contribution — the contribution question stands separately.

Paper track is ON HOLD until further notice (user, 2026-09-12).

## 2026-09-12 — bf16-serve test: the precision mismatch explains ~half the verbosity, not the result

Ran the adapter against the bf16 checkpoint it was actually trained on (same 24 held-out fold-B
prompts, greedy, concurrency 6) and compared with the FP8 deployment measurement.

| completion tokens          | base | adapter | adapter/base |
|----------------------------|-----:|--------:|-------------:|
| FP8 (served, mismatched) med|  216 |     288 |    **1.333** |
| FP8 mean                    |  243 |     370 |    **1.522** |
| bf16 (trained against) med  |  253 |     282 |    **1.115** |
| bf16 mean                   |  261 |     331 |    **1.266** |

Median excess verbosity falls from +33.3% to +11.5% (65% of it attributable to the mismatch); mean
excess from +52.2% to +26.6% (49%). Requests over the 900 s deployment timeout: 1 on FP8, 0 on bf16
(n=1, weak). So the mismatch is a real, measured contributor — "train against the checkpoint you
serve" is now empirically supported, not just inferred from QLoRA/QA-LoRA.

It does NOT resurrect xgpt, for three reasons: (1) a real residual verbosity remains on the matched
weights, so the adapter is genuinely verbose and the mismatch only amplified it; (2) verbosity was
only ever the SUSPECTED mechanism for the score drop, never the measured cause; (3) six other
defects (effective N=141, no replay, no contrastive signal, no sampling breadth, diversity collapse,
no KL anchor) are entirely untouched. The pre-registered KILL stands — this was post-hoc diagnosis,
and nothing here feeds the frozen verdict.

CORRECTION to the 2026-09-12 diagnostic entry: the 5 HTTP 400s were NOT context-length overruns.
Transcript-reconstructed messages carry tool_calls with id=None and tool messages with no
tool_call_id, so any prompt truncated to end on a tool message fails OpenAI schema validation. Same
5 prompts in all four conditions, so the ratios are unaffected; training is unaffected (it renders
the same messages locally, 19165 chars, without incident).

## 2026-09-12 — Step 2a: gpt-oss-120b runs on the GB10 at 37 tok/s; Duck's tool-call path verified

Step 2 = faithful Duck harness with the model swapped to gpt-oss-120b (the one untested lever with
strong external evidence: ASTRA, frontier model in the same tool/code architecture). Scoping found
the swap is small: Duck's payload builder is plain OpenAI chat-completions; model config lives in one
setup script; Duck supports text-only natively (`MULTIMODAL_CONTEXT=''` drops the image and its
prompt addendum — the image is supplementary, `segmentation` is the primary view). gpt-oss has no
vision, so text-only is required.

Local bring-up (model already on disk, 61 GB MXFP4):
- Attempt 1 FAILED: our aarch64 vLLM 0.17.1 build auto-selects the MXFP4 backend for SM12x (GB10) by
  importing `cutlass_fp4_supported` from quant_utils, but this build defines it in nvfp4_utils
  -> ImportError, engine init failed. `get_mxfp4_backend` checks `VLLM_MXFP4_BACKEND` BEFORE that
  import, so `VLLM_MXFP4_BACKEND=marlin` sidesteps it with no change to the shared install.
  Kaggle is unaffected (vLLM 0.19 wheelhouse; v13 proved gpt-oss-120b on RtxPro6000).
- Marlin load: ~14 min to serve.

Decode benchmark (Duck's real system prompt, 3.2k prompt tokens, streaming):
| | tok/s |
|---|---:|
| gpt-oss-120b single-stream (3 runs: 36.9 / 37.0 / 37.1) | **37.0** |
| gpt-oss-120b 4 concurrent, aggregate | 51.8 |
| gpt-oss-120b 4 concurrent, per stream | 17.6-24.6 |
| dense Qwen3.6-27B-FP8 single-stream (2026-09-08) | 3.9 |
| Qwen3.6-35B-A3B-FP8 single-stream (Phase 3 substitute) | 25 |
Gate (>= 15 tok/s single-stream): PASS. TTFT 0.20 s.

vLLM 0.17.1 streaming defect: with tools attached, the `openai` tool parser crashes the STREAMING
generator when the model emits a tool call (IndexError on `prev_tool_call_arr`); the server survives.
Duck sends `stream: False`, so it never hits this; the benchmark was patched to measure decode without
tools. Non-streaming Duck-mirrored request: finish_reason=tool_calls, valid tool id, JSON args with
`code`, code opens with `current_frame.segmentation`, reasoning returned as `reasoning` (the field
Duck reads first). Duck's `enable_thinking` kwarg is ignored harmlessly by the harmony template.

Watch item: at the template default `reasoning_effort: medium`, gpt-oss wrote 65 chars of reasoning
before its first tool call (Qwen reasons at length). Left at default for a faithful first run.

Plan correction: the GB10 cannot MEASURE Duck performance — Phase 3 showed it compute-starves the
agent (0.31 locally vs 1.589 on Kaggle). Local runs are for integration only; the performance test
must be a Kaggle save-run against the existing faithful-Duck gate (17 levels, bundle 1.589), and a
Duck+Qwen text-only arm is needed to separate "better model" from "lost the image".

## 2026-09-12 — Step 2b: Duck runs end-to-end on gpt-oss-120b locally; one harmony integration defect

Local integration smoke (ls20, 1 pass, 15 min, text-only, analyzer timeout 900 s to match Kaggle;
run dir duck-harness/experiments/20260912_213311_gptoss_smoke_ls20). Integration only — the GB10
cannot measure Duck performance (Phase 3).

Result: 0/7 levels, 20 actions, 15.6k tokens, budget exhausted (expected; the earlier Qwen-MoE ls20
smoke also got no level in 8 min).
| integration signal | gpt-oss smoke (15 min) | Qwen3.6-35B-A3B smoke1 (8 min, 2026-09-08) |
|---|---:|---:|
| python tool calls | 49 (3.3/min) | 9 (1.1/min) |
| executed steps / actions | 12 / 20 (batching works) | 1 / 7 |
| turns with no action captured | 0 | 0 |
| request errors | 1 (end-of-budget deadline timeout, 26.6 s) | 1 |
| tracebacks in tool results / server errors | 0 / 0 (62 completions, all 200) | - |
| tool calls reading segmentation vs .ascii | 37 vs 0 | segmentation-primary |
Reasoning per response: median 551 chars, mean 686, max 3,869 (62 responses). The "65 chars" seen
in a single probe does not hold for real turns; the reasoning_effort watch item is closed.

DEFECT (integration, not capability): 2 of 49 tool calls arrived named
`python<|channel|>commentary`. vLLM's `openai` tool parser sets the name to everything after
"functions." in the harmony recipient; gpt-oss glued the channel marker onto the recipient. Duck
dispatches on exact match (`_dispatch_tool: if name == "python"`) so both returned
`Unknown tool: python<|channel|>commentary` although the code was valid (a segmentation diff).
The malformed call is also stored in history (`assistant_message["tool_calls"]`), re-rendered to the
model; the two occurrences were consecutive, consistent with in-context repetition.

Fix (disclosed model-compatibility adapter, NOT an edit of Tufa's code): pypatch/
duck_toolname_normalize.py strips any "<|..." suffix from tool-call names at the single entry point
`ToolAgent._chat_completion` and in `_recover_tool_calls_from_markup`, so dispatch and history both
see "python". No-op on clean names, so it is safe whether or not Kaggle's vLLM 0.19 has the bug.
Adds no capability, prompt, tool or game knowledge. Local delivery: lazy import-hook sitecustomize on
PYTHONPATH, gated by DUCK_TOOLNAME_NORMALIZE=1 (the sandbox child runs `-I -S`, so it cannot load
there). Kaggle delivery: call patch_module() from notebook cell 12. Pre-fix baseline recorded here
BEFORE the patched rerun: 2/49 Unknown-tool results.

## 2026-09-12 — Step 2: KV-cache capacity on Kaggle ~ parity with the Qwen gate (measured, corrects estimate)

Concern: Duck runs 28 concurrent games; gpt-oss-120b's weights are ~2x Qwen's, leaving less GPU memory
for KV cache on the 96 GB RTX Pro 6000. A config-math estimate (full-attention layers only, ~36 KiB/token)
suggested ~2.8x Qwen's headroom — WRONG by 2x; replaced by measurements:

| | weights | KV memory | KV tokens | KV per token |
|---|---:|---:|---:|---:|
| Qwen3.6-27B-FP8, Kaggle gate (measured, vllm-openai-server.log) | 33.66 GiB | 43.62 GiB | 177,968 | 257 KiB |
| gpt-oss-120b, local GB10 (vLLM accounting, Marlin) | 64.02 GiB | 35.63 GiB | 518,832 | 72.0 KiB |

vLLM's hybrid allocator does not make gpt-oss's 18 sliding-window layers nearly free, so the real figure
is 72 KiB/token. Projection onto the same Kaggle budget (weights+KV = 77.28 GiB, default
gpu_memory_utilization): (77.28 - 64.02) / 72 KiB = ~193k tokens, i.e. ~1.1x the 178k the Qwen gate had.
The Qwen gate ran fine at 178k: max 25 running, max 18 waiting, 34/796 log samples with any waiting,
0 preemptions. So no KV-dtype or concurrency change is made (Duck settings stay faithful).
Uncertainty: 64 GiB is the local Marlin load; Kaggle's native MXFP4 path may differ by a few GiB, putting
KV at roughly 150k-230k. PRE-DECLARED infrastructure metric for any gpt-oss Kaggle run: analyzer
request errors per run and tokens per run vs the Qwen gate/control, reported alongside the score.

## 2026-09-12 — PRE-REGISTRATION FROZEN: step 2 (Duck + gpt-oss-120b), before any Kaggle run

Full text: `gptoss/PREREG.md`; hashes of the prereg, builder, adapter, both built notebooks, share notebook,
bundle setup commands, control benchmark files and git state: `gptoss/frozen.json`.

Noise, from the 4 control passes only (loader reproduces 1.589 exactly): per-pass bundle scores
1.360 / 1.369 / 1.166 / 2.462, pass sd 0.59. Tails are concentrated: vc33 0.10 / 0.09 / 1.68 / 17.23
(the 2.462 pass is mostly one vc33 run; excluding vc33 pass sd is 0.29); ft09 0 / 13.86 / 0 / 14.29.
Within-game resampling, 3 treatment vs 4 control: null sd 0.37, one-sided 5% bar 0.62, MDE ~0.92.
More passes buy little (8 vs 8: MDE ~0.61 for ~20 extra GPU-hours). Hidden LB 1 vs 1 on 110 games:
bar 0.62, MDE ~0.94 — the same power, on unseen games.

Design: Stage A = public-25 save-run, 3 passes, integration check + harm screen only (public-25 is the
workbench under experiment-protocol s.2b; never quoted as the result). HARM (S <= -0.62, harm p < .05)
stops the branch; INVALID fixes infrastructure only; anything else proceeds. Stage B = submit-mode
notebook on the hidden leaderboard vs the faithful-Duck floor 56188449: CONFIRMED iff H_gptoss - H_duck
>= 0.62. No tuning of reasoning_effort, prompts or settings between stages; no resubmission to chase the
bar. Qwen text-only confound arm built and validated but deferred (attribution only; paper track on hold).

## 2026-09-12 — Step 2b integration SIGNED OFF; pre-declared risks recorded before Stage A is pushed (post-freeze note, no amendment)

Patched rerun (run dir duck-harness/experiments/20260912_215434_gptoss_smoke_ls20_norm; ls20, 15 min, adapter
on): exit 0, 0 request errors, no crashes. `DUCK TOOLNAME NORMALIZE ACTIVE` in the run log; harness PID carried
DUCK_TOOLNAME_NORMALIZE=1. The adapter normalised 2 glued names and both dispatched as real python calls
(response #34 returned a real segmentation result) -> 0 "Unknown tool" vs 2 in the baseline run.

| per response | baseline (no adapter) | rerun (adapter on) | Qwen3.6-27B, Kaggle ctrl3 (75 runs) |
|---|---:|---:|---:|
| responses / with tool call | 62 / 49 | 49 / 36 | 5,930 / 5,878 |
| text-only stops (finish=stop, no tool call) | 13 (21%) | 13 (27%) | 52 (0.9%) |
| "Unknown tool" | 2 | 0 | - |
| empty-code calls (invalid JSON escape) | 0 | 2 | - |
| steps executed | 12 | 11 | - |

Residual defect, NOT fixed: gpt-oss occasionally writes tool arguments with an invalid JSON escape (e.g. an
undoubled backslash in code). vLLM logs `Error decoding JSON tool call` and passes the raw text through; Duck's
json.loads fails -> arguments {} -> "python requires a non-empty `code` string"; the model self-corrects next turn
(its reasoning: "Oops need proper JSON"). 2/111 responses across both runs (~2%). A JSON-escape repair would be a
legitimate format fix, but it is declined: ~2% recovery does not justify amending a clean freeze. Reported via the
pre-registered malformed-argument / no-action metrics.

PRE-DECLARED RISK for Stage A (recorded before push): gpt-oss stops without a tool call on ~21-27% of responses
locally vs 0.9% for Qwen on Kaggle (~25-30x). Mechanism: Duck's prompt asks for a compact working world model;
harmony gpt-oss emits it as a `final`-channel reply, which ends the turn; Duck re-prompts "You have not acted yet."
This is prompt-driven behaviour, frozen with the prompts, so it is measured, not patched. Consequence: a Stage A
HARM verdict could reflect this interaction rather than weaker model capability; the text-only-stop rate on Kaggle
is the diagnostic that separates them. A behavioural fix would be a separate, amended experiment ("Duck adapted
for gpt-oss"), not a change to this one. Caveat: local evidence is one game (ls20), two short runs.

Decision: run Stage A exactly as frozen (PREREG sha256 19d80ebb...).

## 2026-09-12 — Stage A PUSHED: raoulbiagioni/taaf-duck-step2-gptoss v1 (22:10:51)

Frozen notebook verified against frozen.json before push (sha256 f179e03e...). 25 public games x 3 passes,
gpt-oss-120b, text-only, tool-name adapter, all other Duck settings faithful. Verdict will be computed mechanically
under gptoss/PREREG.md once the kernel completes and passes the validity gates. Faithful-Duck floor submission
56188449 still PENDING (needed for Stage B only). Local gpt-oss server left running for follow-up checks.

## 2026-09-12 — Stage A v1 INVALID (setup) -> infrastructure fix v2 recorded, re-pushed

v1 (raoulbiagioni/taaf-duck-step2-gptoss v1) errored in the bundle setup command within a minute:
`AssertionError: STEP2: tiktoken encodings not found`. The block looked for aimo-3-utils' wheels.tar.gz at the two
paths v13 used on 09-07; neither existed. Kaggle's mount layout has changed (datasets now mount under
/kaggle/input/datasets/<owner>/<slug>); the kernel-source mount moved too. No benchmark ran; no score exists.
Verdict under PREREG: INVALID -> infrastructure fix only.

Fix v2 (gptoss/infra_fixes.log): fixed-path tiktoken and model locators replaced by an rglob search under /kaggle/input
and /kaggle/usr/lib, printing a mount listing before failing. Diff vs v1: cell 8 only (-22/+46 lines, all locator
code); cells 6/12/14 identical; treatment, prompts, passes, thresholds and analysis unchanged; PREREG.md hash
unchanged. Evidence: v13's log (model at /kaggle/input/models/danielhanchen/gpt-oss-120b/transformers/default/1;
tiktoken from aimo-3-utils wheels.tar.gz). Local test of the locator functions extracted from the real patched
setup script: 7/7 scenarios pass (new/old tarball layouts, decoy tarball ignored, pre-extracted encodings, model at
real and moved paths with a decoy config ignored, graceful listing when absent). Residual risk: if aimo-3-utils no
longer ships the encodings at all, v2 fails fast with a listing; plan B is shipping the encodings in our own dataset.

## 2026-09-12 — Stage A analysis FROZEN and Stage B submit notebook built (before any Stage A result)

`gptoss/analyze_stageA.py` implements PREREG.md mechanically: validity gates (75 runs, passes {0,1,2}x25, no crashed
runs, 75 transcripts, both STEP2 banners) -> INVALID / HARM (S <= -0.62 and harm-tail p < .05) / PROCEED. The loader,
statistic and 20,000-draw within-game permutation are copied verbatim from xgpt/analyze.py, so the test is identical to
the previous experiment. It also reports, non-gating: leave-one-game-out min S, levels/pass delta, request errors and
tokens per run vs control, format failures, "Unknown tool", adapter normalisation events, empty-code calls, and the
pre-declared text-only-stop diagnostic against Qwen's 0.9%.

Tested on control data before any result: ctrl3 as a stand-in treatment gives INVALID with banner checks on (correct:
no STEP2 banners), and PROCEED with S=+0.077 (p_improve 0.43, p_harm 0.57) with them off. Its diagnostics reproduce
the independently computed values (text-only stop 0.88%, 63,806 tokens/run, 1.04 request errors/run).

Stage B artefact: `taaf-duck-step2-gptoss-submit` built with the frozen v2 builder in submit mode (1 pass); differs
from the pushed eval notebook only in cell 14's pass count. Hashes in `gptoss/analysis_freeze.json`. Not pushed.

## 2026-09-12 — Overnight: step 2 handed to a detached runner (gptoss/stage_runner.py)

Runner pid in gptoss/runner.pid; log gptoss/runner.log; state gptoss/overnight_status.json; cron watchdog every 10 min
(gptoss/ensure_runner.sh, exits once gptoss/RUNNER_FINISHED exists). Dry run at 22:29 parsed Stage A v2 RUNNING and
the Duck floor PENDING. The local gpt-oss server was stopped (GB10 idle).

Automated, per PREREG only: poll Stage A; on COMPLETE pull outputs and run the frozen analyze_stageA.py (its hash is
checked against analysis_freeze.json first); PROCEED -> verify the Stage B notebook hash, push it, wait for its save-run,
require both STEP2 banners, submit one slot (hourly retry if the daily limit blocks), then compute the Stage B verdict
once both hidden scores exist. HARM / INVALID -> stop. Records the Duck floor score when it lands. Each milestone is
journaled automatically.

NOT automated: any kernel ERROR pulls the log and stops for human diagnosis; no infrastructure fix, retry of a failed
kernel, notebook change, or threshold change happens unattended.

Expected by morning: Stage A verdict (the eval run needs several hours) and possibly the Stage B save-run. The Stage B
hidden score will likely take longer (the Duck floor submission has been PENDING for 7 h).

## 2026-09-13 — Faithful-Duck floor 56188449 scored: 1.0

Hidden-leaderboard score for the unmodified Tufa Duck notebook: **1.0** (our previous best submission 0.10). Recorded automatically by gptoss/stage_runner.py.

## 2026-09-13 — Stage A VERDICT (mechanical, frozen analysis): HARM

```
OK   runs == 75
  OK   passes {0,1,2} x 25
  OK   every game has 3 passes
  OK   no crashed runs
  OK   transcripts == 75
  OK   banner 'STEP2 GPTOSS ACTIVE: True'
  OK   banner 'STEP2 TEXT-ONLY: True'
T bundle 0.000 vs C bundle 1.589 | S=-1.589 p_improve=1.0000 p_harm=0.0000 LOGO_min_S=-1.656 | levels/pass delta -16.25
diagnostics T: text-only stop rate 0.07087959009393681 (Qwen ref 0.009) | unknown_tool 0 | empty_code 25 | tokens/run 61686.90666666667 | req_err/run {'T': 22.893333333333334, 'C': 1.03} | fmt/run {'T': 0, 'C': 0}
VERDICT: HARM
```
Full result: gptoss_kaggle/gptoss/stageA_v2/stageA_result.json. Written automatically by gptoss/stage_runner.py.

## 2026-09-13 — Morning: floor banked at 1.0 (rank 1048/3009); Stage A HARM is an infrastructure failure, diagnosed

**Faithful Duck floor: hidden score 1.0** (submission 56188449), against our previous best 0.10 — a 10x improvement
that had been sitting unbanked. Leaderboard rank moved 2406/2984 -> **1048/3009**. This is Tufa Labs' unmodified
notebook; it is our floor, not a contribution. (Reference: Tufa's June-Duck reported 1.21; ours 1.0 at n_passes=1.)

**Stage A (gpt-oss-120b): verdict HARM as recorded — but the cause is infrastructure, not capability.**
All 7 validity gates passed; T bundle 0.000 vs C 1.589; S=-1.589, p_harm=5e-5, LOGO_min=-1.656, levels/pass -16.25.
Zero levels in 75 runs; actions/run median 2; 19 runs took no action at all.

Serving was NOT the problem: on the Kaggle GPU weights took 65.96 GiB leaving 15.86 GiB KV = 231,008 tokens (better
than the 193k projected), max_running 28, **max_waiting 0, 0 preemptions**, mean generation throughput 617 tok/s
(Marlin MXFP4 backend, TRITON_ATTN). The text-only-stop risk I pre-declared did not dominate either (7.1% vs 27% local).

The actual defect — 1,717 request errors (22.9/run) vs control 1.03, i.e. 1,426 HTTP 500s:
| count | error |
|---:|---|
| 1,416 | 500 `Unexpected token N while expecting start token N` (openai_harmony INPUT rendering) |
| 291 | analyzer read timeouts |
| 7 | 500 `Unknown role: functions.python` |
| 3 | 500 `Unknown role: functions.python<|channel|>commentary` |
plus 174 server-side `json.loads` tracebacks in openai_tool_parser (the invalid-escape defect, ~87x its local rate).

Kaggle served **vLLM 0.19.0**; local integration used 0.17.1. Duck replays prior assistant turns complete with their
`reasoning` and `tool` messages; 0.19's harmony renderer rejects that history shape, so ~83% of requests failed and the
agent could not hold a multi-turn conversation. This is exactly the limitation declared in PREREG.md ("local integration
used vLLM 0.17.1 while Kaggle uses vLLM 0.19"). The 0.000 therefore says nothing about gpt-oss's ability at these games.

**Design lesson (my error):** PREREG.md listed request errors per run as "reported alongside, not gating". Had it been a
validity gate (e.g. treatment request errors/run <= 3x control), this run would have been INVALID -> fix infrastructure,
rather than HARM. Any future model-swap protocol must gate on the request-error rate. The frozen verdict is NOT
retroactively reclassified; the runner correctly stopped and consumed no submission slot.

## 2026-09-13 — AMENDMENT v2 frozen: two compatibility shims + the validity gate I should have had; Stage A re-pushed

Diagnosis reproduced locally on the pinned harmony version (openai_harmony 0.0.8) — the Stage A v2 failure was
vLLM 0.19, not gpt-oss's ability:
- `HarmonyError: Unexpected token N while expecting start token N` (1,416x) = the model keeps writing after it has
  closed a harmony message (text after `<|end|>`, `<|call|>` or `<|return|>` with no `<|start|>`). Reproduced exactly.
- `HarmonyError: Unknown role: functions.python` (10x) = the model role-plays a tool-author turn. Reproduced exactly.
vLLM 0.19 drives a strict StreamableParser over generated tokens in two UNPROTECTED places (parse_chat_output at
chat_completion/serving.py:1324, and OpenAIToolParser.extract_tool_calls) -> HTTP 500. 0.17.1 tolerated it, which is
why the local smoke passed. Serving was healthy (231,008 tokens KV, max_waiting 0, 0 preemptions, 617 tok/s).

Amendment (gptoss/PREREG_v2_amendment.md; hashes in gptoss/analysis_freeze.json):
1. Serving shim `vllmpatch/vllm_harmony_tolerance.py`: `parse_output_into_messages` stops at the first HarmonyError
   and keeps the well-formed prefix. Verified locally: a trailing-junk response still yields its analysis AND its tool
   call; well-formed output parses identically. Restores 0.17.1's tolerance. Delivered via sitecustomize on the vLLM
   server's PYTHONPATH, gated by VLLM_HARMONY_TOLERANT=1, with a fail-fast banner assert after server start.
2. JSON-escape repair in the disclosed adapter: doubles only backslashes that are not valid JSON escapes, and only
   when that makes the arguments parse (174 invalid-escape failures on Kaggle, ~15% of responses, vs ~2% locally).
3. New validity gate: INVALID if treatment request errors/run > 3x control (> 3.09), plus the shim banner. Re-running
   the amended analysis on the v2 output now returns INVALID (22.89 > 3.09) — the v2 HARM verdict is NOT rewritten;
   it stands as recorded under the rule frozen at the time, with its cause documented.

Unchanged: question, arms, control (bundle 1.589), metric S, 20,000-draw within-game permutation, HARM bar -0.62,
Stage B bar 0.62, staging, 3 passes, prompts, sampling, concurrency, reasoning_effort default.
Honest scope: this arm is now "Duck + gpt-oss with two disclosed compatibility shims", not "faithful Duck with the
model swapped". Both shims repair output-format handling only. Residual risk: vLLM 0.19 cannot be executed locally
(x86-only wheel on an aarch64 box), so the shim is validated against 0.19's extracted source + pinned harmony, not by
running it. Builder v3 validation: 7/7 bundle checks, patched setup compiles, both embedded shim sources round-trip
byte-exactly and compile.

## 2026-09-13 — Faithful-Duck floor 56188449 scored: 1.0

Hidden-leaderboard score for the unmodified Tufa Duck notebook: **1.0** (our previous best submission 0.10). Recorded automatically by gptoss/stage_runner.py.

## 2026-09-13 — Shim validated against the REAL vLLM 0.19 (and a correction: the aarch64 wheel exists)

CORRECTION: I claimed vLLM 0.19.0 was absent from PyPI and x86-only. Wrong — PyPI has both
`vllm-0.19.0-cp38-abi3-manylinux_2_31_aarch64.whl` and the x86_64 wheel (2026-04-03). My `pip download` passed
`--platform manylinux1_x86_64`, an ancient tag that filtered out every modern wheel, so pip reported a truncated
version list and I concluded the wheelhouse held a private build.

Running the engine here is still blocked, but for a different reason than stated: the stock aarch64 wheel's compiled
extension links `libcudart.so.12` while this box is CUDA 13 (and separately, vLLM issue #36821 documents prebuilt
torch shipping kernels only to sm_120 while GB10 is sm_121). Neither blocks the parse path, which is pure Python.

Validation actually performed (gptoss/shim_validation.json): vllm==0.19.0 aarch64 installed into a throwaway venv
(duck-harness/gptoss/venv019), torch 2.10.0+cu130 resolved from the serving env, `vllm._C` and
`vllm._C_stable_libtorch` stubbed (the harmony parse path never calls them). Real 0.19 `parse_chat_output` and
`openai_tool_parser` then imported successfully.

| case | shim OFF (as ran on Kaggle) | shim ON |
|---|---|---|
| well-formed analysis + tool call | OK | OK, identical |
| tool call THEN trailing text | HarmonyError: Unexpected token 427 while expecting start token 200006 | **OK, tool call recovered** |
| text after `<\|end\|>` (the 1,416) | HarmonyError: Unexpected token 10620 ... | OK, analysis recovered |
| fake tool-author turn (the 10) | HarmonyError: Unknown role: functions.python | OK, analysis recovered |

Also confirmed on the real code: both modules bind the SAME function object (patching one would not have sufficed —
the shim patches both), and the sitecustomize import-hook delivery works inside a real vLLM process.
This supersedes the residual-risk line in PREREG_v2_amendment.md; that file is left byte-identical so its frozen
hash still verifies. Stage A v3 was already running under this shim when the validation completed.

## 2026-09-13 — Stage A VERDICT (mechanical, frozen analysis): INVALID

```
OK   runs == 75
  OK   passes {0,1,2} x 25
  OK   every game has 3 passes
  OK   no crashed runs
  OK   transcripts == 75
  OK   banner 'STEP2 GPTOSS ACTIVE: True'
  OK   banner 'STEP2 TEXT-ONLY: True'
  OK   banner 'VLLM HARMONY TOLERANCE ACTIVE'
  FAIL request errors/run 4.29 <= 3x control (3.09)
VERDICT: INVALID
```
Full result: gptoss_kaggle/gptoss/stageA_v2/stageA_result.json. Written automatically by gptoss/stage_runner.py.

## 2026-09-13 — Stage A v3 diagnosis: the shim fully worked; the gate caught the wrong thing (my error)

Kernel v3 (06:58-13:35) with amendment v2. All banners present, including `VLLM HARMONY TOLERANCE ACTIVE`,
`STEP2 wrote harmony tolerance shim` and `STEP2 harmony tolerance shim active`.

| | v2 | v3 | control |
|---|---:|---:|---:|
| HTTP 500s (server log) | 1,426 | **0** | - |
| request errors/run | 22.89 | **4.29** | 1.03 |
| actions/run mean / median | 25.8 / 2 | 34.4 / 3 | - |
| zero-action runs | 19/75 | 9/75 | - |

The shim logged 262 × "kept well-formed prefix after HarmonyError" against 1,544 HTTP 200s and zero 500s: the
harmony defect is fully fixed, exactly as the local validation against real vLLM 0.19 predicted.

Remaining errors are 322 read timeouts, ALL of them - median 900 s, 250 at the full cap, ~3,292 s dead per run
(~22% of wall-clock). Not queueing (max_waiting 2 across 2,381 samples; KV 231,008 tokens). Cause is runaway
generation: ~25 tok/s per stream at 28-way concurrency means a 900 s timeout implies a single response beyond
~20k tokens, and Duck sets no output cap (LOCAL_ANALYZER_MAX_OUTPUT=0). v2 had the same timeout rate (3.9/run);
removing the 500s simply left it exposed.

VERDICT INVALID: request errors/run 4.29 > 3.09 gate. The runner stopped and did NOT submit. The analysis did not
compute S, so no score from this run has been read - deliberately, so the next design decision cannot be fitted to
the outcome.

MY DESIGN ERROR (second iteration of the same mistake): the amendment-v2 gate was written to catch *infrastructure
rejecting the agent's requests* (HTTP 500s) but counts read timeouts too, which are the model's own behaviour under
a 900 s deadline. As written, a model that occasionally generates very long responses can never produce a valid run
however healthy the plumbing is. Options put to the user: (1) amend the gate to count server-side rejections only,
reporting timeout rate as a declared treatment property, then re-run; (2) accept INVALID and stop step 2; (3) cap
output tokens - cheap but changes a treatment parameter the control did not have. Awaiting the decision; nothing
re-pushed.

## 2026-09-13 — Stage A v3 re-analysed under amendment v3: VALID, and the verdict is HARM

Gate corrected first and frozen before unblinding (PREREG_v3_amendment.md sha256 e6a29b09…, analyze_stageA.py
sha256 6ac4c726…). Stage A v3 was RE-ANALYSED, not re-run: the treatment notebook is byte-identical, so a re-run
would only draw a different sample at ~7 h GPU. All nine gates pass, including server-side rejections 0.00 <= 0.50
(control 0.00).

**Result: T bundle 0.000 vs C 1.589. S = -1.589, p_improve 1.0000, p_harm 0.0000, LOGO_min_S -1.655,
levels/pass -15.92. gpt-oss-120b completed ZERO levels across 75 valid runs.**

It was not starved of compute: 115,310 tokens/run vs control 63,806 — nearly double the generation — for no levels.
Declared, non-gating diagnostics: read timeouts 4.29/run vs control 1.03 (~3,292 s, ~22% of wall-clock lost to the
900 s deadline); text-only stops 7.9% vs Qwen's 0.9%; empty-code tool results 192 (2.56/run) vs 25 in v2 — cause NOT
established (I suspected shim truncation delivering partial tool arguments, but my check matched reasoning prose and
does not demonstrate it; ~4% of turns either way).

Per the frozen post-verdict workflow: HARM -> STOP, no submission. Nothing was submitted; the daily slot is untouched.

WHAT THIS DOES AND DOES NOT SHOW. It shows that Duck + gpt-oss-120b, text-only, with both compatibility shims and a
healthy serving stack (0 HTTP 500s, no queueing), solves none of the 25 public games while Duck + Qwen3.6-27B scores
1.589. It does NOT isolate why: gpt-oss has no vision, so this arm also lost the grid image, and the Qwen text-only
confound arm (built, validated, never run) is exactly what separates "the model is worse here" from "losing the image
is fatal". That question costs one ~7 h run and is not answered by anything we have.

Process record for this session: two validity gates had to be corrected (request-error gate counted model timeouts as
infrastructure; before that, request errors were not gated at all), each costing a full Kaggle run; and one failed
edit briefly recorded the hash of an unamended analysis script in analysis_freeze.json (corrected, noted in-file, no
score had been computed at any point).

## 2026-09-13 — Research: which vision model could replace Qwen3.6-27B in Duck on the Kaggle GPU

Constraints (measured, not assumed): single RTX PRO 6000, ~80.5 GiB usable at vLLM's default 0.9; Qwen3.6-27B-FP8 loads
at 33.66 GiB leaving 177,968 KV tokens, and the harness runs 28 concurrent sequences at <=32k. Must be vision-capable
(Duck sends a <=256x256 upscaled grid PNG per turn — measured below at 64 image tokens), servable by the wheelhouse's
vLLM 0.19 with tool calling, and stronger than the control. User preference: MoE.

Candidates and verdicts:
| model | type | fits? | vLLM 0.19? | stronger? | verdict |
|---|---|---|---|---|---|
| **Qwen3.8-27B-FP8** | dense VL, Aug 2026 | yes, 28.75 GiB | yes (>=0.17.0) | AA Index v4.3: **34 vs 22** | **recommended** |
| Qwen3.8-Flash-Next | MoE 125B/6B active VL | no — FP8 172.78 GiB, needs >=2 GPUs | no — needs vLLM >=0.29.0 | yes | ruled out (two hard blockers) |
| Qwen3.6-35B-A3B-FP8 | MoE ~3B active VL | yes (local) | yes | **no** — AA 19 vs 22, SWE-bench V 73.4 vs 77.2 | a speed trade, not an upgrade |
| GLM-4.6V (AWQ 4-bit) | MoE 107B/12B active VL | ~60.6 GB, tight | recipe exists | unknown vs Qwen | card too thin (vision-tower quantisation unstated); FP8 107 GB does not fit |
| MiniMax-M3 / Kimi K2.6 | ~1T MoE VL | no | — | yes | far too large |
No MoE vision model currently clears all four bars (fits, served by 0.19, stronger, vision) — the MoE preference is not
satisfiable today; Qwen3.8-Flash-Next is the one to revisit if the wheelhouse ever moves to vLLM >=0.29 and multi-GPU.

Qwen3.8-27B checks (all verified):
- Architecture `Qwen3_5ForConditionalGeneration`, identical class to the control; 64 layers (3 linear : 1 full), 4 KV heads.
- Chat template: same `<tool_call><function=...><parameter=...>` XML as 3.6 (`--tool-call-parser qwen3_coder`), reads
  `enable_thinking` / `preserve_thinking` (what Duck already sends) and `reasoning_effort` (default **xhigh**).
- Official FP8 excludes the whole vision encoder from quantisation (406 modules not converted).
- Kaggle model source `michaelpoluektov/qwen3-8-27b-fp8/transformers/default/1` is byte-complete vs HF: 81/81 files,
  0 size mismatches, 28.75 GiB safetensors — no upload needed.
- **Multimodal on vLLM 0.19 verified locally** on the Kaggle-matched stack (vllm 0.19.0 aarch64 wheel, transformers
  4.57.6, torch 2.10, torchvision 0.25): AutoProcessor and vLLM's cached_get_processor both resolve Qwen3VLProcessor
  identically to the known-good 3.6 control; a 256x256 image yields pixel_values, grid [1,16,16], 64 image tokens.
  vLLM 0.19 reads processor_config.json OR preprocessor_config.json (3.8 ships only the latter). The HF-reported
  "no registered multimodal processor; running in text-only mode" comes from a later vLLM (0.27.x) — that string does
  not exist in 0.19. Not yet verified: the GPU forward pass (same class the control already served with images).

The main risk is one we have already been hit by: at default xhigh, Qwen3.8-27B is extremely verbose (Artificial
Analysis: 200M output tokens to run its index vs 160M for 3.6 and a 68M peer median; 42.5 vs 57.9 tok/s) — the
runaway-generation -> 900 s timeout mode that dogged gpt-oss. Evidence supports **reasoning_effort=medium**: one
benchmark series gives 52 at xhigh, 44 at medium, 35 off, and low is WORSE than medium on both quality and agentic rounds.
Setting it is a one-flag server change (`--default-chat-template-kwargs`, which the bundle already passes) but it is a
treatment choice and must be pre-registered.

Process note: the first candidate sweep fanned out into six parallel sub-agents and exhausted the account's rate limit
within minutes, losing the MoE shortlist until the limit lifted. Do targeted searches directly instead of agent fan-out.

## 2026-09-13 — Step 3 local smoke: checks 1-3 PASS; gate rule for the automated freeze+push recorded BEFORE checks 4-5

Local GPU smoke (Qwen3.8-27B-FP8 on the GB10, vLLM 0.17.1, same flags as the Duck bundle + reasoning_effort=medium):
server loaded the block-FP8 weights cleanly.
1. Text tool call: finish=tool_calls, `python`, valid JSON with `code` (246 tokens, 94 s). PASS.
2. Image + tool call in one request: 200, valid `python` call; prompt tokens 304 -> 376 (+72 = the 64 image tokens
   measured on CPU plus vision markers and caption text). PASS.
3. Vision actually seen on the GPU: half-red/half-blue grid -> "Red is on the left and blue is on the right." PASS.

Checks 4-5 (effort medium vs xhigh; Duck-shaped request inherits medium) are still running. So that the run can proceed
overnight without a human in the loop, the acceptance rule is fixed HERE, before those results exist, and applied by a
detached gate (duck-harness/qwen38/gate_q38.py):
- PASS requires checks 1, 2 and 3 as above, AND medium leaner than xhigh: medium completion tokens < xhigh, or xhigh hit
  the 3000-token cap (finish=length) while medium did not. If BOTH hit the cap the effort check is INCONCLUSIVE -> BLOCK.
- The Duck-shaped request is one sample at temperature 0.6, and vLLM's merge (`default | request`) is already proven in
  the 0.19 and 0.17.1 source, so it blocks ONLY if clearly xhigh-like: closer to xhigh than to medium AND xhigh used
  more than 1.5x medium's tokens. Otherwise it is recorded, not gating.
- On PASS: stop the local server, freeze the draft as qwen38/PREREG.md with the smoke numbers appended, write
  qwen38/freeze.json (hashes of the pre-registration, analysis, builder, runner, watchdog, both notebooks, smoke result),
  verify the eval notebook hash, push Stage A, start the step-3 runner and its cron watchdog.
- On BLOCK: stop the local server, record the reason, push nothing.

## 2026-09-13 — User directive: 1.0 is not the end state; work runs detached, decisions made autonomously

User: "you are free to make decision to advance our cause; we dont accept 1.0 status quo is the current call" and
"detach your work from this session so you can keep going". Recorded as memory `beat-the-floor-autonomy`.

What now runs without the session (all setsid/nohup; state in files; restart-safe):
- duck-harness/qwen38/chain.sh — download done -> local server -> GPU smoke test (checks 1-3 PASS, medium 2,066 tokens
  finish=stop; xhigh and Duck-shaped still running at 22:36).
- duck-harness/qwen38/gate_q38.py — applies the acceptance rule journaled BEFORE checks 4-5 existed. Now idempotent:
  exits on GATE_PASSED/GATE_BLOCKED; writes STAGEA_PUSHED immediately after a successful push so a restart can never
  push twice (a second push = a second ~7 h Kaggle run). Cron watchdog ensure_gate_q38.sh every 10 min. The first,
  non-idempotent gate process was stopped (found by its open handle on gate.log) and replaced.
- On PASS the gate stops the local server, freezes qwen38/PREREG.md + qwen38/freeze.json, pushes Stage A, starts
  qwen38/stage_runner_q38.py and installs its cron watchdog; the runner analyses Stage A with the frozen analyze_step3.py
  and on PROCEED pushes and submits Stage B against the 1.0 floor.
Autonomy does not loosen the science: no frozen gate, threshold or analysis changes after an outcome is seen.

MEMORY.md incident: the claude-recall sync hook rewrote the file with new BEGIN/END CLAUDE RECALL markers and dropped the
`duck-vision-model-candidates` index line (it sat directly above the old heading). Restored mid-list with the new
autonomy entry; verified against the real hook (project entries 17 -> 19, none lost). A garbled entry inside the hook's
own auto-generated block ("set -e" / "G=/home/rao") was left untouched as that block says not to edit it.

## 2026-09-13 — Decision: bank the top public Duck + Qwen3.8-Flash-Next recipe (~4.2) as the new floor; step 3 superseded

Under the user's directive (1.0 is not acceptable; decide autonomously; keep work detached), the public leaderboard and
notebooks were checked before spending 7 h on the Qwen3.8-27B Stage A:
| public notebook | LB score (author's team) |
|---|---:|
| wuliao0/duck-qwen3-8-anim-base (source byte-identical to the next row) | **4.33** (rank 45) |
| keithtyser/duck-qwen3-8-flash-next-nvfp4-mtp | **4.17** (rank 58) |
| Helmut AGI (jakobbrggen, "Anim" Duck bundle + Qwen3.6) | 3.91 |
| CriticalThinking.AI ("LB-9 ... duck v12 with Qwen3.8-27B", Anim bundle) | 3.58 — the "LB-9" title is not its score |
| ours (faithful Duck + Qwen3.6-27B-FP8) | 1.00 (rank 1057 of 3028) |
Leaders: Tufa 11.04, Ebi 8.68, NVARC3 8.40; all top-15 >= 5.57. Tufa's share bundle is unchanged since 2026-06-12.

keithtyser's recipe = Tufa's June-30 Duck harness UNCHANGED (prompts, loop, policy, scorer) + serving swapped to
RadixArk/Qwen3.8-Flash-Next-NVFP4 (125B MoE, 6B active, VISION-capable, 31.0 GiB on disk) with a pinned offline vLLM
runtime (layered tar.gz blobs, ~7.9 GB), FP8-PLE compatibility patch, 3-token NEXTN MTP speculative decoding, 32K
context, 8K batched-token cap, 8 vLLM sequences, CUDA graphs, prefix caching off, a server watchdog; Duck keeps 28-way
game concurrency. CORRECTION to the 2026-09-13 research entry: Flash-Next was ruled out on FP8 size (172.78 GiB) and
vLLM >=0.29 — both true for our fixed wheelhouse, but the public recipe sidesteps both with NVFP4 and its own runtime.
The MoE the user asked for does run on one RTX Pro 6000.

Action taken: keithtyser's notebook copied unmodified (sha256 72d6f351…) with identical dataset/model sources, pushed
as raoulbiagioni/taaf-duck-flashnext v1 at 22:43 (save-run = gate). Detached bank runner (flashnext/bank_runner.py,
10-min cron watchdog) validates — 25 runs, 25 transcripts, no crashes, Flash-Next named in the log, public-25 bundle
>= 1.589 (our floor's result; declared before the run) — then submits with full credit, records the id and score.
Expectation recorded now: ~4.2 hidden (identical copies 4.17 / 4.33). This is banking others' open work as a floor,
not a contribution; the 4.17-vs-4.33 spread of identical code is our first direct measure of hidden-set noise (~0.16).

Step 3 (Qwen3.8-27B-FP8, medium) is SUPERSEDED, not run: publicly it lands ~3.6 in the Anim bundle, below this recipe.
Its gate is paused (qwen38/GATE_PAUSED; the running gate was killed by its open handle on gate.log after the pid file
turned out to hold the watchdog's shell pid; the gate now also honours the pause flag right before push). Nothing
pushed; PREREG stays unfrozen. The local smoke finishes for the record and then frees the GB10.

Next after banking: the "Anim" bundle (jakobbrggen/taaf-kaggle-source-anim-20260807-anim) modifies Duck itself —
tool_agent.py +398/-13, solver.py +160, new noop_guard.py and animation.py — and scores 3.91 with Qwen3.6, i.e. the
harness change is worth ~+2.9 over faithful Duck on the SAME model. Anim + Flash-Next has no public data point: that
is the first experiment to run on top of the new floor.

## 2026-09-13 — Honest framing: tonight is banking copies; the original layer starts from tomorrow's evidence

User asked whether we are copying Anim or adding something original. Answer recorded here: tonight's two runs are
copies. (1) `taaf-duck-flashnext` = keithtyser's notebook byte-identical (Tufa Duck + Flash-Next serving), credited.
(2) `taaf-duck-anim-flashnext` = jakobbrggen's Anim harness bundle (unmodified src + pickles) on keithtyser's serving
layer (unmodified serving_setup/teardown/patches/watchdog), keithtyser's notebook with the source dataset swapped and an
"ANIM ACTIVE: True" fail-fast. A configuration nobody has published a number for, but zero code of ours. Every original
capability we tried was killed by evidence; our genuine outputs so far are rigorous negative results and the vLLM 0.19
harmony diagnosis (dead branch). Both runs are fully detached (cron-watched runners; bundle dataset
raoulbiagioni/taaf-anim-flashnext-bundle is ready; the Anim runner pushes only after the floor save-run finishes, to
respect GPU quota ordering, then needs the NEXT daily submission slot after the floor's).

Gate for the Anim run, declared before any result: 25 runs, 25 transcripts, no crashed runs, Flash-Next named in the
log, "ANIM ACTIVE: True" in the log, public-25 bundle >= 0.5 x max(floor bundle, 1.589). Then submit with credit.
Rationale for a weak bar: the public leaderboard reports the best submission, so a valid extra submission cannot lower
our standing; the bar only guards against burning a slot on a broken combination.

Original-work plan: it must target where the NEW floor actually loses. flashnext/floor_forensics.py runs automatically
when the floor outputs land (~7 h) and journals a per-game failure inventory (levels, actions vs baseline, text-only
stops, request errors and dead time, no-op repeats, tokens). The morning starts from that table, with the usual
pre-registration discipline. A validated original gain cannot be produced unattended overnight: each validation is
another ~7 h Kaggle save-run plus one daily submission slot, and both are already committed tonight.

## 2026-09-13 — Original-work analysis 1: where Duck's time goes (corrected), and why "time reallocation" is weak

User's standard for a contribution: combining others' work counts only if we understand WHY it helps; without the
mechanism it is a guess. Applied from here on: every combination gets a 2x2 attribution (harness {Duck, Anim} x model
{Qwen3.6, Flash-Next}; 3 cells ours by tomorrow, the 4th = Anim+Qwen3.6 single-pass save-run queued after the two in
flight) plus a per-game failure inventory.

First original measurement, on the 100 control runs (gate p0 + ctrl3 p0-2; per-action wall-clock in benchmark.json).
CORRECTION recorded: history `wallclock_seconds` is benchmark-relative and `started_at` is stamped at benchmark
creation, so later waves carry +7920 s multiples; my first pass mis-stated "last level at 95% of cap". Recomputed
from each run's first action (wave origins then sit cleanly at 0 / 1 / 2 x 7920 s):
- 91% of runs use >= 90% of the 7920 s cap (median span 7672 s): Duck never stops early.
- 47% of runs complete ZERO levels, and it is the same games every pass (cn04, dc22, g50t, sk48, tr87, wa30: 0/4 each).
- Successful runs complete their FIRST level at median 2459 s (p75 3864, p90 5533) and their LAST level at median 37%
  of the cap; only 25% complete a level in the final 40%; 31% of all levels land in the second half.
Consequence: ~80% of all GPU-time yields no level, but the waste is STALL, not queueing: after its last level a run
makes no further progress for ~1.4 h, and zero-level runs stall for 2.2 h. A budget governor (cut no-level games at T,
extend progressing ones) is therefore weak: a 4500 s cutoff keeps 85% of successful runs and frees ~45 slot-hours, but
only the 25% late-progress runs (0.91 levels/h) could use it, against losing the first levels of 15% of successful runs
— roughly a wash with high variance. NOT pursued.
The mechanism question that matters: what does the agent DO during a stall? Next: classify stall-window behaviour on
the same 100 transcripts (exact-repeat no-ops = Anim's guard target; cyclic near-repeats; death/reset loops;
analysis-only turns; timeouts; valid actions never tried). The lever, if any, is whichever of those dominates and is
not already covered by Anim.

## 2026-09-13 — Original-work analysis 2: stall inventory on 100 control runs; PRE-REGISTERED prediction for the Anim cells

Tool: analysis/stall_inventory.py (reusable on any TAAF output dir, so every 2x2 cell gets the same table). Stall window =
after the last level-up (whole run if none). Findings robust to the window boundary (recorded before any Anim data):

1. **Exact-repeat no-ops are essentially absent: 1 in 1,913 action batches.** Anim's hard no-op guard blocks exactly this
   (re-executing an action already shown to do nothing on the identical board). With Qwen3.6-27B, Duck almost never does
   it. No-op batches overall: 12% (15% in zero-level runs, 6% in successful ones); near-repeat cycles within 3 batches: 34.
2. **ft09 is 74% no-op batches** — actions that leave the final board unchanged. Anim's animation.py names ft09 and sb26
   as "type 1" games where the effect (a rejected click, a consumed attempt) is visible only in intermediate frames the
   stock harness discards. Duck+Qwen3.6: ft09 levels [0,0,0,1], sb26 [1,1,1,1] with stall fraction 0.96.
3. **A quarter of analyzer turns produce no action (1,356 / 5,486)**; uncovered by Anim.
4. **Death loops**: sp80 and bp35 each show 16 deaths in their stall windows; uncovered by Anim.
5. **Click fixation** in mouse games during stall: ar25 puts 100% of its window clicks on one cell, m0r0 75%, lp85 63%.
6. **Untried keyboard actions during stall**: 23 of 50 keyboard runs never press some valid key in the window
   (e.g. lf52 never ACTION7/DOWN/LEFT/UP; tu93 never DOWN/LEFT/UP).

PREDICTION (falsifiable, frozen now): if Anim's +2.9 over faithful Duck comes from animation awareness, the Anim cells
(Anim+Qwen3.6, Anim+Flash-Next) will improve specifically on ft09 and sb26 (fewer no-op batches, more levels) and leave
items 3-6 unchanged; if it comes from the no-op guard, no such game-specific pattern will appear and the gain must show
up as fewer near-repeat cycles in zero-level games (sk48, g50t, wa30 carry most of them). If neither pattern appears,
Anim's public 3.91 is not explained by its stated mechanisms and we do not adopt it as understood.
Items 3-6 are the candidate levers for OUR contribution, each measured, none covered by any public variant. Which one to
attack is decided by the same inventory on the Flash-Next cells (a stronger model may remove some of them for free).

## 2026-09-13 — Stall inventory v3 (corrected, cross-checked) — and a correction to analysis 2

CORRECTION to "analysis 2" above: items 1 and 2 (exact-repeat no-ops ~0; ft09 74% no-op batches) were measured on the
harness-formatted tool results, which appear in only ~15% of turns (the model's own prints replace them), and
board-change is never rendered into the transcript. Those two numbers are NOT established and are withdrawn. The
ft09/sb26 prediction stands only on Anim's own documentation of its mechanism (type-1 animation games), not on my
no-op measure. Items 3-6 were re-measured on the complete per-turn record and hold (below).

analysis/stall_inventory.py v3 reads the harness's per-turn USER PROMPT state line (fresh every turn) plus
benchmark.json timing; it reconciles with the benchmark: 53/53 successful runs, 65/65 levels, actions 15,536 vs
15,555 (two runs differ by their final un-prompted turn). Level-up = new maximum level (post-death re-reports excluded);
no-action turn = zero step delta; death = "The game is over." on a fresh sequence. On the 100 control runs (Duck+Qwen3.6):
- Successful runs spend 51% of their budget after their last level (mean 3,912 s); zero-level runs 100%.
- No-action turns: 1,074 of 4,636 (23%); 27% inside successful runs' stall windows.
- Deaths: 139 (bp35 36, sp80 23, sc25 9, cn04 8) — death loops concentrated in a few games.
- Untried keyboard actions during the stall: 31 of 76 keyboard runs; 24 of 37 successful-run windows (e.g. re86 never
  DOWN/RIGHT, lf52 never ACTION7/LEFT, ar25 never ACTION7/SPACE/UP).
- Mouse fixation: mean 48% of stall-window clicks on one cell (ar25 100%, cd82 84%, lf52 68%, sp80 66%, m0r0 65%).
Two candidate ORIGINAL levers follow, neither in any public variant: (A) death-loop memory (our F74-style lethal-context
memory, previously proven on r11l in our own agent), (B) exploration coverage during stall (structured "never tried on
this level" state for keys/cells). Whether either mechanism is real is being measured next (death cost; whether
level-ups are preceded by novel actions above base rate; no-action turn cost).

## 2026-09-13 — Mechanism checks: death loops are real and ours to fix, but too small to validate; coverage lever falsified

analysis/stall_mechanisms.py + analysis/death_recurrence.py on the 100 control runs (Duck+Qwen3.6):
- Deaths: 179; median 42 actions / 1,323 s of level attempt discarded per death; attempts ending in death total
  100.5 h of 220 h (upper bound). 58% are REPEAT deaths (2nd+ on the same level in the same run); 50% of repeats end
  with the IDENTICAL final action as an earlier death on that level, 35% the identical final three. Repeat deaths alone
  burn 29.7 h = 13.5% of the budget. Concentrated: bp35 40 deaths (34 repeats, 24 same final action), sp80 31, tu93 22;
  sc25/cn04/su15/ar25 repeats do not share the final action (a guard would not help there).
- Exploration coverage (lever B) is FALSIFIED in its simple form: level-ups are preceded by a never-used action 20% of
  the time vs a 29% base rate.
- No-action turns: median 132 s each; 57.6 h = 26% of budget. A sink, but the only levers are prompt-shaped (0 for 2).
Lever A (death-context memory/guard, our F74 lineage, in no public variant) is therefore REAL — and its honest expected
effect, ~7% of budget reclaimed at 0.91 levels/h, is roughly +0.1-0.3 bundle points: below the MDE (~0.9 at 3-vs-4
passes; ~0.9 on the hidden LB). It cannot be validated with the runs we can afford, so under the "understand why or it
is a guess" standard it is recorded, not proposed. Re-evaluate on the Flash-Next cells: if the stronger model still
death-loops in the same games, the same inventory quantifies it there.
Consequence: a validatable original contribution must target a LARGE effect. The largest loss is the 47% of runs that
never complete a level — the same six games every pass (cn04, dc22, g50t, sk48, tr87, wa30). Next: a per-game failure
taxonomy from the agent's own end-of-run world model (what it believed the goal/mechanics were vs what they are), and
the floor cell's inventory to see which of the six Flash-Next cracks unaided.

## 2026-09-13 (late) — Never-solved games: beliefs vs mechanics; the noise-floor question that decides what is validatable

analysis/never_solved_beliefs.py extracts each run's END-OF-RUN world model (harness-carried block, else the last
assistant world-model statement) for the six games Duck+Qwen3.6 never solves:
- cn04: goal roughly right ("reach the green frame interior", rotate/move a piece) but never executed in 228-272 actions
  with 5-7 deaths per run. Our F46 decoded cn04 L1 as a complementary interlock (pose sinks into the receptacle's void)
  and our compiled fit_search cleared it in 22 actions (v3c). Failure class: PLANNING/EXECUTION of a placement search.
- dc22: belief "match/transfer coloured pieces from left to right panel targets"; open question in its own words: "What
  is the player/cursor? How do interactions work?" — never found the interaction model. Failure class: MECHANICS.
- g50t: belief correct (maze, reach (49,43)); "previous attempt died going DOWN" — dies exploring. Failure class: DEATH
  LOOP (lever A).
- sk48, tr87, wa30: no carried world model in any of 4 passes each (being verified — a parsing miss vs the agent never
  writing one). Our own agent won wa30 L1 (F49, receptacle void-fill docking) and lists sk48/dc22/cn04/wa30 among the
  "translating controlled object at L1" class (journal 2026-09-10).
So at least 3-4 of the 6 never-solved games are the placement/docking class our compiled search handles, and v3c showed
the search wins where it fires (cn04 L1) while the model-callable delivery (tool + prompt addendum) cost more than it
gained elsewhere (10 vs 17 levels). A HARNESS-SIDE delivery — the search runs automatically on a detected stall when its
precondition holds (controlled object + void), with NO prompt change — is the candidate that keeps the gain and drops
the cost. Not built; it is a hypothesis for after the 2x2 cells land (Flash-Next may solve these games unaided).

The arithmetic that governs all of this: one hidden game flipping 0 -> L1 is worth ~+0.025 on the hidden LB (a 1-of-6
level game scores ~2.78; /110). Narrow mechanisms therefore cannot be seen against the ~0.9 MDE I estimated from
public-25's heavy tails. But the two byte-identical public copies of the Flash-Next notebook differ by only 0.16
(4.17 vs 4.33), suggesting the hidden LB is far less noisy than public-25 extrapolation implies. PRE-REGISTERED USE of
tonight's floor submission: it is a THIRD identical-code sample; the spread of {4.17, 4.33, ours} is our first empirical
hidden-LB noise floor, and it decides whether mechanism-sized contributions (+0.1-0.5) are validatable at all.

State at 23:20: floor save-run RUNNING (bank runner will validate and submit; forensics armed); Anim+Flash-Next runner
waits for it; Anim+Qwen3.6 attribution cell (Brüggen's own TAAF notebook, unmodified, save-run only) queued after that
(animqwen/cell_runner.py, cron-watched). Qwen3.8 step-3 gate paused; GB10 idle.

## 2026-09-13 (late) — Mechanism finding: Duck's world-model persistence silently fails in half the runs

The harness persists the agent's working world model ONLY from assistant CONTENT messages
(tool_agent.py:1896/1930 -> _update_summarized_knowledge_from_assistant(content) -> _extract_scientist_note, which
parses labelled blocks "World model / Goal model / Action model / Recent findings / Open questions / Plan /
Cross-level notes"). Reasoning is never mined. With Qwen3.6 thinking on, the model often answers with reasoning + a
tool call and NO content, so nothing is carried: on the 100 control runs, 44 runs (44%) contain zero assistant content
messages and 48 runs never receive a "Working world model carried from earlier turns" block. Once the 32k context
evicts old blocks, such a run has no persistent model of the game at all.

Association with outcome: P(>=1 level | any carried model) = 65% (34/52) vs 40% (19/48) without; runs with >=2 levels:
73% carried. Within-game evidence across passes is MIXED (lf52 [1,1,1,0] and sc25 [1,0,0,2] fail exactly on passes with
no carried model; r11l and sb26 succeed regardless; cn04 fails with and without). So: a real harness/model interaction
that disables a designed mechanism in ~half of runs, a moderate association, and NO causal proof — a candidate, not a
result. A harness-side fix needs no prompt change: apply the same labelled-block extractor to the reasoning text when
content is absent (checked next whether reasoning actually contains those labels). Its effect could be broad (it touches
every game), which is what a validatable contribution needs. The 2x2 cells now report carried-model prevalence (metric
added to analysis/stall_inventory.py and flashnext/floor_forensics.py; forensics re-armed), so tomorrow shows whether
Flash-Next writes content at all.

## 2026-09-13 (close) — Persistence thread closed for tonight; what runs unattended

Reasoning blocks contain the harness's labelled sections in only 3 of 25 pass-0 runs (one "World model:" hit), so
mining reasoning when content is absent would recover almost nothing. Any stronger fix (a mandatory structured turn,
eviction-aware summaries) changes the interaction protocol — prompt-shaped territory where we are 0 for 2 — and its
effect (broad but unknown) could only be validated if the hidden-LB noise floor turns out small. Status: real
mechanism, no cheap fix, candidate pending tonight's three-sample noise estimate {4.17, 4.33, ours}.

Tonight's original-work ledger, all measured on the 100 control runs, none a guess:
- Time: 91% of runs use the full budget; 47% never complete a level (same six games); successful runs stall after
  their last level for 51% of the budget. Budget reallocation: weak, not pursued.
- Deaths: repeat deaths burn 13.5% of budget; half repeat the identical final action (bp35/sp80/tu93). Real lever,
  effect ~+0.1-0.3, below the public-25 MDE; validatable only if hidden-LB noise is ~0.1.
- Exploration coverage: falsified (novel actions precede level-ups 20% vs 29% base).
- No-action turns: 26% of budget; no safe lever.
- World-model persistence silently disabled in ~half of runs; 65% vs 40% success; causation unproven; no cheap fix.
- Never-solved games: 3-4 of 6 are the placement/docking class our compiled search solves; harness-side stall fallback
  is the candidate delivery; per-game value ~+0.025 on the hidden LB, so only worth it if the noise floor is small.
Unattended overnight: floor save-run -> bank runner validates, submits, journals; forensics on its outputs (now with the
carried-model metric); Anim+Flash-Next pushed after the floor finishes (gate declared); Anim+Qwen3.6 attribution cell
after that. All cron-watched. Tools: analysis/stall_inventory.py, stall_mechanisms.py, death_recurrence.py,
never_solved_beliefs.py.

## 2026-09-13 23:20 — /loop goal set: >=2x our best WITH an original contribution; pure copies may not be submitted

User (via /loop): "beat our best score by at least 2x while also ensuring that we add our own original contribution.
merely copying others ie plagiarism is not allowed." Applied immediately: both queued runners (Duck+Flash-Next copy,
Anim+Flash-Next combination) now STOP after validation unless an ALLOW_SUBMIT file exists — neither contains anything of
ours, so neither is submitted. Their save-runs continue as the 2x2 attribution cells and the public-25 workbench
baseline. The base's hidden score is taken from the two byte-identical public submissions (4.17 / 4.33); we do not need
our own copy on the leaderboard to measure against it. The goal therefore reads: hidden score >= 2.0 from a system that
carries our own mechanism, with that mechanism's contribution attributable against the base.

## 2026-09-13 23:35 — Death-context guard replayed offline: a hard block has 18% precision → not a lever as a block

`analysis/death_guard_replay.py` on the 100 control transcripts (kaggle_gate + kaggle_ctrl3): 150 deaths. A harness-side
guard that refuses to re-execute, on the same level, a sequence whose FINAL action already ended in GAME_OVER would
intercept 47 deaths (31%), freeing 7.7 h = 3.5% of total budget — but it would also block 220 sequences that did NOT
die (5.3% of the 4,187 executed sequences; precision 47/267 = 18%). Keying on the final 3 actions: 34 intercepts vs 64
false blocks (35%). bp35 (24 vs 47) and sp80 (14 vs 70) dominate both columns: the same final action is fatal in one
board state and correct in another. Conclusion: death is state-dependent; action identity is not a usable key for a hard
block, and the transcripts carry no board state to key on. What survives is the informational form (tell the model, in
the death report, which action/step killed it and that this is the N-th death on this level by the same final action)
— cheap, harmless, but its upper bound is the 3.5% budget figure, i.e. not the 2x lever. Dropped from the shortlist
as a primary contribution; kept as a candidate add-on.

## 2026-09-13 23:55 — Mechanism confirmed: the harness ERASES the carried world model on every death; but the bigger gap is that it is usually empty

`tool_agent.py:1343-1347` (`_update_summarized_knowledge_from_step_summary`, called after every executed sequence at
1967-1968) blanks world_model/goal_model/action_model/recent_findings/open_questions/current_plan when the step summary
has `game_over` — i.e. on every death, not only on level transitions. Since RESET restarts the same level, the level's
world model is still valid at that moment and the death is the most valuable finding of the run; both are discarded.
Raw context cannot compensate for long: budget 31,744 tokens, median 21.3k chars (~5.5k tokens) per turn → ~5 turns
of raw history survive `_trim_messages_for_context`.

`analysis/death_wipe_replay.py` on the 100 control runs (150 deaths, 47 identical-final-action repeats):
- carried model present in the prompt before the fatal sequence: 35/150 (23%); absent in the death report: 35/35 (wipe
  observed 100%); re-populated median 2 turns later, never in 26%.
- repeats: 19/47 (40%) occur > 5 turns after the earlier death (raw record evicted); 18 of those had no carried model
  in between ("wipe-exposed"); 7.5 h = 3.4% of budget is spent inside such loops. bp35 has 39 deaths and a carried
  model before only ONE of them: there the problem is not the wipe, it is that the model never writes content.
Conclusion: death knowledge has three independent failure points in this harness — (1) the model-authored carried
model is absent in 77% of deaths, (2) when present it is wiped at the death, (3) the raw record is evicted after ~5
turns. A fix must not depend on the model writing content. Candidate (harness-side, uses only the run's own data):
a harness-maintained EPISODIC LEDGER — deaths (level, step, executed sequence, final action, repeat count), level-ups
(the sequence that preceded them), per-action board-change tallies — rendered into the carried block every turn,
surviving eviction, kept across deaths, reset (except cross-level part) on level transition. Upper bound of the death
part alone: 3.4-13.5% of budget; value of the rest to be measured. Not in Anim (no-op guard + animation awareness) or
in Tufa (model-authored notes only).

## 2026-09-13 23:37 — Built: EPISODE LEDGER patch (our contribution), bundle, notebook, runner, pre-registration

`ledger/apply_ledger_patch.py` patches the pristine Tufa `tool_agent.py` (535ee88b → bba3c7053fab; keithtyser's copy is
byte-identical to Tufa's, so the floor cell is an exact control): (1) `_EpisodeLedger` — harness-recorded deaths (executed
sequence, final action, repeat count), level-ups (preceding sequence), per-action board-change tallies — rendered into
every prompt under its own header (the "Working world model carried" metric stays comparable), kept across GAME_OVER,
cleared on level transition; (2) the model's own notes are no longer wiped on GAME_OVER. Hardened for unpickled solver
instances (`benchmark_initial.pkl` skips `__init__`). Unit-tested (`ledger/test_ledger.py`). Bundle
`raoulbiagioni/taaf-ledger-flashnext-bundle` = keithtyser's bundle + this one file + `ledger-patch/` provenance + README
with credits (dataset ready). Notebook `ledger_kaggle/taaf-duck-ledger-flashnext.ipynb` = floor notebook with our bundle
as source 0 and a fail-fast that asserts `_EpisodeLedger` and the patched sha ("LEDGER ACTIVE: True").
Queue re-ordered for the loop goal: floor (running) → LEDGER → Anim+Flash-Next → Anim+Qwen3.6; the ledger runner pushes
only after the floor finishes AND `ledger/SMOKE_OK` exists (local bp35 smoke on the patched harness, running now against
the local Qwen3.6-35B-A3B server). Gates and predictions frozen in `ledger/PREREG.md` (P1: repeat deaths beyond the
5-turn horizon < half the control share; P3: ledger rendered in 100% of death transcripts; harm screen 0.75 x floor).
Offline replays that shaped this: a HARD death guard has 18% precision (dropped); the wipe is real but is the smaller
half of the loss (the carried model is usually absent), hence a model-independent ledger rather than a prompt request.

## 2026-09-14 00:05 — Local smoke #1 tested the WRONG tree (editable install); re-running against the patched original

The first bp35 smoke (exit 0, 5 deaths, 12 turns) rendered the ledger 0 times: the `ARC3-Inference-ledger` copy's
`.venv` is an editable install whose finder maps `inference` to the ORIGINAL `duck-harness/ARC3-Inference` path, and
the copy is an untracked directory inside the same git repo, so both the runtime import and the experiment snapshot
were the pristine file (sha 535ee88b). Lesson (same family as "check the thing, not a name pattern"): a copied tree
with a copied venv still runs the original code; verify the sha of the module the process actually imported.
Fix: patch applied in place to the original tree (git-tracked, revertable; the experiment's git_info.txt records the
diff), smoke re-launched with the server already up. The original is reverted after the smoke.

## 2026-09-14 00:20 — Local smoke #2 PASSED on the patched module; v1.1 refinement; smoke #3 running

Smoke #2 (experiment 20260914_000031_ledger_smoke, snapshot sha bba3c7053fab, bp35, 12 min): 15 turns, 2 deaths, the
ledger rendered in 13/15 prompts, and after death #1 every later prompt carried "death #1 at action 64: last executed
[MOUSE(row=63, col=58) ... MOUSE(row=63, col=63)]"; the model-authored carried block also rendered 13 times (no wipe).
The only Traceback in the transcript is the model's own sandbox NameError. Refinement before Kaggle (v1.1, sha
8dfa55387103): the per-action tally is aggregated by action family (MOUSE(row,col) → MOUSE), because on click games
the line listed eight distinct coordinates — same information, a tenth of the tokens. Bundle dataset version 2 pushed,
notebook fail-fast and PREREG updated to the new sha; smoke #3 (20260914_001716_ledger_smoke) running on it.

## 2026-09-14 00:35 — Smoke #3 PASSED (v1.1); SMOKE_OK signed; ledger cell armed to push after the floor

Smoke #3 (20260914_001716_ledger_smoke, sha 8dfa55387103): 14 turns, 0 deaths this time, ledger in 12/14 prompts with the
family-aggregated tally ("MOUSE 20 (20), LEFT 7 (7), RIGHT 7 (7)"), no harness traceback; smoke #2 already exercised the
death path with the same code. Kaggle dataset v2 verified by download (tool_agent.py sha matches). `ledger/SMOKE_OK`
written; the ledger runner pushes `taaf-duck-ledger-flashnext` the moment the floor save-run leaves WAIT_SAVE. Original
local Tufa tree restored to 535ee88b; local vLLM server stopped (it held 119 of 121 GB and was getting my harness
tasks OOM-killed).

## 2026-09-14 00:42 — PREREG amendment 1 (before results): P1 reported with a binomial p-value, not a submission block

Power check on the pre-registered P1 block: at ~35 deaths per cell, the block fails ~38% of the time even if the ledger
truly halves the beyond-horizon repeat rate, and passes ~18% of the time by chance with no effect. Amended before any
result: P1 is reported (observed vs expected at the control rate 12.7%, one-sided binomial p); submission blocks only on
quality gates + the 0.75 x floor harm screen; a P1 non-result is recorded as "mechanism effect not demonstrated at
n = 25" and no mechanism claim is made until a further cell is pooled. Runner updated and restarted (smoke_ok=True).

## 2026-09-14 — Episode ledger + Flash-Next save-run PUSHED

raoulbiagioni/taaf-duck-ledger-flashnext v1 pushed after the floor save-run finished (floor public-25 bundle None). Gates per ledger/PREREG.md: 25 runs, 25 transcripts, no crashes, Flash-Next served, 'LEDGER ACTIVE: True' in the log, ledger rendered in >= 1 transcript, public-25 bundle >= 0.75 x floor cell bundle. Then submit with credit.

## 2026-09-14 — Flash-Next floor: save-run VALID

```
  OK   runs == 25
  OK   transcripts == 25
  OK   no crashed runs
  OK   Flash-Next named in kernel log
  OK   bundle 3.869 >= floor 1.589
```
bundle 3.869 (Duck+Qwen3.6 control 1.589), levels 26, request errors/run 1.00. Submitting.

## 2026-09-14 01:20 — Floor cell landed: Duck + Flash-Next public-25 = 3.869 (not submitted: pure copy); ledger cell running

Floor save-run (raoulbiagioni/taaf-duck-flashnext v1, byte-identical to keithtyser's notebook) VALID: bundle 3.869,
26 levels (21/25 runs >= 1 level) vs 1.589 / 65 levels / 53 of 100 for Duck + Qwen3.6. Per policy it is NOT submitted
(runner stops at SUBMIT without ALLOW_SUBMIT); it is the exact control for our ledger cell.
Mechanism-relevant findings on this base (analysis/death_wipe_replay.py, ledger/analyze_cell.py):
- Flash-Next writes a model-authored world model in 25/25 runs (Qwen3.6: 52/100) — failure point (1) of the death-
  knowledge loss ("carried model absent") largely disappears on this base; the wipe (2) and eviction (3) remain: of 19
  deaths, 12 had a carried model before the fatal sequence and 10 of those lost it in the death report; all 3
  identical-final-action repeats occurred beyond the 5-turn horizon (gaps 7, 11, 11).
- Deaths are rarer (0.76/run vs 1.5/run) and repeat loops cost 1.8% of budget (vs 3.4%), so the ledger's headroom on
  this base is smaller than on Qwen3.6; its main active ingredient here is keeping the model's own notes across death.
Ledger cell: pushed 01:14:55; Kaggle created it under the TITLE-derived slug taaf-duck-episode-ledger-on-flash-next
(the metadata id slug is ignored for new kernels) — runner and metadata realigned; the harm screen now re-reads the
floor bundle (3.869 → threshold 2.902) at validation. Expected finish ~03:45, then Anim+Flash-Next, then Anim+Qwen3.6.

## 2026-09-14 — Floor (Duck + Flash-Next) failure inventory, automatic

Totals: {"bundle": 3.869, "levels": 26, "games_with_a_level": 21, "req_err_per_run": 1, "dead_s_per_run": 93, "text_only_rate": 0.002, "noop_repeats_total": 0, "tokens_per_run": 81097, "runs_with_any_carried_model": 25, "runs_with_zero_assistant_content": 0}

| game | lv | score | actions | act/base per lv | text-only | req_err | dead s | noop rep |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| ft09 | 3/6 | 28.57 | 56 | [0.47, 0.58, 0.78] | 1 | 1 | 114 | 0 |
| m0r0 | 2/6 | 14.29 | 86 | [0.93, 0.33] | 0 | 1 | 106 | 0 |
| tu93 | 2/9 | 5.59 | 52 | [1.16, 1.06] | 0 | 1 | 64 | 0 |
| cn04 | 1/6 | 4.76 | 37 | [0.83] | 0 | 1 | 38 | 0 |
| r11l | 1/6 | 4.76 | 43 | [0.73] | 0 | 1 | 99 | 0 |
| dc22 | 1/6 | 4.76 | 82 | [0.54] | 0 | 1 | 108 | 0 |
| tr87 | 1/6 | 4.59 | 71 | [1.02] | 0 | 1 | 58 | 0 |
| vc33 | 2/7 | 3.44 | 199 | [2.71, 1.56] | 0 | 1 | 6 | 0 |
| ka59 | 1/7 | 3.33 | 49 | [1.04] | 0 | 1 | 161 | 0 |
| lp85 | 1/8 | 2.78 | 38 | [0.47] | 0 | 1 | 128 | 0 |
| ar25 | 1/8 | 2.78 | 104 | [0.66] | 0 | 1 | 14 | 0 |
| re86 | 1/8 | 2.78 | 49 | [0.96] | 0 | 1 | 146 | 0 |
| sb26 | 1/8 | 2.78 | 108 | [0.5] | 0 | 1 | 12 | 0 |
| tn36 | 1/7 | 2.29 | 152 | [1.25] | 0 | 1 | 121 | 0 |
| wa30 | 1/9 | 2.22 | 246 | [1.0] | 0 | 1 | 67 | 0 |
| su15 | 1/9 | 2.03 | 88 | [1.05] | 0 | 1 | 27 | 0 |
| ls20 | 1/7 | 1.92 | 70 | [1.36] | 0 | 1 | 76 | 0 |
| lf52 | 1/10 | 1.82 | 155 | [0.62] | 0 | 1 | 45 | 0 |
| sp80 | 1/6 | 0.75 | 197 | [2.51] | 1 | 1 | 121 | 0 |
| bp35 | 1/9 | 0.44 | 70 | [2.24] | 0 | 1 | 181 | 0 |
| s5i5 | 1/8 | 0.05 | 209 | [7.6] | 0 | 1 | 117 | 0 |
| sc25 | 0/6 | 0.0 | 108 | [] | 0 | 1 | 154 | 0 |
| sk48 | 0/8 | 0.0 | 154 | [] | 0 | 1 | 147 | 0 |
| cd82 | 0/6 | 0.0 | 116 | [] | 0 | 1 | 142 | 0 |
| g50t | 0/7 | 0.0 | 126 | [] | 0 | 1 | 85 | 0 |

Written by flashnext/floor_forensics.py for the original-work layer: where the new floor loses is the target.

## 2026-09-14 — NOT submitted (policy: no pure copies)

raoulbiagioni/taaf-duck-flashnext v1 validated (bundle 3.869222746158104) but not submitted: it contains no original component. Create /home/raoulbia/projects-misc/kaggle-arc-agi/flashnext/ALLOW_SUBMIT to override.

## 2026-09-14 — Anim + Flash-Next save-run PUSHED

raoulbiagioni/taaf-duck-anim-flashnext v1 pushed after the floor save-run finished (floor public-25 bundle 3.869222746158104). Gate declared in advance: 25 runs, 25 transcripts, no crashes, Flash-Next served, 'ANIM ACTIVE: True' in the log, and public-25 bundle >= 0.5 x max(floor bundle, 1.589). Then submit with credit.

## 2026-09-14 — Episode ledger + Flash-Next: save-run VALID

```
  OK   runs == 25
  OK   transcripts == 25
  OK   no crashed runs
  OK   Flash-Next named in kernel log
  OK   LEDGER ACTIVE banner
  OK   ledger rendered in >= 1 transcript (25 of 25; 13 with a death)
  OK   bundle 7.168 >= 0.75 x floor cell bundle (3.869222746158104) = 2.902
```
bundle 7.168 (Duck+Qwen3.6 control 1.589), levels 35, request errors/run 0.96. Submitting.

## 2026-09-14 — Episode ledger + Flash-Next SUBMITTED

Submission 56219787 from raoulbiagioni/taaf-duck-episode-ledger-on-flash-next v1; status PENDING. Base (Duck+Flash-Next, unmodified) scored 4.17-4.33 in public copies; our component is the episode ledger.

## 2026-09-14 — Anim + Flash-Next: save-run VALID

```
  OK   runs == 25
  OK   transcripts == 25
  OK   no crashed runs
  OK   Flash-Next named in kernel log
  OK   ANIM ACTIVE banner
  OK   bundle 5.503 >= 0.5 x max(floor 3.869222746158104, 1.589) = 1.935
```
bundle 5.503 (Duck+Qwen3.6 control 1.589), levels 34, request errors/run 1.00. Submitting.

## 2026-09-14 — NOT submitted (policy: no pure copies)

raoulbiagioni/taaf-duck-anim-flashnext v1 validated (bundle 5.502712742401068) but not submitted: it contains no original component. Create /home/raoulbia/projects-misc/kaggle-arc-agi/animflash/ALLOW_SUBMIT to override.

## 2026-09-14 07:35 — Overnight results: LEDGER cell 7.168 (submitted), Anim+Flash-Next 5.503 (not submitted), floor 3.869

Session was down 01:52-07:28; the detached runners did their jobs. Public-25 (same base, same night):
- floor (Duck + Flash-Next, unmodified): 3.869, 26 levels (21/25 runs >= 1)
- LEDGER (ours, episode-ledger-v1.1): 7.168, 35 levels (19 runs); all gates passed; SUBMITTED 03:53 as 56219787 (PENDING)
- Anim + Flash-Next (unmodified components): 5.503, 34 levels (21 runs); VALID, NOT submitted (policy)
- Anim + Qwen3.6 attribution cell: save-run QUEUED 07:18.
Pre-registered mechanism test for the ledger (PREREG.md, amendment 1): P1 NOT supported — 4 of 23 deaths were
identical-final-action repeats beyond the 5-turn horizon (17.4%) vs 2.9 expected at the control rate; one-sided
binomial p = 0.84. P3 holds (ledger rendered in 13/13 death transcripts). P2 2.6% vs 1.8% (no reduction). P4 84% vs
100%. So the model, with the fatal sequence in front of it, still repeated the final action in 4 cases; the mechanism
"ledger prevents repeat deaths" is not demonstrated at n = 25, as the amendment foresaw; no mechanism claim is made.
The public-25 gain (+3.3 bundle, +9 levels; ar25/ft09/lp85/vc33/cd82/ka59/s5i5/re86 up; bp35/ls20/m0r0/tn36/tr87
down) is a single cell against a single control cell; the identical-code Qwen3.6 cells differed by 0.31 bundle and
~1 level per 25, and Anim (a different mechanism) also gained +8 levels on the same base — so a low floor draw is a
live explanation. What decides it: the hidden score of 56219787 vs the base's 4.17/4.33, and replicate cells.
Anim's pre-registered prediction (ft09/sb26 improve) FAILED on Flash-Next: ft09 2 levels vs floor 3, sb26 1 vs 1; its
gains came from dc22/r11l/sc25/su15/lp85/vc33. Both "improvements" therefore currently lack a demonstrated mechanism.

## 2026-09-14 07:55 — Where the ledger cell's levels came from (mechanism-level readout; no claim survives yet)

analysis/postdeath_levels.py, level_gaps.py, stall_inventory.py on the three Flash-Next cells:
- Levels after a run's first death: floor 3, ledger 4, anim 5 — the death-retention mechanism did not produce the gain;
  the ledger's extra levels are in death-free multi-level games (ar25 3 vs 1, ft09 4 vs 3, lp85 4 vs 1, vc33 3 vs 2,
  cd82 2 vs 0, ka59 2 vs 1, re86 2 vs 1, s5i5 2 vs 1) with fewer first levels (19 runs vs 21).
- First-level time with no-level runs censored at the 132-min budget: medians floor 39.2, ledger 45.3, anim 49.0 min;
  ledger vs floor permutation p = 1.0 — NOT faster to the first level (the uncensored 26 vs 37 min was a survivor effect).
- Subsequent level-ups: 16 (ledger) vs 5 (floor) vs 13 (anim); gap between consecutive levels ~30-35 min in all three.
  Successful runs stall after their last level for 39% of budget (ledger) vs 54% (floor) vs 42% (anim).
- No-wipe part confirmed active (0 of 11 carried models lost at death, vs 10 of 12 in the floor).
Reading: the designed mechanism (death knowledge) is not what moved; what moved is 2nd+ level completion in games whose
levels repeat a structure. Candidate explanation that IS in the patch: the ledger's "Level-ups this run: level a->b
after [sequence]" and per-family tally lines give a compact record of what worked on the previous level. Alternative
explanation: a low floor draw (Anim, a different mechanism, also gained +8 levels on the same base). Replicates queued
(replicates/: floor #2 after the Anim+Qwen cell, ledger #2 after floor #2; save-runs only) to measure the cell-to-cell
noise on this base before any claim; the hidden score of 56219787 vs 4.17/4.33 is the other arbiter.

## 2026-09-14 08:20 — GPU quota: 27.2 of 30 h used (refresh 2026-09-19); one cell left this week → ledger #2

Kaggle MCP (authenticated with the CLI's KGAT token as a bearer header; the OAuth flow's localhost callback cannot
reach this box) reports gpu time_used 98,073 s of 108,000 s. Only ~2.8 h remain until Saturday: exactly one save-run.
Decision: spend it on LEDGER #2 — a replicate of our cell refutes or confirms 7.168 in either direction, whereas a
second floor cell is informative only if it comes out high. Anim+Qwen3.6 cell (queued, Qwen3.6, no submission value)
deleted; floor v2 (queued) to be cancelled by the user in the UI (no session id is exposed to the MCP for a queued
run); ledger #2 then pushes automatically (replicates/ledger2 waits on floor2's status).

## 2026-09-14 09:00 — Tidy-up: docs/STATUS.md is now the single oversight page

Cron reduced to the two live runners (ledger submission watcher, ledger #2 replicate); watchdogs for xgpt, gptoss,
floor, anim, animqwen and floor2 removed (all have RUNNER_FINISHED). Removed the unused 378 MB ARC3-Inference-ledger
copy (its venv imported the original tree; smokes patch the original and revert). docs/STATUS.md states the end goal,
the score table, the 48-hour decision tree, the live machinery and the standing rules; update it, not the journal,
for "where are we". Working tree still uncommitted (analysis/, ledger/, replicates/, runner dirs) — commit when asked.

## 2026-09-14 10:10 — Recipe-reuse probe (existing cells) and a local pilot while Kaggle quota is exhausted

analysis/recipe_reuse.py: after a level-up, the model's next sequences reuse the recipe's action families ~fully in all
three cells (overlap 1.00 / 0.98 / 0.97 — the family metric is too coarse to separate them). What differs is whether the
NEXT level then gets completed: floor 3/20 (15%), ledger 13/26 (50%), anim 9/26 (35%); prompts to that next level
(median 9 / 15 / 13) are not shorter. So the ledger cell's gain is "keeps going after a level-up", not speed — still
consistent with either the level-up/tally lines or a low floor draw. The box is idle until Saturday's quota refresh, so:
local pilot (local/run_pilot.sh): 8 multi-level games (sp80 excluded), 60-min budget, base harness (pristine 535ee88b),
Qwen3.6-35B-A3B-FP8 on the local vLLM, to measure turns/game under 8-way load and whether local cells are comparable
enough for base-vs-ledger replicates and ablations this week.

## 2026-09-14 — replicate cell ledger2 (raoulbiagioni/taaf-duck-episode-ledger-on-flash-next v2) landed: bundle 5.090, levels 33 (25 runs, 25 transcripts)

Save-run only (no submission). Outputs in /home/raoulbia/projects-misc/ledger_kaggle/saverun_output_v2. Written by replicates/saverun_cell.py.

## 2026-09-14 10:45 — DECISIVE: the ledger has no detectable public-25 effect; our floor cell was a low draw

Ledger #2 (taaf-duck-episode-ledger-on-flash-next v2): bundle 5.090, 33 levels (19 runs >= 1), P1 3/30 deaths beyond
the horizon (p = 0.28; pooled over both ledger cells 7/53 = 13% vs control 13%), ledger rendered in 9/9 death
transcripts, per-game pattern close to cell #1 (mean |diff| 0.4 levels). Then the independent base sample: keithtyser's
OWN public-25 run of the byte-identical base (kernel duck-qwen3-8-flash-next-nvfp4-mtp, outputs pulled to
public_notebooks/keithtyser_output): bundle 6.759, 36 levels, 19 runs >= 1.
Identical-code cells of this base therefore span 26-36 levels and 3.9-6.8 bundle; ledger cells (35, 33) and Anim (34)
are inside that span. Conclusion: no effect attributable to the ledger (or to Anim) on public-25; the "+9 levels" was
our floor cell being the low draw. The death-retention mechanism showed nothing in either cell. Claim status: NONE.
What we learned that matters: (1) public-25 noise on this base is ~±5 levels per cell — harness nudges with effects of a
few levels are unvalidatable here; (2) the only levers that escape this are deterministic ones (a component that
solves a game every time is measurable per game, not per bundle); (3) the hidden set (110 games, identical copies
0.16 apart) is the better instrument, but one submission a day. Next lever: harness-side fallback that solves the
never-solved placement-class games (g50t, sk48 in 0/4 cells; sc25, tn36, dc22, m0r0 in <= 1/4) — a general search over
inspected board state, not game-specific ground truth. Local pilot on the box decides where that gets developed.

## 2026-09-14 10:50 — Restart-on-no-progress falsified from data; local pilot; the hidden set is the instrument now

analysis/restart_sim.py on the five identical-base cells (floor, ledger x2, anim, keithtyser; 25 games x 5 = 125 runs,
first-level times from actions_per_level + history wallclock): baseline 19.8 first levels per 25 games; a restart of
no-level runs at T = 30/40/50/60/75/90 min nets -0.12/+0.04/-0.24/-0.44/-0.28/+0.08 — gains from fresh attempts are
cancelled by lost late successes (20 of 99 first levels arrive after 60 min; sk48 never, g50t 1/5, sc25/m0r0/tn36 2/5).
Not a lever. Cheap negative result, no GPU spent.
Local pilot (8 multi-level games, 60 min, base harness, Qwen3.6-35B-A3B, 8-way): ~4 min/turn (comparable to Kaggle's
4.3 min/turn at 28-way) but the local model is far weaker (1 level in 8 games in 60 min vs Flash-Next's 9-50 min first
levels on the same games) — local cells can test harness mechanisms, not Flash-Next-specific questions.
Plan: the hidden set (110 games; identical copies 0.16 apart) is the only instrument that can see effects below the
public-25 noise. Our ledger submission (56219787) is hidden sample #1 of our system; tomorrow's slot submits ledger
kernel v2 as sample #2 (same code, no GPU quota needed). Two samples of ours vs the base's 4.17/4.33 decide whether
the ledger has a hidden-set effect at all. No further public-25 cells for harness nudges.

## 2026-09-14 — Episode ledger + Flash-Next scored 2.6 on the hidden leaderboard

Submission 56219787: **2.6** vs our previous best 1.0 (Duck + Qwen3.6) and the unmodified base's public copies 4.17 / 4.33.

## 2026-09-14 13:25 — Hidden score 2.60 (ours, ledger v1): below the base's public copies; what it does and does not mean

Ours (Duck + episode ledger on Flash-Next, 56219787): hidden **2.60**. Numerically 2.6x our previous best (1.00), but the
base's public copies show 4.17 (keithtyser, team best over 81 submissions) and 4.33 (wuliao0, team best) — leaderboard
scores are best-of-N, not single samples, so the base's typical single-run hidden score is unknown and my earlier
"identical copies differ by 0.16 → noise floor 0.16" was optimistic. Still, one sample of ours at 2.60 vs bests of
4.17-4.33 is a large gap (-1.6), while public-25 (2 ledger cells, 33-35 levels vs base 26-36, no request errors) showed
no harm. Candidates: (a) a hidden-run infrastructure fault (a 9-h, 110-game run; server restart or timeouts would cut
games; no episode logs are exposed for this competition — list_submission_episodes returns {}); (b) real harm on the
hidden games that public-25 cannot see; (c) the base itself runs lower than its best-of-N scores. Decision: tomorrow's
slot re-submits the identical kernel v1 (hidden sample #2 of ours) — ~4.2 → fluke; ~2.6 → consistent, and then a
single-run BASE control is needed to attribute (that is a pure-copy submission, which needs the user's explicit OK as
a declared control, never selected as final). Effect status of our component: UNDETERMINED (public-25 null, hidden -1.6
on one sample against best-of-N references).

## 2026-09-14 14:05 — Colab Pro linked: GPU quota 45 h/week (15.4 h left this week); base control save-run launched

User linked Colab Pro to the Kaggle account: total_time_allowed 162,000 s (45 h), 29.6 h used, 15.4 h left until
Saturday. User approved a declared base control ("control OK"). Launched: taaf-duck-flashnext-control (byte-identical
to keithtyser's notebook; title == slug this time) as a full public-25 save-run — it is both the control's submission
artifact and the floor #2 sample we had to cancel this morning. Schedule: 15 Sep 01:05 identical re-submission of our
ledger v1 (hidden sample #2, ours); 16 Sep 01:05 the control (declared, credited, never selected as final) once its
save-run is DONE. Both cron'd; runners detached. Effect status of our component: undetermined until both land.

## 2026-09-14 14:10 — Built the no-wipe-only ablation (ours) to keep the hidden-set pipeline full

nowipe/: one-condition patch (GAME_OVER no longer wipes the carried world model; sha 2195e4810793), bundle dataset
raoulbiagioni/taaf-nowipe-flashnext-bundle (keithtyser's bundle + that one file + provenance + credits), notebook
taaf-duck-nowipe-flashnext (floor notebook + sha-checked "NOWIPE ACTIVE" fail-fast), runner queued behind the control
save-run (replicates/nowipe). PREREG frozen: P1 notes lost at death 0% vs control 83%; no public-25 score prediction;
hidden expectation "no harm". Submission no earlier than 17 Sep (after the ledger replicate and the base control).
Cron pruned of the finished ledger watchers. Box otherwise idle; Kaggle: control RUNNING since 13:52.

## 2026-09-14 — replicate cell control (raoulbiagioni/taaf-duck-flashnext-control v1) landed: bundle 7.346, levels 36 (25 runs, 25 transcripts)

Save-run only (no submission). Outputs in /home/raoulbia/projects-misc/flashnext_control_kaggle/saverun_output. Written by replicates/saverun_cell.py.

## 2026-09-14 — replicate cell nowipe (raoulbiagioni/taaf-duck-nowipe-flashnext v1) landed: bundle 6.052, levels 32 (25 runs, 25 transcripts)

Save-run only (no submission). Outputs in /home/raoulbia/projects-misc/nowipe_kaggle/saverun_output. Written by replicates/saverun_cell.py.

## 2026-09-14 19:40 — Control and no-wipe cells landed: public-25 picture complete (7 identical-base cells), nothing detectable

Base control (copy, credited; taaf-duck-flashnext-control v1): 7.346 / 36 levels — agrees with keithtyser's own 6.76 / 36
and confirms our first floor cell (3.87 / 26) was the low draw. Base cells: 26, 36, 36 levels (mean 32.7). Ours:
ledger 35, 33; no-wipe-only 32 (mean 33.3). Anim 34. Per game the seven cells scatter by 0-3 levels (lp85 1-5, tn36 0-2,
cd82 0-3): public-25 cannot rank any of these variants; no score claim of any kind.
No-wipe cell (ours, 6.052 / 32): NOWIPE ACTIVE banner present; PREREG P1 HOLDS — carried notes lost at death 0 of 27
(control 11 of 11); re-population median 1 turn. So the mechanism is exactly as designed and its score effect is
undetectable here, as pre-registered. Request errors ~1/run in all cells (no infrastructure difference between ours
and the base on public-25).
Hidden-set schedule unchanged: 15 Sep 01:05 our ledger v1 re-submission (sample #2); 16 Sep 01:05 base control
(single-run baseline); 17 Sep earliest: no-wipe. Effect status of our components on the hidden set: undetermined
(ledger: one sample at 2.60 vs base team-bests 4.17/4.33; no-wipe: untested).

## 2026-09-15 07:25 — Ledger v1 re-submitted as hidden sample #2 (56241043, PENDING)

The 01:05 cron created submission 56241043 (identical kernel v1 of our ledger notebook; description declares it a
replicate of 56219787 = 2.60). The script's success grep missed the CLI wording, so the 01:20/01:40 retries hit the
daily limit (HTTP 400) — harmless; marker written by hand and the control script now verifies success from the
submissions list. Score expected 12-18 h after 01:05 → this afternoon/evening. Control submission remains scheduled
for 16 Sep 01:05.

## 2026-09-15 10:20 — Hidden sample #2 = 2.93 (ours, ledger v1): consistent with 2.60; not a run fault

56241043 (identical kernel v1 of our ledger notebook): 2.93. Two identical-code hidden samples of ours: 2.60 / 2.93 →
mean 2.77, spread 0.33 (first honest single-code hidden noise estimate; larger than the 0.16 I inferred from two
other teams' bests). Reading: our system's hidden level is ~2.8. Whether that is harm (base single-run ~4.2) or the
base's own single-run level (its 4.17/4.33 being best-of-N) is decided by tonight's declared control (16 Sep 01:05).
Branches, declared now: control ≈ 4.2 → the ledger harms hidden games by ~1.4 despite public-25 parity, and the
no-wipe-only ablation (17 Sep slot) tells whether the harm is the ledger text or the no-wipe itself; control ≈ 2.8 →
ours is neutral on the hidden set (no harm, no gain), the 2x-our-best line is met numerically by a system carrying our
component, and the no-wipe sample still goes in as the cleanest single-mechanism reading. Either way the no-wipe cell
is submitted 17 Sep (gated on the control having gone in). Effect status of our components: ledger — consistent
~2.8 on hidden, sign vs base pending; no-wipe — untested.

## 2026-09-15 10:20 — Our variants die more (public-25): perseveration as the candidate harm mechanism; selective-wipe fix

analysis/perseveration.py over the Flash-Next cells: deaths per run — base 0.76 (floor), 0.88 (control); ledger 0.92,
1.20; NO-WIPE 1.40; anim 0.88. Fatal final action re-executed within the next 3 sequences on the same level: base
47% / 55%; ledger 61% / 63%; no-wipe 66%; anim 64% (Anim keeps the stock wipe, so the repeat rate alone is not ours;
the death RATE is where our two variants separate). Hypothesis (declared before Wed/Thu results): removing the wipe
keeps the PLAN that led to the death, so the agent re-executes it; deaths are cheap on public-25 (score parity) but
not on death-heavy hidden games (ours ~2.8 vs base bests 4.2). Test: Thu's no-wipe hidden sample ≈ 2.8 supports it
(and then the ledger text is exonerated); ≈ 4.2 refutes it (then the ledger text is the harm).
Fix candidate (ours, mechanism-explicit): SELECTIVE WIPE on GAME_OVER — keep world/goal/action models and cross-level
notes (still valid: RESET restarts the same level), clear the plan and open questions, and prepend to recent findings
a harness-written line "GAME_OVER at action N after [sequence]: the previous plan failed". Build today, save-run
tonight (quota 15 h), pre-register, Friday's slot.

## 2026-09-15 — replicate cell selwipe (raoulbiagioni/taaf-duck-selwipe-flashnext v1) landed: bundle 4.954, levels 29 (25 runs, 25 transcripts)

Save-run only (no submission). Outputs in /home/raoulbia/projects-misc/selwipe_kaggle/saverun_output. Written by replicates/saverun_cell.py.

## 2026-09-15 — Selective-wipe cell (ours) save-run: PREREG gate FAILED

```
  OK   runs == 25
  OK   transcripts == 25
  OK   no crashed runs
  OK   Flash-Next named in kernel log
  OK   SELWIPE ACTIVE banner
  FAIL bundle 4.954 >= 0.75 x control 7.346 = 5.51
  OK   P1 deaths/run 0.72 <= 0.9 (base 0.76-0.88, no-wipe 1.40)
```
selwipe  deaths  18 (0.72/run, 10 runs) | fatal action repeated in next seq 33%, within 3 50% | same family next 33%, within 3 50% | prompts between deaths median 14.0
fatal-action repeat within 3: 50% (base 47-55%, no-wipe 66%)
runs=25 deaths=18: carried model present before the fatal sequence in 15 (83%); of those, absent in the death report (wipe observed) 0 (0%)
Submission BLOCKED by the pre-registered gate.

## 2026-09-15 12:15 — local Flash-Next becomes possible; setup launched (copy: recipe; purpose: our ablations)
- Web survey (user request): three community recipes (blazux/qwen3.8-Flash-DGX, tonyd2wild, 0xBakeer; late Aug–14 Sep 2026)
  run Qwen3.8-Flash-Next NVFP4 on ONE DGX Spark/GB10 by leaving the 48 GiB n-gram (PLE) table on NVMe and
  mmap-reading 16 rows/token. Resident weights ~75 GiB, KV pool 580k–1M tokens, decode 26–44 tok/s single
  stream, ~100 tok/s at 4 streams, 267 tok/s at 48 streams. Corrects the earlier belief that the box cannot host it.
- Kaggle comparison (control vllm log): 94.4 GiB free GPU, only 5 GiB KV (105k tokens) → 6 games decoding, 18 waiting;
  job aggregate 240–280 generated tok/s. Duck sends a grid PNG each turn (vision_context.py; MM cache hits 13.8%).
- Blocker to verify: none of the recipes mention vision. Must smoke-test an image request before trusting local runs.
- Launched (user-approved): `~/local-llm/run_setup.sh` detached → builds image `qwen38-flash-dgx`, downloads
  RadixArk/Qwen3.8-Flash-Next-NVFP4 (the Kaggle checkpoint) into the HF cache, profile `published` (no hybrid rewrite).
  Housekeeping manifest with removal commands: `local/flashnext/MANIFEST.md`.
- Kaggle plan unchanged: selwipe save-run RUNNING (gate ~13:00), control submits 16 Sep 01:05, no-wipe 17 Sep, selwipe 18 Sep.

## 2026-09-15 12:48 — selective-wipe cell (ours, sel-wipe-v1) landed: mechanism P1 HOLDS, bundle gate FAILS → not submitted
- 25/25 runs, banner OK, bundle 4.954 / 29 levels (20 runs ≥1). Control 7.346 / 36; cells span 3.9–7.3 so 4.95 is within public-25 noise.
- P1 (pre-registered, transcript level): notes present after death 15/15 applicable (0 wiped; stock wipe: 11/11 lost);
  deaths/run 0.72 (control 0.88, floor 0.76, no-wipe 1.40; gate ≤ 0.9 ✓); fatal action re-executed within 3 seqs 50%
  (control 55%, no-wipe 66%; gate ≤ 55% ✓); prompts between deaths median 14 (control 6, no-wipe 5).
  → keeping the world model while discarding the failed plan removes the perseveration that no-wipe introduced. First
  transcript-level effect of ours that is in the predicted direction on all three measures (single cell, n=18 deaths).
- Gate `bundle ≥ 0.75 × control = 5.51` FAILED (4.954). Frozen PREREG: cell NOT submitted; `submit_selwipe.sh` (18 Sep) stays
  blocked (needs GATE_OK). 18 Sep slot unused unless the user decides otherwise. Note for the record: the 0.75×control gate was
  set against a control that is itself a high draw; a mis-calibrated gate is still a gate — no post-hoc amendment.
- What would legitimately unblock: a NEW pre-registered public-25 selwipe cell (2.5 h quota, ~8 h left) or local runs on the
  box once Flash-Next serves (setup in progress) — both must be declared before results.

## 2026-09-15 14:30 — Qwen3.8-Flash-Next (RadixArk NVFP4, the Kaggle checkpoint) serves on the box; vision works
- Setup 64 min (image 20.7 GB + 126 GB weights), first load 13.4 min, KV pool 276k tokens (Kaggle 105k).
- Vision smoke test PASS: Duck-style grid PNG described correctly. Text smoke: coherent, deterministic, prefix cache hits.
- Decode: 13–16 tok/s single stream; 43 tok/s @8 streams; 77 tok/s @24 streams (Kaggle job ≈ 250) → ~3× slower at 25-way.
  ⇒ a public-25 pass with per-game budget ×3 ≈ 6–7 h wall-clock, no Kaggle quota. Use: harness mechanism ablations
  (ours: selective wipe vs control) with the exact model; NOT a hidden-score instrument.
- Guide updated: ~/docs/guides/20260909_local-ai-hardware-for-agentic-llm-dev.md; manifest local/flashnext/MANIFEST.md.
- Next: wire Tufa's harness to http://localhost:18300/v1 (aarch64: cannot use keithtyser's pinned x86 vLLM wheel — the
  harness client only needs an OpenAI endpoint), 2-game pilot, then a pre-registered local selwipe-vs-control cell overnight.

## 2026-09-15 17:20 — local pilot #1 (base harness, 2 games, 20 min): every turn timed out; lesson, not a defect of the model
- Result: 3 actions total. Cause: the harness's default `--analyzer-timeout 120` (read timeout on the chat request). On Kaggle a
  turn finishes in ~67 s (118 actions / 7921 s median); locally a thinking turn at 13–16 tok/s single-stream takes 100–200 s, so
  every request was abandoned at 120 s while the server kept generating. Fix: ANALYZER_TIMEOUT / LOCAL_ANALYZER_TIMEOUT ≫ 120.
- Implication for cell design: Kaggle ≈ 10 generated tok/s per game (250 aggregate / 25); local ≈ 3.2 per game at 24-way.
  → per-game budget ×3 (≈ 6.6 h) for the same token budget; run overnight. Per-request latency will reach ~10 min at 24-way.

## 2026-09-15 17:52 — local pilot #3 OK; local cell pair (CONTROL then SELWIPE, ours) launched, pre-registered
- Pilot #3 (base harness, 2 games, 30 min, 2-way, timeouts 1800 s): 32 actions, ft09 3/6 levels, lp85 1/8; 1 timeout (deadline).
  Per-game generated-token rate at 2-way ≈ Kaggle's. The box is a working instrument for harness ablations with the exact model.
- Launched `local/flashnext/run_cells.sh` (detached; CONTROL cell started 18:14:48 after the server reload, KV pool 146k tokens, 7 running / 17 waiting like Kaggle): CONTROL (pristine sha 535ee88b81b2) then SELWIPE (sel-wipe-v1 sha
  c08df0b698f5), 25 public games, 25-way, 420 min each (3.2× Kaggle), analyzer timeout 3600, yield 180. ~14 h → done ~08:30 Wed.
  PREREG: `local/flashnext/PREREG_local_cells.md` (P1a notes kept, P1b deaths/run, P1c fatal repeats; gates incl. snapshot sha).
- Server restarted 17:50 with GPU_MEM 0.75 to leave ~18 GB for 25 harness workers.
- 20:06 health: 0 timeouts, no restarts, 18 GB avail. Aggregate decode in the cell is 29–52 tok/s with 4–7 games decoding
  (KV pool 146k at GPU_MEM 0.75; long contexts), i.e. 5–8× below Kaggle's ~250, not the 3.2× the 420-min budget assumed.
  Each local game therefore gets ~40–60% of a Kaggle game's tokens. Within-pair comparison unaffected (same conditions for
  CONTROL and SELWIPE); level counts are NOT comparable to Kaggle cells. For future cells: KV_DTYPE=fp8_e4m3 (preview image
  patch, ~1.9× KV pool) and GPU_MEM 0.80 to raise concurrency; budget not changed mid-cell (PREREG).
- 22:05 power caveat: local control cell has 1 death after 1.8 h (Kaggle control: 22 deaths in 2.2 h). With ~half of Kaggle's
  turns per game, expect ~10 deaths per local cell, not ~20 → tonight's pair is a weak replicate on deaths/run; notes-kept (P1a)
  is still decisive per death. Fix for Wed-night cells (between cells, never mid-cell): KV_DTYPE=fp8_e4m3 + GPU_MEM 0.80
  (~2× KV pool → ~2× games decoding), re-benchmark, and a budget that matches Kaggle's tokens/game rather than a fixed ×3.2.
- 21:50 queued third local cell NO-WIPE (no-wipe-v1) after the pair (PREREG addendum, P1d); plan table in STATUS.md
  "Box → Kaggle plan": each local cell is tied to a Kaggle decision (Wed selwipe #2 Kaggle cell only if the pair replicates;
  Thu no-wipe hidden reading; Fri slot).

## 2026-09-16 — BASE CONTROL submitted (declared, credited, not ours)

Installed 33 packages in 66ms
0 submissions remaining today.

## 2026-09-16 08:30 — local pair landed: direction right, far too few deaths; no-wipe cell abandoned; redesign
- CONTROL local (pristine, 25 games, 420 min): 16 levels / bundle 2.43, 1165 actions, 545k generated tokens (Kaggle control:
  36 levels, ~2M tokens → local ≈ 27% of Kaggle's tokens/game). 4 deaths.
- SELWIPE local (sel-wipe-v1): 23 levels / 4.21, 881 actions, 568k tokens. 2 deaths.
- PREREG P1a notes kept: control wiped 2/2, selwipe wiped 0/1 ✓(n=3). P1b deaths/run 0.08 vs 0.16 ✓(n=6). P1c fatal repeat
  within 3: 0% vs 25% ✓(n=6). Levels +7 for selwipe (7 games +1, 1 game −1) — inside public-25 noise. Verdict: every
  prediction in the predicted direction, but 6 deaths total is no evidence; the instrument as configured is under-powered.
- Why: deaths come deep in games; at ~27% of Kaggle's tokens the games rarely get there (Kaggle control: 22 deaths).
- Action: NO-WIPE local cell (started 08:15 with the same design) STOPPED at 08:30, experiment dir renamed *_abandoned_underpowered,
  pristine sha restored (535ee88b81b2). Redesign (new PREREG before running): death-heavy 8-game subset from the Kaggle death
  tables (tu93, sp80, tn36, vc33, sc25, bp35, lp85, r11l), 8-way, budget sized to Kaggle-equivalent generated tokens per
  game, server with fp8 KV cache + GPU_MEM 0.80 for concurrency. Expected ≥ 15 deaths per cell in ~4–5 h.
- Kaggle control (56264720): PENDING at 08:15.
- 08:35 PREREG v2 frozen (`local/flashnext/PREREG_local_cells_v2.md`): death-heavy 10-game trio CONTROL→SELWIPE→NO-WIPE,
  10-way, 300 min each, fp8 KV server (GPU_MEM 0.80); sp80 excluded pending user approval (standing rule). Runner
  `run_dh_trio.sh` launched detached 08:38 (control cell started 08:42); ~15.5 h → done ~00:15 Thu. Stopping the v1 no-wipe cell cost one lesson re-learned:
  `pkill -f <script>` matched my own shell (check the thing, not a name pattern) — killed by PID instead.

## 2026-09-16 14:00 — KAGGLE CONTROL SCORED 3.37 (copy, declared; sub 56264720). Ours: 2.60 / 2.93. Verdict: no gain, likely mild harm.
- Base single run (byte-identical keithtyser kernel) = 3.37 hidden. Team bests 4.17/4.33 are best-of-many (H2 supported).
- Ours (ledger v1.1 = ledger text + no wipe on death), two identical runs: 2.60, 2.93 (mean 2.77). Difference vs control −0.60;
  our own two samples differ by 0.33, so single-sample noise is ~±0.3 → −0.6 is suggestive harm, not proof; ≥ 0 gain is excluded
  with reasonable confidence. H1 (harm ≈ −1.4) too strong; H3 (no-wipe → perseveration → hidden harm) stays the live mechanism.
- Consequence for the 2× goal: 2.60/2.93 ≥ 2×1.00 numerically, but the copied base alone scores 3.37 and our component subtracts.
  No demonstrated gain of ours on the hidden set. The claimable contribution so far is mechanism-level only (selective wipe).
- Thursday no-wipe hidden sample (ours) stays: ≈3.4 → the ledger TEXT is the harm; ≈2.8 → removing the wipe is the harm (perseveration).
- Local trio CONTROL (10 death-heavy games, 300 min, fp8 KV): done 13:44, 9 deaths (0.90/run — Kaggle-like), 18 levels, fatal
  repeat within 3 = 78%, 10 timeouts (1/game, deadline kind, gate OK). SELWIPE cell started 13:44 (sha c08df0b698f5).

## 2026-09-17 — NO-WIPE cell submitted (ours, hidden sample)

Installed 33 packages in 26ms
0 submissions remaining today.

## 2026-09-17 09:21 — LOCAL TRIO (death-heavy 10 games, exact Kaggle model, PREREG v2) — the mechanism, measured
| cell | deaths/run | fatal action repeated next seq / within 3 | repeat deaths | notes kept after death | prompts between deaths | levels |
|---|---|---|---|---|---|---|
| CONTROL (stock wipe) | 0.90 (9) | 56% / 78% | 3 | 0/6 (all wiped) | 4 | 18 |
| SELWIPE (ours) | 1.00 (10) | **10% / 50%** | 2 | **6/6 kept** | 8 | 17 |
| NO-WIPE (ours, = ledger's wipe change) | **4.30 (43)** | 88% / 93% | **35 (81%)** | 40/40 kept | 1 | 15 |
- Gates: 10/10 runs each, shas verified in snapshots, timeouts 9–10 (1/game, deadline kind), no restarts. Power OK (≥ 9 deaths/cell).
- P1a ✓ (notes: 0% vs 100% vs 100%). P1b: no-wipe ≥ control ✓ (4.8×); selwipe ≤ control ✗ (1.00 vs 0.90 — equal within noise).
  P1c ✓ both (10%/50% ≤ 56%/78% ≤ 88%/93%).
- Reading: removing the death wipe (what ledger v1.1 does) makes the model re-execute the killing plan almost every time
  (81% of its deaths are repeats, one prompt apart) — this is the mechanism behind the hidden harm (ours 2.60/2.93 vs control 3.37).
  Selective wipe removes the perseveration completely (next-seq repeat 10%, below even the stock harness's 56%) while keeping
  the notes, but does NOT lower total deaths or raise levels (17 vs 18 on 10 games): it is a validated *fix*, not a gain.
- PREDICTION for the pending Kaggle no-wipe hidden sample (56289426, ours, submitted 01:05, not yet scored): ≤ 2.9 (at or below the
  ledger's 2.60/2.93); the wipe removal is the harm, the ledger text is secondary. Written before the score.
- 09:22 Kaggle GPU quota: 132,043 / 162,000 s used → 8.3 h left until Sat 19 Sep 00:00Z.
- 09:23 SELWIPE Kaggle cell #2 launched (save-run, kernel taaf-duck-selwipe-flashnext → v2, same code sha c08df0b698f5), state
  `replicates/selwipe2/`, PREREG `selwipe/PREREG2.md` (gates: 25 runs, banner, deaths/run ≤ 1.0, next-seq fatal repeat ≤ 36%,
  bundle ≥ 3.87 = lowest base cell; prediction for the hidden sample 3.0–3.7 = "harm removed", not a gain). Crons: ensure_selwipe2,
  gate_selwipe2 (10 min); `submit_selwipe.sh` (18 Sep 01:05) now reads selwipe2/GATE_OK. Cost 2.5 h of the 8.3 h quota.

## 2026-09-17 10:14 — KAGGLE NO-WIPE (ours, ablation; sub 56289426) SCORED 2.89 — prediction (≤ 2.9, written 09:21) HELD
| hidden sample | what | score |
|---|---|---|
| control (copy, declared) | stock harness | 3.37 |
| no-wipe only (ours) | stock harness minus the death wipe | 2.89 |
| ledger v1.1 (ours) ×2 | no-wipe + ledger text | 2.60, 2.93 (mean 2.77) |
- The three no-wipe-carrying samples (2.60, 2.93, 2.89; mean 2.81) sit ~0.55 below the control; ledger text adds nothing beyond
  no-wipe (2.77 vs 2.89, inside the ±0.3 single-sample noise) → the harm is the wipe removal; the ledger TEXT is exonerated (neutral).
- Mechanism chain now closed end to end: no-wipe → perseveration (local trio: 4.30 deaths/run, 81% repeat deaths) → hidden −0.55.
- Next hidden sample: selective wipe (ours) Fri 18 Sep 01:05 if Kaggle cell #2 passes its gates (save-run running since 09:23).
  Prediction (PREREG2): 3.0–3.7, i.e. harm removed. H4 (ledger text harms) → FALSIFIED. H3 → ESTABLISHED at mechanism + score level.

## 2026-09-17 10:53 — new lever (ours): shorter per-game context under Kaggle's KV squeeze; v3 cells launched on the box
- Kaggle control server log (792 samples): KV pool 5 GiB = 105k tokens → mean 3.1 games decoding, 21.6 waiting, KV 80% full;
  prompt 3383 tok/s vs generated 247 tok/s (14:1); prefix caching OFF (TAAF_VLLM_ENABLE_PREFIX_CACHING unset). Host RAM 125 GiB.
- Checked and REJECTED my own first idea: keithtyser's setup already sets VLLM_PLE_CPU_OFFLOAD=1 (serving_setup.py:1410), so the
  81.8 GiB on the card are real compute weights; no serving-side memory to reclaim (I had told the user otherwise; corrected).
- Lever: LOCAL_ANALYZER_CONTEXT_WINDOW 32768 → 16384 (harness-side, game-agnostic): ~2× games fit in the pool, ~half the prefill
  per turn. Risk: the model sees fewer raw turns; carried notes (selective wipe keeps them) may compensate.
- Local emulation: server with --kv-cache-memory-bytes 5 GiB, bf16 KV, prefix caching off. Cells (10 death-heavy games, 300 min):
  A ctx32 pristine, B ctx16 pristine, C sel16 (sel-wipe-v1 + 16k). PREREG local/flashnext/PREREG_ctx_cells_v3.md
  (T1 turns/game ≥ 1.4×, T2 levels not worse than −2, T3 selwipe synergy). Runner run_ctx_cells.sh; ~15.5 h → done ~02:30 Fri.

## 2026-09-17 — replicate cell selwipe2 (raoulbiagioni/taaf-duck-selwipe-flashnext v2) landed: bundle 8.617, levels 40 (25 runs, 25 transcripts)

Save-run only (no submission). Outputs in /home/raoulbia/projects-misc/selwipe_kaggle/saverun_output_v2. Written by replicates/saverun_cell.py.

## 2026-09-17 — Selective-wipe cell (ours) save-run: PREREG gate FAILED

```
  OK   runs == 25
  OK   transcripts == 25
  OK   no crashed runs
  OK   Flash-Next named in kernel log
  OK   SELWIPE ACTIVE banner
  OK   bundle 8.617 >= 3.87 (lowest base cell)
  FAIL deaths/run 1.64 <= 1.0 (base 0.76-0.88, trio selwipe 1.00)
  FAIL next-seq fatal repeat 44% <= 36 (control)
```
selwipe  deaths  41 (1.64/run, 11 runs) | fatal action repeated in next seq 44%, within 3 66% | same family next 44%, within 3 66% | prompts between deaths median 3.0
fatal-action repeat within 3: 66% (base 47-55%, no-wipe 66%)
runs=25 deaths=41: carried model present before the fatal sequence in 36 (88%); of those, absent in the death report (wipe observed) 0 (0%)
Submission BLOCKED by the pre-registered gate.

## 2026-09-17 17:12 — Kaggle selwipe cell #2 FAILS its mechanism gates (no Friday submission); local squeeze run A quantifies the queue cost
- Kaggle selwipe #2 (ours, save-run v2): 40 levels / bundle 8.62 (highest cell so far, inside noise), but deaths/run 1.64 (gate ≤ 1.0)
  and next-seq fatal repeat 44% (gate ≤ 36%) → GATE_FAIL, `submit_selwipe.sh` stays blocked. tu93 alone: 18 deaths, 14 repeats
  (notes kept 36/36). So on Kaggle public-25 the "selective wipe removes perseveration" claim does NOT replicate
  (cell #1 33%, cell #2 44%, control 36%); the local trio (10% vs 56%, n≈10) overstated it. Claim downgraded: selective wipe keeps
  notes reliably; its effect on repeat deaths is unproven. Deaths/run also scales with depth reached (40 levels) — a per-action
  death rate would have been the better gate; noted for future PREREGs, this gate stays as frozen.
- Local v3 run A (pristine, 32k, server pool 5 GiB like Kaggle): 3.2 games served / 6.6 waiting (Kaggle 3.1 / 21.6), 610 actions,
  11 levels, 400k tokens. Same player/games/time WITHOUT the squeeze last night: 1078 actions, 18 levels, 605k tokens.
  → the memory squeeze costs ~43% of the turns and 7 of 18 levels on these games. First quantified, mechanism-backed lever.
- Run B (16k window) interim: 3.7 served, pool 83% full → halving the window barely relieves the squeeze. Dated decision rule +
  supervisor (`supervise_ctx.sh`): if B misses T1, skip C and run D = pool 9 GiB overnight (dose-response pool → turns → levels).

## 2026-09-17 17:22 — ALL LOCAL BOX RUNS STOPPED on user request
- Killed by PID: supervisor, v3 runner, run B (ctx16, ~1 h 05 of 5 h; partial dir renamed *_stopped_by_user). Server container
  `qwen38-flash` stopped (kept; `./flash start` reloads). Harness restored to pristine sha 535ee88b81b2. No local crons exist.
  Box idle, 118 GB free. Run C/D of PREREG v3 not run. Kaggle crons unchanged (selwipe submit stays blocked by GATE_FAIL).

## 2026-09-17 18:25 — final debrief written: docs/2026-09-17_final-debrief.md (plain language, user request)

## 2026-09-17 18:33 — paper-track research + new draft (NOT submitted; user review required)
- Rules verified from the Kaggle paper-track pages (via MCP) and arcprize.org/competitions/2026/paper: Kaggle Writeup ≤ 1,500 words
  (over-limit may be penalised), cover image required, PUBLIC notebook attached, our submission ID requested, one Writeup per
  team (team must match the ARC-AGI-3 team), deadline 2026-11-09 23:59 UTC, earlier entry wins ties, winners license CC-BY 4.0,
  optional PDF via project link. Rubric: six 0–5 categories averaged (Accuracy, Universality, Progress, Theory, Completeness, Novelty).
- Examples: 2025 winners (TRM, SOAR, CompressARC) + runners-up/mentions incl. analysis-style papers; Kaggle page suggests the 2025
  solution writeups as inspiration. Other teams' 2026 writeups are not listable (hosts/judges only).
- Draft: docs/2026-09-17_paper-draft.md (~1,360 words, required sections, owner checklist on top). Cover: docs/paper/2026-09-17_cover.png
  (script docs/paper/make_cover.py; palette validated). Older draft docs/paper-draft.md tells a different story (3B TTT agent, 0.06).
- Open owner decisions: which story to enter (one paper only); linked submission 56241043 (2.93) and making its notebook public; author names.

## 2026-10-17 — Local decision-model memory pilot prepared (no results yet)

User authorised Perplexity Decider installation, CUDA verification, and an offline comparison with Decider-4B.
Created isolated `local/decision-pilot/` with Python 3.12.12, torch 2.14.0+cu130,
Transformers 5.17.0 and upstream pinned dependencies. Both native inference modules import successfully.
Pinned Perplexity v1.2 to 225c913ddc8761a8264f04f64548e1f97e443eb3 and Mapika Decider-4B to
99d7fd5bfcc4d11ba37239dafe0ed653803819d3. Public metadata/source downloads worked without authentication.
Weight downloads remain incomplete; sandbox download was stopped before handing off the host command.

Prepared 37 pre-death memory entries from existing death-heavy control/selwipe/nowipe transcripts,
7 calibration entries across 2 games and 30 test entries across 5 distinct games. No sp80.
Evidence ends at the death report, excludes thinking/system instructions/carried memory/future assistant text,
and includes tool calls/results. Annotation template is blank: no accuracy or gameplay improvement claimed.
Frozen protocol and preregistration, source hashes, sequential native BF16 runners, GPU kernel profiling,
probability validation, evaluator and five passing tests are in the pilot directory. Agent harness unchanged.

Host nvidia-smi supplied by user shows GB10, driver 580.178.04 / CUDA 13.0, working normally.
Codex sandbox does not expose NVIDIA device nodes. Previous per-device permission grants caused a launcher
bug and were cleared by the next turn; do not repeat those grants or reinstall the driver.
`finish_install_and_pilot.sh` is the explicit host-terminal handoff: finishes downloads, verifies files,
then runs models sequentially and writes GPU proof and predictions. CUDA verification is pending, not passed.


### 2026-10-18 — local decision-model pilot completed

Both pinned checkpoints installed; native BF16 inference verified on GB10 with CUDA parameter placement and profiler events. Both smoke answers correct; 37/37 predictions per model, sequential execution, completion hashes verified. Perplexity v1.2: kind 23/27, evidence 26/30, median 15.84 s/entry. Mapika Decider-4B: kind 21/27, evidence 11/30, median 3.76 s/entry; all test evidence predictions insufficient. Labels are provisional Codex reviews frozen before predictions, not human gold. Test sample is clustered: 30 cases, 17 unique memory texts, no positive retain examples. Prefer Perplexity for further offline review; no gameplay-gain claim or Kaggle submission. See local/decision-pilot/STATUS.md and results/report.json. Existing gameplay harness and services unchanged.

### 2026-10-18 — post-death decision reviewer gameplay pilot started
User authorized fresh gameplay comparison against current baseline and continued work to results. Isolated harness in local/decision-gameplay/ARC3-Inference; original baseline tool_agent sha 535ee88b81b262fa5aedb785466ade9f3183a6417656fb6733427242baac7c9d unchanged. New frozen PREREG and manifest: control then review, four death-heavy public games, 120 min per arm, conditional reverse-order replication only on valid/exposed +2-level gain. sp80 excluded. Native Perplexity 27B requires NF4 deployment to co-reside with unchanged Flash-Next game model; >=90% per-question agreement qualification required before gameplay. Same 5 GiB KV and resident reviewer footprint in both arms; report that conditional-memory limitation. Five integration tests pass. Separate Docker container decision-gameplay-qwen on 18320; systemd user units decision-gameplay-reviewer and decision-gameplay-comparison, logs/status under local/decision-gameplay. Existing services untouched. No submission based on local pilot alone.

Deployment update: NF4 reviewer qualification passed 37/37 for each question (74/74 choices match BF16); steady CUDA allocation 15,411,114,496 bytes, peak 17,852,762,112. Initial simultaneous model loading caused swap pressure, so the new game container was stopped before any gameplay and restarted after quantization released CPU temporaries. Reviewer now serves on loopback 18310. A vision smoke check gates the comparison launch. No experiment outcomes or policy changes yet.

### 2026-10-18 — post-death Perplexity gameplay pilot completed

Fresh matched four-game comparison finished (120 min/game/arm, control then review, same server boot). Control: 3 levels, mean score 2.1232, 202 actions, 145608 recorded tokens, 4 deaths. Review: 5 levels, mean score 3.9616, 191 actions, 123257 recorded tokens, 2 deaths. Per-game levels control→review: tu93 1→1, tn36 0→1, bp35 0→1, vc33 2→2. The extra levels were cleared before any review in those games; no causal improvement claim.

Perplexity made two successful live GPU reviews (tu93 and bp35), classifying one world-model field each. Both were mixed; evidence was contradicted for tu93 and supported for bp35. Both cleared, zero retained fields, no failures/skips/truncation. Calls 65.99 and 62.71 seconds, total 128.70 seconds. Rejected notes absent from subsequent death prompts. Whole-field mixed-content rejection prevented any selective-retention exposure.

Exposure gate failed (requires >=6 deaths EACH arm and >=3 retaining treatment deaths); no reverse-order confirmation and no Kaggle submission. Keep baseline unchanged. Next scientifically useful test would pair continuations from identical death checkpoints and evaluate atomic factual notes rather than whole mixed paragraphs; not executed or substituted into this frozen pilot.

Audited infrastructure gate passes: all frozen hashes and original baseline/protocol unchanged, same serving boot, zero OOM/restarts, zero non-deadline analyzer failures. Frozen runner's raw valid=false remains preserved: it counts one model-written Python error plus deadline cancellations as failures. Separate section/timestamp audit confirms 3 control and 4 review timeout warnings coincide with configured deadlines. Control tu93 drained about 100 seconds beyond budget; review maximum runtime 7200.38 seconds. Review-arm serving slowdown before any reviewer call (~03:11–03:35 UTC) is logged; do not attribute it to classifier overhead. Shared-resident-memory baseline limitation remains.

Evidence: local/decision-gameplay/results.json, comparison.csv, logs/server-runtime.log, live-integration-proof.json, raw experiments and manifest. User exports under Documents/Codex/2026-10-17/next-i-want-you-to-research/outputs/perplexity-gameplay-*. Experiment-only GPU services stopped after capture; downloaded models preserved, unrelated services untouched.

## 2026-12-08 — final competition result (competition closed 2026-11-02)
- Final rank **2,387 / 4,923**, private score **4.31** (public-LB rank 2,356 at 3.37). Pulled via the Kaggle API
  (private leaderboard, all 4,926 rows): docs/2026-12-08_final-private-leaderboard.csv; public: docs/2026-12-08_final-public-leaderboard.csv.
- The counted 4.31 is sub 56264720 = the declared CONTROL COPY of keithtyser's public notebook. No final submissions were
  ever selected by us, so Kaggle auto-selected by public score; this contradicts that submission's description. Our only
  4.31 is that submission, so the attribution is certain; the second auto-selected submission is not visible.
- Private scores: control (copy) 4.31; no-wipe (ours) 3.50; ledger #2 (ours) 3.32; ledger #1 (ours) 3.30; faithful
  Duck + Qwen3.6 (copy) 0.93; own agents v0–v14 ≤ 0.15. Best own entry 3.50 would have ranked ~2,450.
- Our components stay a measured harm (−0.8 to −1.0 vs base on private too). Paper deadline 2026-11-09 passed with no
  sign of a submitted writeup. STATUS.md now opens with a FINAL section.

## 2026-12-08 — organisers' results write-up read (arcprize.org/blog/arc-prize-2026-results-analysis, dated 4 Dec 2026)
- ARC-AGI-3 top 5 (private): Tufa Labs 72.56 | Fields Model 71.16 | NVARC3 59.30 | xz 56.68 | Grigoriy Zatravkin & co 55.67
  (matches our private-LB pull). $700k ARC-AGI-3 grand prize unclaimed; 4,923 teams. No score distribution published.
- Tufa Labs (authors of the Duck harness we built on) won ARC-AGI-3. Their winning harness let the agent write its own game
  emulator and test a plan before spending moves. The public Duck we used scored ~4 → the winning version is far beyond it.
- Paper track: 1st ($50k) PRO-LONG "Programmatic Memory Enables Long-Horizon Reasoning" (arXiv 2607.20064): full record of
  observations/actions, searched with code; +18 pp average on the 25 PUBLIC games. Close to our episode-ledger idea, which
  was neutral-to-harmful on the hidden set; caution: their gain is public-25 only on the page (cf. public25-inflates rule).
  2nd Looped mdlARC (Vakde), 3rd OPINE-World (programmatic world model). 708 paper entries (90 last year). We are not listed.
- ARC-AGI-2: Fields Model 91.25% (won $275k grand prize), Tufa Labs 90.00%; last year's winner 24.03%.
- Frontier: GPT-6.2 Astra 56% on ARC-AGI-3 base, 100% with a reasoning-state-carrying adapter; Opus 5 30% (July).
- Next: ARC-AGI-4 targeted Q1 2027; last year of ARC-AGI-1/2 format on Kaggle; NeurIPS party Atlanta 12 Dec.

## 2026-12-08 — post-competition analysis written: docs/2026-12-08_post-competition-analysis.md
- Read 13 winner write-ups and prize papers (Tufa, Fields Model, NVIDIA, xz, Zatravkin, Franzen, Idea Gap, PRO-LONG,
  OPINE-World, Jack Cole, + 2 off-path). Conclusion: the gap (ours ~4 vs top 55–72, same model, same GPU, mostly same
  Duck base) is context length (32K vs 80–150K; Franzen: 128K→64K = −18.7) and serving capacity (~3 games at once vs
  28–110), not agent cleverness (harness ablations ±0–4 points). Teams still on Duck in September scored 1–8 like us;
  the long-context public notebook (Franzen, 30 Sep) came after we stopped (17 Sep).
- Our findings confirmed by the field: restart doesn't help, reviewer doesn't help, self-training doesn't help, public-25
  inflates (10–20 pts), single submissions can't resolve small effects. Ledger notes: others gained from notes only on
  top of long memory. Lessons for ARC-AGI-4 in §4 of the doc.
- Analysis doc extended: §5 what went well / what didn't (stopping on 17 Sep was deliberate: out of ideas, not an
  oversight), §6 how realistic success was on our hardware (top 10% / top 250 not realistic on the GB10 alone;
  the paper track was our most realistic route to recognition).
- Analysis doc §6 extended with a Franzen case study (Milestone-2 write-up): ARC Prize 2024 winner (the ARChitects);
  mostly Kaggle quota + ~150 rented RTX PRO 6000 hours; serving assembled from public community forks/patches plus a few
  own cache patches, code mostly by Claude/ChatGPT; tried "death-ledger guidance" without clear benefit and gained by
  switching off structured world-model notes once context was long. Corrects the earlier "deep serving expertise" claim.
- Analysis doc §7 added: Duck harness origin (Tufa Labs, Cottaar; public for Milestone 1, Jun 2026) and adoption
  (4 of the top 5 built on it, 3 via Franzen; Fields Model used Codex instead; Duck strongest at small per-game budgets).

## 2026-12-08 — ARC-AGI-4 outlook written: docs/2026-12-08_arc-agi-4-outlook.md
- Known: ARC-AGI-4 targeted Q1 2027; themes open-ended invention and Human + AI > AI; ARC-AGI-1/2 Kaggle format retired;
  ARC-AGI-3 $700k unclaimed. Unknown: date, format, rules, compute, prizes. Prep list from 2026 lessons in §3.
- Public repo created: https://github.com/raoulbia-ai/kaggle-arc-agi (single-snapshot history from branch `public`,
  worktree .worktrees/public; MIT license). Never push `master` (7 GB history, files > 100 MB).
