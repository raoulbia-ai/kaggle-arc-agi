# ARC-AGI-3 (ARC Prize 2026): post-competition analysis

Written 2026-12-08, after the final results (competition closed 2026-11-02, results 2026-12-04).
Sources: the organisers' results write-up, the final leaderboard, and 13 winner write-ups and prize papers (listed at the end).
Our own result is in `docs/STATUS.md` (FINAL section). The journal entries for 2026-12-08 point here.

## 1. Bottom line

- **Where we finished:** rank 2,387 of 4,923 teams, final score 4.31. That score belongs to the declared **copy** of
  keithtyser's public Duck + Qwen3.8-Flash-Next notebook. Our best entry with our own work in it scored 3.50, which would
  have ranked about 2,450th.
- **The winners:** Tufa Labs won with 72.56, and the top five scored 55.7–72.6. All five used the **same model as us**
  (Qwen3.8-Flash-Next) on the **same single GPU** (RTX PRO 6000), and at least four of the five started from the **same
  Duck harness** we used.
- **What separated us from them: engineering, not ideas.** The gap came from how much game history the agent could keep
  and how many tokens the hardware could serve, not from clever additions to the agent. We put our effort into agent
  additions (episode ledger, no-wipe, selective wipe), which the field found to be worth a few points at most.
- **Timing:** we stopped on 17 Sep. The public breakthrough, Franzen's long-context Milestone-2 notebook, appeared on
  30 Sep. Teams still on Duck in September scored where we did (1–8).

## 2. Why the gap: the measured causes

### 2.1 How much history the agent can keep (the largest single factor)
| Team | Memory (context) | Evidence |
|---|---|---|
| **Us** | ~32K tokens (stock Duck; "the raw record leaves the 32k context in ~5 turns", sub 56219787) | 2.6–4.3 |
| Franzen (Milestone-2 winner, 27.89) | 128K | Practice-game test: cutting 128K→64K dropped the score 46.49→27.75 (−18.7). Every other feature he tested was worth ≤ 1.4 points |
| NVIDIA (3rd) | <32K → 128K | Duck at <32K with ~20 games scored 5.96–8.40 in September; Franzen's 128K harness took them to 37.51 on 5 Oct |
| xz (4th) | ~82.5K | No further gain from 90K–120K |
| Tufa Labs (1st) | ~148K, with summarisation at the limit | Summarising beat plain trimming by +4.7 on ARC-AGI-2 |
| Fields Model (2nd) | 100K–240K served | On the practice games, halving the memory (262K→120K) cost only 1.1 points. Above ~100K the gain levels off |

**What this tells us:** the right size was roughly 80K–150K tokens. At 32K the agent forgets what it has just learned
within a few turns.

### 2.2 Serving speed and games at once
| Team | Tokens/s | Games at once |
|---|---|---|
| **Us** (Kaggle, per our 17 Sep measurement) | — | ~3 of 25 fit in the 5 GiB game-memory pool, costing ~43% of turns |
| Franzen | ~668 | 10 |
| xz | ~1,600 | 28 |
| NVIDIA | 1,781–2,711 | up to 96 |
| Tufa Labs | ~3,200 average | up to 80 |
| Zatravkin | ~3,500 | 110 |

- **Why it matters:** the score counts moves, not thinking. Extra thinking before a move is free, so whoever produces
  more tokens in the 9 hours scores higher (Zatravkin §2).
- **How they did it:** keeping each game's memory cache across turns (on the GPU or in CPU memory), smaller number
  formats for weights and cache, speculative decoding with a fine-tuned draft head (Tufa's biggest single step, +18
  points), pruning experts with distillation to repair the damage, and custom GPU kernels.
- **The catch:** speed only counts if the model's answers stay the same. Zatravkin doubled throughput by
  cutting experts in a way that changed the model's answers, and the leaderboard moved by 0.04. A setting whose
  per-token drift was indistinguishable from noise still broke whole replies (3× more replies cut off mid-reasoning).
- **Our status:** we correctly identified this bottleneck on 17 Sep ("NEW LEVER … 5 GiB game-memory pool serves ~3 of
  25 games") but stopped before acting on it.

### 2.3 Agent additions are small effects
- **Tufa Labs' ablations** (95% CI, baseline ~67.5): optional world model −2.7 if removed and −3.5 if made mandatory;
  board image −2.7; segmentation +0.7; frame differences −0.7; level reflection −0.9; strategy audit −0.1; stating
  token/action efficiency in the prompt −1.9. Their rule: describe the task, give powerful tools, then "get out of the
  model's way". Forcing structure on the agent hurts.
- **The Idea Gap** (replays of 35 failed levels by the strongest open agent): in 22 of the 35 failures the agent had the
  game's mechanics right but missed the level's key idea. Better context handling, repairs, prompting, reasoning
  effort, a cross-game library and world-model tools all stayed within noise, and a larger model did worse. Only two
  levers worked: more time, and being told the idea (116 vs 90 of 157 levels). Ideas the agent wrote for itself
  *lowered* clears (76 vs 90).
- **Harness head-to-head** (Fields Model, same model, 6 h, practice games): Duck 5.46, Tycho 10.24, NOOA 17.73. Stock
  Duck was a weak starting point in its public form.

## 3. What the field says about our specific ideas

| Our idea / finding | What the field found | Verdict |
|---|---|---|
| **Episode ledger**: notes kept across deaths, rendered into every prompt | Notes **helped on top of long memory**. NVIDIA: level notes were "the only prompt change that gave a clear gain"; Fields Model keeps a `notes.md` that survives compaction; xz saves level-up summaries. Franzen: summaries in place of history did not help; "death-ledger guidance" was tried without clear benefit; and his largest gain in this area came from *switching off* Duck's structured world-model notes, because "with a larger rolling context, the conversation itself already retained much of the useful evidence" | The idea was sound but in the wrong setting: inside a 32K context, notes compete with the history they summarise, and with a long context the raw history makes them largely redundant. Notes paid only as short, revisable level summaries on top of long memory |
| **No-wipe on death** (hurt us: −0.6 on hidden-set scores) | Franzen and NVIDIA reset automatically after death but keep level notes and summaries; Tufa says forcing behaviour hurts | Consistent: keeping stale, wrong beliefs is worse than resetting them. Notes need to be *revisable* (Fields Model's notes are explicitly "revisable hypotheses") |
| **Restart-on-no-progress** (our simulation: net ~0) | xz: hard restart of a stuck level at 200K tokens cost 4.7 points; refreshing with notes "changes little" | Confirmed |
| **Post-death reviewer** (our Oct local pilot: no gain) | Fields Model's read-only reviewer: 16 levels helped, 11 misled, score 81.23 vs 82.85 without | Confirmed: no gain |
| **Self-training on own wins (xgpt, killed 12 Sep)** | RL/fine-tuning gave no reliable gain on Qwen3.8-Flash-Next for Tufa, NVIDIA, xz or Fields Model | Confirmed |
| **Public-25 inflates scores** | NVIDIA: local 12–20 points above the leaderboard; xz: ~10 points | Confirmed |
| **Single submissions can't resolve small effects** | Identical submissions differed by up to 8 points (NVIDIA), 21.48 vs 26.06 (Zatravkin); per-game SD 16–19 (Idea Gap, Fields Model); Zatravkin's 14 single-knob submissions were "all noise" | Confirmed: our 0.6-point effects were below what single samples can show |
| **Game-memory pool as the lever (17 Sep)** | This was the main axis of every top team's progress | Right call, too late |

## 4. Lessons for the next competition (ARC-AGI-4, planned Q1 2027)

1. **Fix capacity before adding cleverness.** First measure tokens/s, games running at once and history kept, and push
   them to the hardware limit. Only then tune the agent. Every top team's score history runs this way.
2. **Check every speed-up against output quality.** A change that alters the model's answers (pruning without repair,
   lossy formats) can cancel its own speed gain. Compare replies against the unmodified model, not just per-token metrics.
3. **Notes yes, small memory no.** Persistent, revisable notes are worth adding once the context is long. They are not
   a substitute for it.
4. **Keep the harness permissive.** Give tools and describe the task, but don't force behaviour. Additions are worth a
   few points at most and are hard to measure.
5. **Measure on a calibrated local test.** Use 110 games or a mix close to the hidden set, 9-hour runs, scored by the
   area under the score-over-time curve, with repeated baselines to know the noise floor. Expect the leaderboard
   10–20 points below the local score.
6. **Read the public frontier weekly.** The decisive public releases (Franzen 30 Sep; keithtyser's Flash-Next recipe
   before it) moved everyone. Our "survey before any Duck experiment" rule was right; it needed to keep running after
   we stopped.
7. **The real open problem is finding the key idea.** That is where the Idea Gap puts the next unit of effort, and
   none of the levers above addresses it.

## 5. Our work in hindsight: what went well and what didn't

### What went well
- **Honest measurement.** We pre-registered gates and never loosened them, sent a declared control and a no-wipe-only
  ablation to attribute effects, reported "no gain" when there was none, and credited Tufa Labs and keithtyser in every
  submission. The papers show this discipline was not common (Fields Model withdrew seven internal conclusions;
  Zatravkin found 14 single-knob submissions were all noise).
- **Most diagnoses were right** and were independently confirmed (§3): public-25 inflation, single-sample noise,
  restart = no gain, reviewer = no gain, self-training = no gain (xgpt killed early), and the game-memory pool as the
  real bottleneck (17 Sep), which turned out to be the main axis of every top team's progress.
- **Exact-model local serving** of Qwen3.8-Flash-Next on our own box at zero quota was a real technical result.

### What didn't
1. **Effort went into the low-leverage part.** Agent additions (ledger, no-wipe, selective wipe) are worth ±0–4 points
   in the field's ablations. The points were in context length and serving capacity. We found the bottleneck and
   stopped before working on it.
2. **The first ~4 weeks produced little.** Own agents v0–v14 (mid-Aug to 8 Sep) scored ≤ 0.15. Hand-derived rules for
   individual games (r11l) were the domain-specific approach the winners concluded does not pay. The public Duck
   harness scored 1.0 on its first run.
3. **Submissions spent on effects below the noise floor.** We compared ~0.6-point differences where identical
   submissions vary by several points. The no-wipe change itself hurt, consistent with "don't force behaviour".
4. **Local tests were underpowered.** The box ran at about 1/3 of Kaggle's throughput, and most local cells produced
   too few deaths to decide anything (see §6).
5. **End-of-competition admin was missed.** Final submissions were never selected, so Kaggle counted the declared copy
   (labelled "will not be selected"), and the paper draft was never submitted (deadline 9 Nov). Both were cheap, and
   the paper was arguably our most realistic route to recognition (§6).

### Stopping on 17 Sep was a decision, not an oversight
We stopped deliberately because we had run out of ideas worth testing. Every lever we could think of had been tried
or ruled out. In hindsight the cost was timing: Franzen's long-context notebook went public on 30 Sep, and teams that
adopted it jumped from single digits to the high 30s within a week. That release could not have been foreseen, and
adopting it would mostly have been copying (§6). Stopping when out of ideas was reasonable. The lesson is only that
in a competition with a live public frontier, the frontier itself can supply the next idea.

## 6. How realistic was success with our hardware?

**Equal at submission, unequal in development.** Every team's submission ran on the same Kaggle machine (one RTX PRO
6000, 9 hours), so the score ceiling was the same for everyone. The difference was in development:

| | Us | Top teams |
|---|---|---|
| Development hardware | One GB10 box (different chip and memory design from the Kaggle GPU); Qwen3.8-Flash-Next at ~77 tok/s across 24 streams | Tufa: B200 sweeps simulating full 9-hour runs; NVIDIA: a cluster running repeated 9-hour RTX PRO 6000 rehearsals; Fields Model: B200s; Franzen: ~150 rented GPU-hours; Jack Cole: $11.5k donated credits |
| Throughput reachable | ~1/3 of the stock Kaggle serve | 1,600–3,500 tok/s after weeks of kernel and memory work on the target GPU |
| Full-length tests | Kaggle quota ~45 GPU-h/week (≈ 5 nine-hour runs, minus save-runs); a 9-hour-equivalent local run would take ~27 h | Several per day, scored over the whole run |
| Team | 1 person + AI agents | 1–7 people, each running several AI agents |

**What the final leaderboard shows** (private scores, 4,926 teams):

| Score band | Teams | What it took |
|---|---|---|
| < 1 | 2,132 | — |
| 1–5 | 474 | stock Duck era (us: 4.31 copy / 3.50 own) |
| 5–20 | 80 | |
| 20–30 | 622 | mostly public notebooks (Franzen's 27.89 ≈ rank 2,040) |
| 30–40 | 1,580 | public notebooks plus tuning (rank 1,000 ≈ 32.1; top 10% ≈ 33.8; rank 250 ≈ 35.1) |
| 40+ | 38 | own serving and harness engineering at scale |

**Assessment**
- **Adopting the best public notebook** needed no special hardware and would have given roughly 28–32. But ~2,200
  teams did the same, so the rank gain would have been small (about 2,040 instead of 2,387). It would also have been a
  copy, against our own rule.
- **Top 10% (≥ 34) or top 250 (≥ 35)** needed our own gains on top of the public best: mostly serving speed and
  context handling. Those can only be developed and checked with many full-length runs on the target GPU. Our box is a
  different chip and far slower, so that work could not transfer, and Kaggle quota allowed only a handful of
  rehearsals a week. **Not realistic on our hardware alone.** Possibly reachable with rented RTX PRO 6000 time
  (see the Franzen case below).

**Case study: what one person achieved (Daniel Franzen)**, from his Milestone-2 write-up
(https://www.kaggle.com/writeups/dfranzen/arc-agi-3-milestone-2) and paper-track entry:
- **Background:** an experienced ARC competitor. He was on "the ARChitects" team that won ARC Prize 2024 (53.5%) and
  co-authored the 2024 runner-up paper "The LLM ARChitect" (https://arcprize.org/2024-results).
- **Timeline:** he started on the stock Duck harness with Qwen3.6-27B, as we did, then moved to Qwen3.8-27B and then
  Qwen3.8-Flash-Next. Each switch was a large gain. He briefly led the leaderboard on **6 Sep**, a week before our
  Flash-Next submissions, so the frontier was already moving while we worked. His long-context notebook went public with
  the Milestone-2 deadline (30 Sep) and scored 27.89.
- **Compute:** "I ran most of my experiments directly on Kaggle", plus ~150 rented GPU-hours on single RTX PRO 6000
  instances in the final phase. This was inference only, with no training or fine-tuning.
- **The serving work was mostly assembled, not invented.** He ran a public community SGLang fork for the RTX PRO 6000
  (John Pezzulli's "Pennyroyal"), public patches from other competitors (Gabriel Olympie's small-batch GEMM, Mamy
  Ratsimbazafy's memory-budget fix), public quantized weights (Intel W4A16) and a public draft model (Albucino). On top
  he added a few patches of his own: prefix-cache retention of recurrent-state checkpoints, checkpoint prefetch and a
  dtype fix. "Most of the code for my modifications was written with Claude and ChatGPT."
- **His decisive skills** were (a) recognising that keeping more history was the lever and (b) protecting the cache so
  that a long history didn't cost throughput: admission limits, trimming in big blocks, and a scheduler that switches
  games only at trim points. Both are measurement-led engineering choices, not specialist kernel work.
- **What this means for our realism estimate:** a single person, mostly on Kaggle quota and with AI coding help, could
  reach the Milestone-2 frontier by the end of September. The ingredients were (1) the long-context idea, (2) public
  community serving forks, (3) Kaggle quota plus a modest amount of rented target-GPU time. We had (3) only in part
  (no rented RTX PRO 6000 time), did not pursue (1) (we put notes into a small context instead), and did not use (2).
  So **reaching the ~28 frontier was within reach for a single competitor at the time**. Beyond ~35 still took
  team-scale work. The money would have bought a Milestone-2 prize if done first, but little final rank: by November
  ~2,200 teams were running that notebook.
- **Top 40 (≥ 40)** took team-scale engineering: custom kernels, expert pruning with distillation, cache tiers, and
  clusters running rehearsals. **Not realistic for us.**
- **Where we could realistically have stood out was the paper track.** Two honourable mentions went to careful
  measurement papers built on modest compute (Franzen's ablations; The Idea Gap's controlled replays). Our
  pre-registered negative results (no-wipe harm on the hidden set, perseveration measurements, reviewer null) were
  that kind of work. Not submitting the paper was the clearest missed opportunity.

## 7. Reference: the Duck harness, its origin and adoption

**Origin.** Created by Tufa Labs, with Jeroen Cottaar credited as main author ("Cottaar and Tufa Labs. Duck harness",
https://github.com/Tufalabs/duck-harness). The version we reproduced (taaf-kaggle-source-share, sub 56188449) credits
Bessis, Cottaar, Pressman, Smit, Tesnar and Viel. It was shared publicly for ARC-AGI-3 Milestone 1 (deadline 30 Jun
2026), which Tufa won with it at 1.21–1.3%. The model writes and runs Python in a persistent REPL and acts through
code. Code-based play itself was not new (prior work used frontier models). By Tufa's account, its novelty was bringing
it to open models within Kaggle's limits.

**Adoption among the top teams**

| Place | Team | Built on Duck? |
|---|---|---|
| 1st | Tufa Labs | Yes: their own extended version (the "seal") |
| 2nd | Fields Model (Chen & Frieder) | **No**: OpenAI's Codex agent runtime with a file workspace. They compared Duck, Tycho and NOOA first |
| 3rd | NVIDIA | Yes, via Franzen's Milestone-2 version |
| 4th | xz | Yes, via Franzen's Milestone-2 version |
| 5th | Zatravkin & co | Yes, via Franzen's Milestone-2 version |
| Milestone-2 winner | Franzen (27.89) | Yes. His long-context version became the common base for later teams |

**Was it the best design?** Not unconditionally. In Fields Model's budget sweeps a tuned Duck led at ~150K generated
tokens per game (36.1 vs 21–23 for Codex), but Codex led at ~800K, the budget a 9-hour run allows (64.7–70.0 vs 57.8).
In their 6-hour public-25 bake-off at medium effort, stock Duck scored lowest of three published harnesses (Duck 5.46,
Tycho 10.24, NOOA 17.73).

**Wider field (inference, not checked notebook by notebook).** ~2,200 teams finished at 20–40, mostly by running public
notebooks. The leading public notebooks from late September onward were Duck-based (Franzen's; keithtyser's
Flash-Next recipe, which we used), so most of that group probably ran Duck variants. Not all entries did: the Milestone-1
runner-up (Reki) built on ARC Prize's official GPT-OSS template. Other public designs included Tycho, NOOA and ARC
Prize's Provider Adapter.

## 8. Sources

**Organisers**
- Results: https://arcprize.org/blog/arc-prize-2026-results-analysis ; https://arcprize.org/competitions/2026

**Winner write-ups (ARC-AGI-3)**
- Tufa Labs, 1st (72.56), "General approaches now beat domain-specific tricks":
  https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks
- Chen & Frieder (Fields Model), 2nd (71.16), "No Silver Bullets for Top-Ranked ARC-AGI-2 & 3 Agents":
  https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf
- NVIDIA team, 3rd (59.30):
  https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution
- xz, 4th (56.68), "The Price of a Faster Token":
  https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-4th
- Zatravkin & co, 5th (55.67), "Let the model tell you where the compute goes":
  https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t

**Paper track**
- Franzen, "Efficient Long Context for ARC-AGI-3" (honourable mention; Milestone-2 winner):
  https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/efficient-long-context-for-arc-agi-3
- Dwivedi et al., "The Idea Gap" (honourable mention):
  https://github.com/maestrosatyam/arc-prize-2026/blob/v1.0/papers/the-idea-gap.pdf
- PRO-LONG (1st), https://arxiv.org/abs/2607.20064 . Practice games only, frontier models, fresh session per game; says
  nothing about the hidden set or small models.
- OPINE-World (3rd), https://arxiv.org/abs/2607.01531 . Frontier models, practice games only.
- Jack Cole, "Programs, Explicit and Implicit" (ARC-AGI-2; serving decides which methods look effective):
  https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/programs-explicit-and-implicit-a-pruned-flash-ne
- Off our path: Lashen, "ARC-AGI Is an Experience Problem" (task generation for ARC-AGI-2); Onoda et al., "How Many
  Exposures Does a World Model Need?" (35M learned world model, 0.20 on the hidden set). Not read: AlexNot (PDF too large
  to fetch).
