# Learning Game Dynamics into Weights at Test Time: a 3B Model that Trains Itself While It Plays

*DRAFT SKELETON — not for submission. The paper is submitted only after user review and
approval (LOOP_GOAL rule). Structure follows the 2026 Paper Prize rubric
(`docs/paper-rubric.md`): abstract / introduction / prior work / approach / results /
conclusion. Style target: short, clear, no filler. Placeholders are marked `[TBD]`.*

*Linked Kaggle submission: `[TBD: iteration-2 agent submission id; fallback: v7 = 55768025,
scored 0.06]`.*

---

## Abstract

Test-time training (TTT) is established for ARC's static puzzles. We show it works in the
harder *interactive* setting: a 3-billion-parameter open-weight model (Qwen2.5-3B) that,
during play on an unseen ARC-AGI-3 game, records its own transitions, fits a simple motion
heuristic, and fine-tunes a LoRA adapter to predict where the heuristic is wrong — learning
the game's dynamics into its weights while the episode runs. Against two controls on
`[TBD: N]` of the public games — the heuristic alone, and the same model given the same
examples in-context instead of in-weights — the trained model predicts held-out transitions
better than the heuristic floor on `[TBD: x/N]` games, while in-context prompting with
identical data often fails entirely (0.00 F1 on transitions with a real change, on some games). The learned
model drives a submitted playing agent via one-step lookahead. The result argues that for
dynamics learning under a small model's capacity, gradient integration beats context, and
that a world model need not be pre-trained: it can be grown per-game, at test time, on
hardware anyone has.

> **Framing update (2026-08-30):** the paper is framed around *inference engineering for
> test-time learning in a small model*: what it takes to make a 3B model learn a game's dynamics
> into its weights and act on them inside a 295 s budget — prefix-KV reuse for lookahead,
> constrained decoding on the residual grammar, adapter isolation (F32, KL fidelity), a measured
> explore/train/play split. The prediction study is the evidence that the learning is real; the
> mechanics findings (F29–F31) are the honest account of what still separates prediction from
> winning. Position against the weights-vs-KV-cache continual-learning debate
> (`docs/inference-engineering-assessment.md` §5).

## 1. Introduction

- ARC-AGI-3 games are novel by construction: no agent has seen their rules. The question
  is not *what the agent knows* but *how fast it can learn*.
- Claim: a small open model can acquire a usable model of a game's dynamics **into its
  weights** during a single play session, and this beats both (a) a hand-fitted motion
  heuristic and (b) the same model reading the same experience in-context.
- Why it matters for the 85% goal: sample-efficient test-time acquisition of environment
  structure is a component any ARC solver can build on; it decouples "capable model" from
  "model that already knows the task".
- `[TBD: one paragraph situating the submitted agent and its leaderboard score — written
  after the iteration-2 submission.]`

## 2. Prior work

- **Akyürek et al. 2024**, "The Surprising Effectiveness of Test-Time Training for Abstract
  Reasoning" (2nd-place 2024 paper award): TTT on static ARC puzzles — the precedent.
  **Our delta:** the *interactive, agentic* setting; the target is a world model (dynamics
  of an environment being explored), learned from self-generated experience during play,
  with heuristic-floor and in-context controls that isolate *where* the benefit comes from.
- **Li et al. 2024**, "Combining Induction and Transduction for Abstract Reasoning"
  (1st place 2024).
- **Bonnet & Macfarlane 2024**, "Searching Latent Program Spaces" (3rd place 2024) —
  latent-space search at test time.
- **Jolicoeur-Martineau 2025**, "The Tiny Recursive Model" (1st place 2025) — precedent
  that small models are prized; ours is small *and* general-purpose (an off-the-shelf LM).
- `[TBD: verify + complete against PRD §3.4 citation list (obligation R16); add any
  concurrent 2026 work found in the monthly scan (R15).]`

## 3. Approach

### 3.1 Setting
- ARC-AGI-3 interactive games (official engine, offline). The agent plays; every
  transition (frame, action, next frame) is recorded. No external data, no game-specific
  code, no knowledge of the goal.

### 3.2 Object-level representation
- Frames are segmented into objects (connected components); a transition is described as
  the objects before, the action taken, and the objects after.

### 3.3 The heuristic floor
- A mean-move heuristic fitted to the recorded transitions: per object type, the average
  displacement under each action. Cheap, surprisingly strong, and the bar every learned
  component must beat.

### 3.4 Residual learning into weights
- The model is *not* asked to predict frames from scratch. The prompt gives the objects,
  the action, and the heuristic's proposal; the target is the *residual*: per-object
  verdicts (ok / stop / override with a vector) plus run-length pixel masks for new
  objects. Four short lines of prompt at inference.
- LoRA (r=32, 7 projection matrices) on Qwen2.5-3B, ~6 epochs on the recorded pairs,
  checkpoint chosen on a dev carve balanced by correction type. Minutes on a single GPU.

### 3.5 Three arms — the controls that make it evidence
- **A (cold):** the base model, zero game experience.
- **B (in-context):** the base model with K = 8 or 32 recorded (prompt, target) pairs
  in-context — the *same data* the trained model gets, but in the prompt.
- **C (trained):** the LoRA-trained model, four-line prompt.
- Evaluation: per-transition F1 over changed cells, averaged over all held-out
  transitions (the locked metric) and, as the dynamics diagnostic, over only the
  transitions where something changed; held-out windows from *frozen* seeds never used in
  training — two under a seeking policy, two under random play; worst-of-3 repeats,
  dev-selected. The floor to beat is the heuristic's score on the same windows.

### 3.6 The playing agent (the submission)
- Explore with a fixed seeking policy → fit the heuristic → train the LoRA residual —
  all inside the episode's time budget → act by one-step lookahead: predict each
  action's outcome, prefer predicted change and novelty, penalise predicted no-ops;
  fall back to the heuristic when the model is unavailable.
- `[TBD: iteration-2 specifics — train only where the heuristic is wrong; lookahead at
  decision points; final time-budget split. Written after G6.]`

## 4. Results

*Rubric constraint: leaderboard and public-eval scores only — no train/dev numbers here.*

- **Kaggle leaderboard:** `[TBD: iteration-2 score. Context: v7 (this pipeline, first
  agent) scored 0.06; the random-clicker baseline scores ~0.09; leaderboard top ~2.8.]`
- **Public games:** `[TBD: per-game levels completed / scores from local runs of the
  submitted agent on the 25 public games, official engine.]`

## 5. Analysis: why weights beat context

*This is the Theory section the rubric asks for.*

- **The g50t exhibit:** identical examples, two deliveries. In-context (arm B): 0.00 F1
  on live transitions at both K=8 and K=32. In-weights (arm C): beats the heuristic floor
  on all four held-out windows, up to 2.7× on seeking windows. `[TBD: final table]`
- **Breadth:** across `[TBD: N]` certified games, trained beats the floor on both seeking
  windows on `[TBD: x/N]`; on both random-play windows on `[TBD: y/N]`. Honest negative:
  random-play windows are harder (distribution shift from the seeking policy that
  generated the training data); `[TBD: cd82 discussion — the one seeking miss]`.
- **What predicts in-context failure** (per-game data in `docs/game-atlas.md`): on
  live-transition F1 — the dynamics-isolating diagnostic — arm B's best score
  anti-correlates with shot size (Spearman −0.53, n=15); on the locked all-transition
  metric the effect compresses to −0.15 because no-change transitions dominate and
  every arm scores on them by predicting nothing. sc25 fails in-context
  with *short* shots, so the failure is not merely context length. Weight learning is
  indifferent to both dimensions. `[State the metric explicitly wherever a number appears.]`
- **The capacity argument:** arm B's shots are enormous (new-object pixel masks); a 3B
  model cannot reliably *generate* the correction format from context, but gradient
  updates integrate the same information into behaviour. Dynamics prediction is a
  many-small-facts problem — the regime where fine-tuning beats prompting.
- **What in-context failure is not:** not a data problem (same data), not a format
  problem (arm C emits the format fine after training) — a delivery problem.

## 6. Conclusion

- A world model can be grown per-game at test time in a 3B open model; weights, not
  context, are the medium that works at this scale.
- Generality: the recipe (record transitions → fit cheap heuristic → train residual
  corrector → plan against it) applies to any interactive domain with recordable state.
- `[TBD: limitations — one-step lookahead, distribution shift under policy change,
  single-GPU budget; and what closing them would take.]`

---

## Drafting checklist (delete before submission)

- [ ] 17-game sweep table committed → fill §5 breadth numbers (F29/G4).
- [ ] play_v3 / iteration-2 agent → fill §3.6 and §4.
- [ ] Iteration-2 Kaggle submission scored → link + Accuracy fill in §4.
- [ ] R16: verify every citation in §2 against the actual papers.
- [ ] R15: final concurrent-work scan before submission.
- [ ] Cut to length: rubric says shorter and clearer always wins; no filler.
- [ ] **User review + approval before any submission.**
