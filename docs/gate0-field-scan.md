# Gate 0 — field scan (D0)

**Status: COMPLETE** (2026-08-17, two loop iterations). All planned sources scanned: 3 arXiv papers, all 3 Milestone 1 notebooks in full, the Redpill world-model notebook in full, top+recent forum, DVM repo, TAAF writeup.

## VERDICT: Track 1's research question is OPEN. The architecture is NOT novel. Reposition and proceed.

**Do not claim:** "nobody learns a world model / plans in simulation / explores by disagreement." That is false three ways:
- *Academically:* OPINE-World (78.4%, uncertainty-guided exploration, model-based planning — but API Claude, competition-ineligible, no capability analysis).
- *In-competition:* **Redpill** (§6) — online JEPA latent dynamics model, beam-search planning in latent space, **dual-predictor disagreement as the exploration signal** (Plan2Explore-style), no LLM, submission-ready. No reported score.
- *Preliminarily on the question itself:* AERA — "exploration necessary for 0.5B, optional for 1.5B" (2 points, tiny models).

**Do claim (unclaimed anywhere found):**
1. The controlled **two-factor sweep** — capability ladder × exploration policy, same harness, everything else held fixed (OPINE-World's own limitations defer exactly this).
2. The **mechanism test** (H2) — dispersion of the agent's own predictions as a *predictor* of where exploration returns vanish.
3. The **discovery/execution decomposition** against measured human baselines (H3) — nobody does it.
4. Variance-honest measurement (≥3 repeats) — Duck's own numbers (1.60 ± 0.45 over 20 tries) show single-run results are noise; the field mostly reports single runs.

The PRD's §11.3 stance ("the contribution is empirical, not conceptual") is now the *only* defensible framing — and it survives fully.

## Findings

### 1. OPINE-World (arXiv 2607.01531) — the architecture claim is gone
- Programmatic world modeling: LLM synthesizes an object-centric model *as source code*, refined by counterexample-guided inductive synthesis (CEGIS); two cooperating agents (actor + model-synthesizer); replay verification + model-based planning.
- **78.4% action-efficiency, 20/25 public games solved, no per-game training.**
- Exploration guided by a Bayesian "ontology error" (object-type adequacy) — *not* information gain / prediction disagreement.
- **Impact on PRD:** §3.3's claim ("none learns a transition model, none plans in simulation — the gap is structural") is falsified. Also tension with §5.2b: OPINE-World made a symbolic-synthesis engine work across 25 games, weakening the "symbolic fails at scale" argument (though their two-agent CEGIS loop is far heavier than what §5.2b rejected). H4's optional symbolic arm now has a strong published comparator.
- **Not covered by them:** capability ladder, returns-to-exploration analysis, discovery/execution decomposition.

### 2. AERA — "Explore Before You Solve" (arXiv 2605.25931) — closest neighbor to the research question
- Three-phase EXPLORE/VERIFY/PLAN agent; belief entropy as phase controller; entropy-driven vs random exploration compared.
- **Published preliminary evidence for H1:** with Qwen2.5-0.5B vs 1.5B, "exploration is necessary for the 0.5B model and optional for 1.5B" — a 2-point version of the capability-dependent-returns claim.
- Also: benchmark-validity critique — every public game reachable by non-intelligent strategies.
- **What they do NOT do (Track 1's remaining room):**
  - No capability ladder (2 sizes, both tiny; no heuristic control, no mid/large models)
  - No controlled two-factor sweep (policy × capability held otherwise identical)
  - No disagreement/dispersion-based selection; no test that dispersion *predicts* returns (H2)
  - No formal discovery-vs-execution decomposition against human baselines (H3)
- **Impact on PRD:** H1 can no longer be claimed as a novel hypothesis — it must be framed as *systematically testing and mechanizing* an effect AERA observed at 2 points. H2 (mechanism) becomes the primary novelty. Related-work section must lead with this paper.

### 3. Graph-based exploration (arXiv 2512.24156) — scaffolding-side evidence
- Training-free, no LLM: visual segmentation + salience-prioritized actions + directed state graph; shortest path to untested state-action pairs.
- Median 30/52 levels across 6 games; 3rd on private leaderboard; beats frontier-LLM agents.
- Evidence for the "scaffolding matters" side of the field disagreement — a useful rung-0-adjacent baseline and citation.

## Revised positioning (draft, for user review)

> Prior work shows world-model agents win on ARC-AGI-3 (OPINE-World) and gives 2-point evidence that exploration's value depends on model size (AERA). **Open:** nobody has swept a controlled capability ladder × exploration policy, nobody has tested a *mechanism* that predicts where exploration stops paying (H2: prediction dispersion), and nobody has decomposed the human-agent gap into discovery vs execution cost against the measured human baselines. That is the contribution.

The PRD's own §11.3 ("the contribution is empirical, not conceptual") anticipated exactly this situation — the field scan confirms the empirical territory is still open.

## 4. Milestone 1 notebooks — read in full (iteration 2)

All three pulled via kaggle CLI and analyzed end-to-end. **None has a learned world model, next-frame prediction, planning-in-simulation, or info-gain/uncertainty/disagreement selection.**

### Tufa "Duck" (1st, 1.21% official LB)
- **Model: `vrfai/Qwen3.6-27B-FP8`** (multimodal, 35.9 GB safetensors), vLLM 0.19.0 local, 64K context — answers PRD §5.2c open check (c): Duck is Qwen, not Gemma.
- CodeAct/REPL harness: one `python` tool; state as preloaded variables (`current_frame.ascii/.segmentation`, `history`, `transitions`); actions via `action([...])`. Both image (4× upscale, current frame only) and ASCII (region reads only — full-grid dumps discouraged); segmentation graph with position-invariant shape hashes is the primary view.
- "World model" = a **prompted textual scratch note** carried across FIFO evictions — not a model. Planning = the LLM writing BFS/beam/flood-fill in the REPL over its own inferred state space, then batching actions.
- Exploration: prompt-engineered "discriminating probe" when confidence is low; `board_changed` feedback flag; no quantitative mechanism.
- FIFO eviction at ~32K held context; UNDO deliberately withheld; per-game 45-min cap; **variance is severe** (1.60 ± 0.45 over 25 games × 20 tries; same submission scored 0.77–1.30) — validates PRD's ≥3-repeats rule.
- Their own ablation: hand-crafted tools *hurt*; gains from base model + multimodality.

### Reki (2nd) — full fork notes in `docs/reki-baseline-notes.md`
- Gemma-4-31B-IT, vLLM 0.23.0 local, images-only (4 frames, ×8 upscale), reflection memory every 10 steps (structured Markdown, persisted per game), dead-signature suppression `(color,size,is_rect,twins)` with K=2 reset per level, numpy saliency clicks on fallback. Plan queue ≤4 actions. Ablation knobs already expose our Track 2 arms and the ladder swap (`VLLM_MODEL_PATH`).

### forge (3rd, 0.86)
- Gemma-4-31B-IT, same vLLM stack; profile-driven with multi-candidate + LLM arbiter + confidence prompt **all built and all disabled in the scored run** (`LLM_ACTION_CANDIDATES=1`, `LLM_CANDIDATE_ARBITER=0`, `LLM_CONFIDENCE_PROMPT=0`) — the "best run disabled its own machinery" claim is confirmed verbatim in the profile env.
- Confidence-below-0.55→diagnostic-action prompt existed (a crude uncertainty→explore rule!) but was off. Per-state failed-action masking + reflection stayed on.

## 5. Other field signals (iteration 2)
- **Leaderboard has moved:** community Duck forks at 1.17–1.21% LB; people already running Duck with **Qwen 3.8 27B** (released 2026-08-14) — consider Qwen 3.8 27B as a ladder rung / submission candidate over Qwen3.6.
- **"Dynamic Value Model"** (forum, Aug 13): persistent JSON *value* model over hypotheses/subgoals with information-value/uncertainty fields in prompts; DeepSeek V4 Flash **via API** (competition-ineligible); 14.38% on public eval single-run. Prompted-value-judgment cousin, no learned dynamics, no capability analysis. Cite as related.
- **MCTS / BFS / graph notebooks exist** ("Monte Carlo Tree Search Solver", "Persistent Memory BFS", "Graph-Based Exploration Agent" — the arXiv graph paper has a Kaggle presence) — search over *real* actions or state graphs, not learned-model rollouts.
- Forum top/hot topics contain **no world-model or info-gain threads** — mostly logistics, model releases, Duck forks.

### TAAF Anim writeup (Aug 11, current Duck lineage) — operational intel
- **"Tokens are the real currency, not actions":** every run in their A/B hits the wall-clock cap; +17% tokens/action mechanically → fewer actions (one game: −54% actions). **Confirms PRD risk R3 as first-order:** K-sample disagreement must be budgeted in wall-clock, and the budget accountant must track tokens/action as a primary metric, not a diagnostic.
- Hard no-op guard: harness-level (executive) block of exact (level, state, action) known-ineffective repeats — generalizes Reki's per-state masking; blocked action costs an LLM turn but no game action.
- **Animation frames are dropped by every harness:** `arcengine.perform_action()` returns a frame *list* (internal animation steps); 13/25 public games are multi-frame (sp80: 22 frames, 624 transient-only pixels). `GameState.animation_frames` exists but is never consumed. Opportunity for the prediction probe (what exactly should "next frame" mean?) and for perception.
- Their A/B discipline (6 games × 4 passes, p-values, honest null result +1.4% p=0.92) is the field's variance bar — matches PRD ≥3 repeats.

## 6. Redpill "Latent Imaginations in Dream Rollouts" (Kaggle notebook, 53 votes) — full read
The one in-competition agent that actually learns a world model and plans in it. No LLM anywhere.
- **TinyJEPA**: action-conditioned latent dynamics — conv encoder → 128-d latent, EMA target encoder, GRU recurrent state, action embedding (incl. click x,y), **dual MLP predictors** trained online (latent MSE) on the agent's own transitions + replay buffer (truncated BPTT).
- **Planning**: beam search in latent space (depth 2, beam 16), imagined latents fed back through the GRU; executes only when confident (score margin + dual-predictor agreement gates). Fallback: single-step JEPA+CNN ensemble pick.
- **"Dream rollouts"** = Dyna-style *training* (imagine forward, loss vs real future frames), not decision-time planning.
- **Exploration IS disagreement-driven**: `‖z_hat_a − z_hat_b‖` is an additive score term and the confidence gate; plus surprise EMAs, count-based UCB novelty, free-energy-style habit commitment. This is Plan2Explore transplanted to ARC-AGI-3.
- **Caveats:** curiosity-shaped objective (novelty+progress in latent space), not goal-conditioned planning toward a decoded target; per-game from-scratch training on thousands of steps; **no reported score anywhere**; hand-tuned 7-term score cocktail.
- **For our harness:** reusable recipes — JEPA-with-EMA-target online training, dual-predictor disagreement as uncertainty signal, dreaming against real targets. And a citation obligation: sampled-disagreement selection exists in-competition in *neural* form; our H2 instrument (K-sample dispersion of an **LLM's** own next-frame predictions, swept across a capability ladder) must be positioned as the measurement instrument, not the invention.

## Sources
- https://arxiv.org/abs/2607.01531 (OPINE-World)
- https://arxiv.org/abs/2605.25931 (AERA / Explore Before You Solve)
- https://arxiv.org/abs/2512.24156 (Graph-Based Exploration)
