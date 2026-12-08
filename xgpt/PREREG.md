# xgpt — cross-game post-training of the deployed controller (pre-registration, frozen before training)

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
