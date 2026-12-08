# Step 3 pre-registration — DRAFT (not frozen): Duck harness + Qwen3.8-27B-FP8, reasoning_effort=medium

Status: DRAFT. It is frozen (hashed) only after the local GPU smoke test passes, because that test could force a change
to the treatment. No result from this arm exists. This is a NEW experiment, not an amendment of the gpt-oss
pre-registration (gptoss/PREREG*.md), which concluded HARM.

## Question
Does replacing the model inside the otherwise faithful Duck harness — Qwen3.6-27B-FP8 -> Qwen3.8-27B-FP8 — improve
ARC-AGI-3 score? Unlike the gpt-oss arm, this model is vision-capable, so images stay ON exactly as in the control and
the text-only confound that made the gpt-oss result uninterpretable does not arise.

## Treatment — exactly what differs from the control (builder qwen38/make_qwen38_notebook.py)
1. Weights: Kaggle model source `michaelpoluektov/qwen3-8-27b-fp8/transformers/default/1`, verified byte-identical to
   HF `Qwen/Qwen3.8-27B-FP8` (81/81 files, 0 size mismatches, 28.75 GiB); vision encoder unquantised.
2. Served model name `Qwen/Qwen3.8-27B-FP8`.
3. `reasoning_effort: "medium"` added to the existing `--default-chat-template-kwargs` (template default is xhigh).
   vLLM 0.19 merges server defaults with Duck's per-request `{"enable_thinking": true}` (`default | request`,
   `_prepare_extra_chat_template_kwargs`, chat_completion/serving.py:222), so medium applies to every request.
Everything else is unchanged: multimodal ON (current_grid), `qwen3_coder` tool parser, `qwen3` reasoning parser,
`preserve_thinking`, prompts, harness code, sampling, analyzer timeout, context budget, concurrency 28, per-game
runtime, bundle. No compatibility shims of any kind. Notebook cells differing from Tufa's share notebook: 6, 8, 12, 14.

Why medium (decided before any result): Qwen3.8 at default xhigh is extremely verbose (Artificial Analysis: 200M
output tokens to run its index vs 160M for Qwen3.6 and a 68M peer median) — the runaway-generation -> 900 s timeout
mode that crippled the gpt-oss arm. One benchmark series gives 52 xhigh / 44 medium / 35 off, and low is worse than
medium on both quality and agentic rounds. Effort is a declared treatment parameter the control does not have.

## Control
The same 4 faithful-Duck passes used throughout: `taaf-duck-gate` v1 (pass 0) and `taaf-duck-ctrl3` v1 (passes 0-2),
bundle score 1.589 (per pass 1.360 / 1.369 / 1.166 / 2.462).

## Metric and test (identical to the gpt-oss experiment)
S = mean over the 25 public games of (mean treatment passes - mean control passes), `final_score` per game.
Within-game permutation, 20,000 draws, seed 0. Null sd ~0.37; one-sided 5% bar 0.62; MDE ~0.92 at 3 vs 4 passes.
Tails are heavy and concentrated (vc33, ft09), so leave-one-game-out min S is reported.

## Protocol roles
Public-25 is the WORKBENCH (used a dozen times): it may decide, never be quoted as the result. The hidden leaderboard
(110 unseen games) is the FROZEN, reported measurement.

## Stage A — public-25 save-run: integration check + harm screen (3 passes)
Validity gates (all required; otherwise INVALID -> fix infrastructure only, re-push the same frozen notebook):
1. 75/75 runs, passes {0,1,2} x 25, no crashed runs, 75 transcripts.
2. Kernel log contains `STEP3 QWEN38 ACTIVE: True` (a Duck-shaped image + tool call dispatched as python on the
   Kaggle GPU) and `STEP3 MULTIMODAL: True`.
3. Server-side rejections/run <= max(0.5, 3 x control) — control is 0.00/run, so the bound is 0.5. Read timeouts are
   model behaviour and are REPORTED, not gated, with the dead-time fraction.
Reported, non-gating: timeouts/run and dead time vs control, tokens/run, text-only stops, empty-code calls,
leave-one-game-out min S, levels/pass delta.
Verdict (mechanical, in order): INVALID -> fix infra; HARM (S <= -0.62 and harm-tail p < 0.05) -> STOP, no
submission; otherwise PROCEED to Stage B. Stage A alone is never a demonstrated improvement.

## Stage B — hidden leaderboard (frozen measurement)
Submit-mode notebook (1 pass), save-run, one submission slot. Compare hidden score H_q with the faithful-Duck floor,
submission 56188449, which scored **1.0**. CONFIRMED iff H_q - 1.0 >= 0.62. Otherwise NOT CONFIRMED (if H_q > 1.0 it
is reported as a better leaderboard floor, not a demonstrated improvement). No resubmission to chase the bar; no
change of effort, prompts or settings between stages.

## Declared limitations
- reasoning_effort=medium is a treatment choice; a positive result is "Qwen3.8 at medium", not "Qwen3.8".
- Benchmark evidence for Qwen3.8 is partly vendor-reported; the independent AA index (34 vs 22) supports it.
- Local validation runs vLLM 0.17.1 while Kaggle serves 0.19.0. Processor resolution (CPU) was verified on 0.19;
  the GPU vision forward pass is verified locally on 0.17.1 and on Kaggle only by the STEP3 fail-fast request.
- Heavy-tailed, near-binary game scores; hidden-set variance assumed similar to public-25.
