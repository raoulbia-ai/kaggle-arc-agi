# Step 2 pre-registration: Duck harness + gpt-oss-120b (frozen 2026-09-12, before any Kaggle result)

## Question
Does swapping the model inside the otherwise faithful Duck harness from Qwen3.6-27B-FP8 to gpt-oss-120b
improve ARC-AGI-3 score? This is the one untested lever with strong external evidence (ASTRA: a frontier
model in the same tool/code architecture). Every earlier falsified branch changed scaffolding around a
fixed mid-sized model.

## Treatment (exactly what differs from faithful Duck)
- Model: gpt-oss-120b (Kaggle model `danielhanchen/gpt-oss-120b/Transformers/default/1`, MXFP4), served by
  the same bundle setup command with vLLM 0.19 (wheelhouse `driessmit1/arc3-vllm-h100-wheelhouse-v3`).
- Parsers: `--tool-call-parser openai`, `--reasoning-parser openai_gptoss`; Qwen-only
  `--default-chat-template-kwargs {"preserve_thinking": true}` removed.
- Text-only: `MULTIMODAL_CONTEXT=''` (gpt-oss has no vision; Duck's native switch, image is supplementary).
- Tool-name compatibility adapter (disclosed; `duck-harness/gptoss/pypatch/duck_toolname_normalize.py`):
  strips any `<|...` suffix from tool-call names at `ToolAgent._chat_completion` and markup recovery.
  Measured need: 2/49 calls rejected as `Unknown tool: python<|channel|>commentary` locally. No capability,
  prompt, tool or game knowledge added; no-op on clean names.
- UNCHANGED: prompts, harness code, tools, sampling (T 0.6 / top_p 0.95 / top_k 20), thinking flag,
  analyzer timeout, context budget, concurrency 28, per-game runtime, bundle `taaf-kaggle-source-share`.
- `reasoning_effort` left at the template default ("medium"). NOT to be tuned on public-25 after results.

## Control
The 4 existing faithful-Duck passes on the public 25 games: kernel `taaf-duck-gate` v1 (pass 0) and
`taaf-duck-ctrl3` v1 (passes 0-2). Bundle score 1.589 (per-pass 1.360 / 1.369 / 1.166 / 2.462).

## Metric
Per-game score = `final_score` from benchmark.json (bundle scorer verified identical to the competition
metric). S = mean over the 25 games of (mean treatment passes - mean control passes).

## Noise (computed from control data only, before any treatment run)
Resampling passes within game, 3 treatment vs 4 control: null sd 0.37, one-sided 5% bar **0.62**,
MDE (80% power) ~0.92. Tails are heavy and concentrated: vc33 control passes 0.10 / 0.09 / 1.68 / 17.23
(the 2.462 pass is mostly one vc33 run); ft09 0 / 13.86 / 0 / 14.29. Hence the LOGO rule below.
Hidden leaderboard 1 vs 1 pass on 110 games (assuming similar per-game variance): bar 0.62, MDE ~0.94.

## Protocol roles (docs/experiment-protocol.md s.2b)
Public-25 has been scored against a dozen times: it is the WORKBENCH. Its numbers may decide, never be
quoted as the result. The hidden leaderboard (110 unseen games) is the FROZEN measurement and the
reported number.

## Stage A - public-25 save-run, integration check + harm screen
Run: gpt-oss eval notebook, 3 passes, 25 games (`taaf-duck-step2-gptoss`).
Validity gates (all required; otherwise INVALID):
1. 75/75 runs, passes {0,1,2} x 25, no crashed runs, 75 transcripts.
2. Kernel log contains `STEP2 GPTOSS ACTIVE: True` and `STEP2 TEXT-ONLY: True`.
3. Reported alongside, not gating: analyzer request errors/run and tokens/run vs control (KV capacity
   projected ~parity: ~193k vs 178k tokens, uncertain ~150k-230k); `Unknown tool` results; adapter
   normalisation count; malformed-argument / no-action turns.
Verdict (mechanical, in order):
- INVALID -> fix infrastructure only, re-push the SAME frozen notebook. Repeated substantive failure ->
  stop the branch with evidence preserved.
- HARM: S <= -0.62 and within-game permutation harm-tail p < 0.05 -> STOP. No submission.
- otherwise PROCEED to Stage B, reporting S, one-sided permutation p, and leave-one-game-out min S.
  Stage A alone never counts as a demonstrated improvement.

## Stage B - hidden leaderboard (frozen measurement)
Build the gpt-oss notebook in submit mode (1 pass) with the frozen builder, save-run it, submit one slot.
Compare its hidden score H_g with the faithful-Duck floor submission 56188449 (H_d).
- CONFIRMED: H_g - H_d >= 0.62.
- NOT CONFIRMED: otherwise. If H_g > H_d it is reported as a better leaderboard floor, not a demonstrated
  improvement.
No resubmission to chase the bar; no prompt, effort or setting changes between Stage A and Stage B.

## Deferred
Qwen text-only confound arm (`taaf-duck-step2-qwen-textonly`, 3 passes) separates "better model" from
"lost the image". Built and validated, NOT run: only for attribution, and the paper track is on hold.

## Declared limitations
Heavy-tailed, near-binary game scores; per-game variance on the hidden set assumed similar to public-25;
control passes from earlier sessions; local integration used vLLM 0.17.1 + Marlin while Kaggle uses
vLLM 0.19 native MXFP4; the adapter is required only if the 0.19 parser has the same defect; text-only
confound unresolved unless the deferred arm is run.
