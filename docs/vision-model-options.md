# Vision model options for goal hypotheses (2026-08-30)

*Question: which open-weight vision-language model could read the board like a human does —
"that's the player, that's the exit" — within the Kaggle budget? Measured locally on the
GB10; web sources at the end.*

## What we measured (ar25, first frame rendered to a 480×480 PNG)

| model | load | GPU mem | goal sentence | short answer | what it said |
|---|---:|---:|---:|---:|---|
| Qwen3.5-4B (vision, cached locally) | 92 s | 9.1 GB | 7.6 s | 1.2 s | "navigate from the starting position (grey L-shape) to the exit (white L-shape) while avoiding the yellow L-shape" |

That reading is a coherent goal hypothesis, obtained from the picture alone, and it agrees
with the text-only 3B model's first pick (the white block). With thinking left on it spends
12 s narrating before answering — thinking must be off (`enable_thinking=False` on the chat
template; the processor warns but the template honours it).

## Candidates

| model | size (bf16) | vision | fits T4/P100 16 GB? | notes |
|---|---:|---|---|---|
| **Qwen3.5-4B** | 8.8 GB | native | yes (fp16, tight) | Apache 2.0, in our HF cache, on Kaggle Models (`qwen-lm/qwen-3-5`) — no dataset upload. Uses linear-attention layers whose fast kernels (`fla`, `causal-conv1d`) are not installed: torch fallback works, speed on Kaggle unmeasured. |
| Qwen3.5-9B | 19 GB | native | no | judging GPU only (RTX PRO 6000); better reads, same caveats |
| Qwen3.5-2B | 4.3 GB | native | yes | cheapest; quality unmeasured |
| Qwen3-VL-4B / 8B | ~8 / 17 GB | native | 4B yes | plain transformers architecture (no fla dependency), strong MMMU/DocVQA per 2026 roundups, Apache 2.0, on Kaggle Models (`qwen-lm/qwen-3-vl`) — the safer packaging fallback |
| Qwen3.5-27B | 52 GB | native | no | what the leading community harnesses run (Qwen3.6-27B-FP8); judging GPU only; 2–3 calls/game would fit but load time (~minutes) eats the 14-min first-action deadline |
| gemma4:26b (ollama, local only) | 17 GB Q4 | yes | no | our old baseline agent's model; not packageable for Kaggle |

## Budget arithmetic (295 s/game)

Goal reading is 2–4 calls per game (first frame; after each failed hypothesis; after a
level-up), ~1–8 s each on a big GPU. The cost that matters is the **one-off load** — 92 s
here for the 4B, from a warm disk; on Kaggle it is paid once per process, before the games
start (same slot as the 3B preload). Two models resident: 3B+LoRA (~7 GB) + 4B vision
(~9 GB) = ~16 GB — fine on the judging GPU, over the line on a 16 GB T4 unless the vision
model is 2B or fp16 with the 3B unloaded during reads.

## Recommendation

1. **Prototype with Qwen3.5-4B now** (cached, 9 GB, 1–8 s per read): feed the rendered frame,
   ask for player / goal / target, map the named target back to an object by colour and
   position, hand it to the same planner. Measure: levels finished on the 6 test games vs
   the text-only hypothesis.
2. If it helps: ship it via Kaggle Models (no upload); keep Qwen3-VL-4B as the fallback if
   the Qwen3.5 fla-less path is too slow on Kaggle; use `ARC_MODEL_SLOTS`-style gating so the
   visible T4 runs stay possible (2B there, 4B/9B on the judging GPU).
3. Use the official ARC-AGI-3 palette when rendering (the smoke test used an approximate
   one; the model still read the structure correctly).

## Sources

- Kaggle Models: [Qwen 3.5](https://www.kaggle.com/models/qwen-lm/qwen-3-5), [Qwen 3 VL](https://www.kaggle.com/models/qwen-lm/qwen-3-vl)
- [Qwen3-VL technical report](https://arxiv.org/pdf/2511.21631); [Qwen2.5-VL technical report](https://arxiv.org/pdf/2502.13923)
- [Think Visually, Reason Textually: Vision-Language Synergy in ARC](https://arxiv.org/pdf/2511.15703)
- [Best local vision language models in 2026 (TinyWeights)](https://tinyweights.dev/posts/best-local-vision-language-models-2026/); [7 best small LMs under 10B (Labellerr)](https://www.labellerr.com/blog/best-small-language-models-under-10b-parameters/); [Roboflow VLM comparison](https://playground.roboflow.com/models/task/vision-language)
- Community agents: [AR6420/arc-agi-3-agent](https://github.com/AR6420/arc-agi-3-agent); [ARC Prize 2026 discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133)
