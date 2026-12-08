# ARC-AGI-4 / ARC Prize 2027: what is known (as of 2026-12-08)

Companion to `docs/2026-12-08_post-competition-analysis.md`. This doc separates what the organisers have said from our
own inference. Update it as announcements appear.

## 1. What the organisers have said
| Item | Status | Source |
|---|---|---|
| Next benchmark | **ARC-AGI-4** | ARC Prize 2026 results analysis (4 Dec 2026) |
| Launch | "our aim is to launch it in Q1 2027"; more details "in the coming months" | arcprize.org/competitions/2026 |
| Theme | Two areas named as clear human–AI gaps: **open-ended invention** and **Human + AI > AI** | results analysis |
| Old formats | 2026 was "the last year ARC Prize will run the ARC-AGI-1 and ARC-AGI-2 format on Kaggle" | results analysis |
| ARC-AGI-3 grand prize | $700k **unclaimed** (top private score 72.56) | results analysis |
| Research context | The Research Summit 2026 included Kenneth Stanley (open-endedness) and Stephen Wolfram | results analysis |
| Updates | ARC Prize newsletter, signup: https://arcprize.kit.com/bc80575d89 (the "join our email list" link on the results page, promising "more ARC-AGI-4 news coming early next year"); ARC Prize event at NeurIPS, Atlanta, 12 Dec 2026 | results analysis |

**Not yet published:** release date, task format, rules, compute limits, prize structure, and whether ARC-AGI-3
continues as a Kaggle track alongside ARC-AGI-4. A secondary report (KuCoin flash news) describes ARC-AGI-4 as focused on
"autonomous open innovation". It is less reliable than the official pages and adds no detail.

## 2. Our inference (unconfirmed)
- **Open-ended invention** suggests tasks without a single correct answer, where the agent must produce something new
  and valuable. That would need a different scoring scheme from ARC-AGI-3's moves-versus-humans efficiency.
- **Human + AI > AI** suggests tasks scored on a human–AI team, or tasks designed so that today's AI alone falls short
  of a human with AI help.
- **Frontier models are close to saturating the current formats.** The organisers report three frontier models
  near-perfect on ARC-AGI-1, 2 and 3, and GPT-6.2 Astra at 100% on ARC-AGI-3 with a provider adapter. A format change
  is consistent with that.
- **If the Kaggle setup stays similar** (one GPU, fixed hours, no internet), the 2026 lessons likely carry over: open
  models such as Qwen3.8-Flash-Next were the common backbone, and serving capacity and context length decided most of
  the score.

## 3. What to do before launch (from our 2026 lessons)
1. **Watch the official channels** (newsletter: https://arcprize.kit.com/bc80575d89, arcprize.org, the Kaggle competition page) and read the rules as soon as
   they appear: compute limits, scoring, submission frequency, paper-track terms.
2. **Prepare reusable infrastructure now**, independent of the task format:
   - a fast serving stack for the likely open model on the likely Kaggle GPU, built from public community forks (as
     Franzen did);
   - long-context session handling and cache reuse;
   - a calibrated local test harness with repeated baselines, so the noise floor is known.
3. **Budget target-GPU time.** Rented time on the Kaggle GPU model (2026: RTX PRO 6000), since our GB10 box is a
   different chip and ~1/3 the speed (analysis doc §6).
4. **Survey public work weekly**, from the first week, and keep doing so to the end. In 2026 the decisive public release
   came after we stopped.
5. **Plan the paper track from the start.** It was our most realistic route to recognition in 2026 and was missed.
6. **Handle the admin.** Select final submissions, and submit the paper before its deadline.

## 4. Sources
- https://arcprize.org/competitions/2026
- https://arcprize.org/blog/arc-prize-2026-results-analysis
- https://arcprize.kit.com/bc80575d89 (ARC Prize newsletter signup, linked from the results page)
- https://www.kucoin.com/news/flash/arc-prize-announces-next-ai-benchmark-focused-on-open-innovation (secondary, less reliable)
