# kaggle-arc-agi: ARC Prize 2026 (ARC-AGI-3) working repository

Research notes, code and experiments from one participant's entry in the
[ARC Prize 2026 ARC-AGI-3 Kaggle competition](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)
(March–November 2026). ARC-AGI-3 asks an AI agent to learn and play unseen interactive grid games efficiently.

**Looking ahead:** [`docs/2026-12-08_arc-agi-4-outlook.md`](docs/2026-12-08_arc-agi-4-outlook.md) collects what is known about ARC-AGI-4 (2027).

**Start here:** [`docs/2026-12-08_post-competition-analysis.md`](docs/2026-12-08_post-competition-analysis.md) is the
post-competition analysis. It covers why our entries scored ~3–4 while the winners scored 55–72 on the same model and
GPU, how our ideas compare with what the top teams found, what went well and what didn't, and how realistic success
was on our hardware.

## Final result, stated plainly
- Final rank 2,387 / 4,923, private score 4.31. **That score belongs to a declared, unmodified copy** of a public
  notebook (Duck harness by Tufa Labs + keithtyser's Qwen3.8-Flash-Next recipe), submitted once as a control baseline
  and auto-selected by Kaggle because no final submissions were chosen.
- Our own harness changes (an episode ledger, and no wipe of the agent's notes on death) scored 3.30–3.50 on the
  private set: **no gain, a measured harm** relative to the unmodified base.

## What is here
| Path | Contents |
|---|---|
| `docs/` | Status page (`STATUS.md`), full working journal (`journal.md`), experiment protocol, pre-registrations, decision memos, debrief, unsubmitted paper draft, saved final leaderboards |
| `ledger/`, `nowipe/`, `selwipe/` | Our patches to the Duck harness (episode ledger, no-wipe, selective wipe), pre-registrations and analysis |
| `replicates/`, `flashnext/`, `animflash/`, `gptoss/`, `xgpt/`, … | Runners, gates and analysis for individual Kaggle and local experiment cells |
| `analysis/` | Transcript analyses (perseveration, deaths, stalls, restart simulation) |
| `src/`, `scripts/`, `submission/` | Earlier self-built agents (v0–v14) and Kaggle packaging |
| `results/` | Small result summaries only (≤ 50 KB each); bulk logs, game recordings and trained adapters are not published |

## Credits
The Duck harness is by Tufa Labs (Jeroen Cottaar et al., https://github.com/Tufalabs/duck-harness). The
Qwen3.8-Flash-Next serving recipe used for the Kaggle entries is by keithtyser. Much of the code and many of the notes
were written with AI coding assistants (Claude Code, Codex).

## Note on history
This public repository starts from a single snapshot. The full development history (376 commits, ~7 GB including
experiment output) is kept privately.
