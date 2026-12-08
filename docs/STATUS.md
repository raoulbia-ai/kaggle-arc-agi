# STATUS — ARC-AGI-3 Kaggle (updated 2026-12-08; keep this the single current page)

## FINAL — competition closed 2026-11-02 23:59 UTC (checked 2026-12-08 via Kaggle API)
- **Final rank 2,387 / 4,923 teams, final (private) score 4.31.** Public-LB rank was 2,356 (3.37).
- **The counted score is the declared COPY**: 4.31 = sub 56264720, the byte-identical control of keithtyser's public
  Duck + Qwen3.8-Flash-Next notebook. We never selected final submissions, so Kaggle auto-selected (by public score),
  contradicting that submission's own description ("Will not be selected as a final submission"). Only one 4.31 exists
  among our submissions, so the match is certain; which second submission Kaggle auto-selected is not visible to us.
- Private scores of all Sep entries: control (copy) 4.31 | no-wipe (ours) **3.50** | ledger #2 (ours) 3.32 | ledger #1 (ours) 3.30 |
  faithful Duck + Qwen3.6 (copy) 0.93 | earlier own agents ≤ 0.15. Had our best own entry (3.50) counted: rank ~2,450.
- Contribution status: every entry carrying our changes finished 0.8–1.0 below the unmodified base on the private set too
  → our harness changes are a demonstrated HARM (no-wipe), not a gain; selective wipe never reached Kaggle scoring.
- Paper track: deadline 2026-11-09 passed; no evidence a writeup was submitted (draft docs/2026-09-17_paper-draft.md).
  If anything is ever written up, it must state that the leaderboard rank comes from the copied control.
- Oct 17–18: two local Perplexity post-death reviewer pilots (local/decision-*); no Kaggle submission, no gain claim.
- Leaderboards saved: docs/2026-12-08_final-private-leaderboard.csv, docs/2026-12-08_final-public-leaderboard.csv.
- Everything below this section is the historical working state as of mid-September.

## End goal (user, 2026-09-13 via /loop)
Hidden-leaderboard score >= 2x our best (best = 1.00 → target >= 2.0) from a submission that carries OUR OWN
contribution. Pure copies of public work may not be submitted. A combination counts only if we understand why it helps;
otherwise it is a guess and worthless (user rule). Paper track: on hold.

## Where we stand
| what | public-25 | hidden | status |
|---|---|---|---|
| our previous best (faithful Duck + Qwen3.6, sub 56188449) | 1.59 | **1.00** | banked |
| base: Duck + Qwen3.8-Flash-Next (keithtyser recipe, unmodified) | 3.87 (floor), 6.76 (keithtyser's own), 7.35 (control cell) — 26/36/36 levels | 4.17 / 4.33 = team BESTS over many submissions (single-run mean unknown) | NOT submitted (copy) |
| **ours: base + episode ledger v1.1** (sub 56219787) | 7.17 / 5.09 (cells #1, #2) | **2.60 / 2.93** (samples #1, #2; identical code) | **control = 3.37** (16 Sep); no-wipe 17 Sep 01:05 |
| Anim + Flash-Next (unmodified components) | 5.50 | — | NOT submitted (copy) |
| ledger cell #2 (replicate) | 5.09 / 33 levels | — | done 10:27 |
| **ours: selective wipe** (selwipe/, sha c08df0b6): keep world/goal/action models on death, clear plan, record the failure | 4.95 / 29 levels (15 Sep 12:48). **P1 holds**: notes kept after death 15/15; deaths/run 0.72 (control 0.88, no-wipe 1.40); fatal repeat within 3 = 50% (control 55%, no-wipe 66%) | **NOT submitted**: bundle gate 4.95 < 5.51 (0.75×control) failed; frozen PREREG blocks 18 Sep slot | first transcript-level effect of ours in the predicted direction on all three measures (one cell, 18 deaths); bundle within public-25 noise |
| **ours: no-wipe-only ablation** (nowipe/, sha 2195e481) | 6.05 / 32 levels; P1 holds (0/27 notes lost vs 11/11) | **2.89** (17 Sep) | save-run done 18:57 |
| base, keithtyser's own public-25 run (identical code) | **6.76 / 36 levels** | 4.17 / 4.33 | pulled 10:40 — shows our floor cell was a low draw |

Our contribution (ledger/): harness-kept logbook (deaths + sequences, level-up recipes, action-family tallies) rendered
into every prompt + no wipe of the model's notes on death. ~120 lines in Tufa's tool_agent.py; provenance + credits in
the bundle README and submission description. Pre-registration ledger/PREREG.md. VERDICT 2026-09-14 10:45: NO detectable effect — identical-code base cells span
26-36 levels (3.9-6.8 bundle); both ledger cells (35, 33) and Anim (34) lie inside; P1 null in both cells. Claim: none.

## Box → Kaggle plan (updated 15 Sep 21:55) — every local cell is tied to a Kaggle decision
Local cells (exact Kaggle model, 25 public games, identical settings, ~7 h each, zero quota; comparable only WITHIN the box):
TRIO DONE 17 Sep 00:00 (10 death-heavy games, ≥9 deaths/cell): NO-WIPE 4.30 deaths/run, 81% repeat deaths (the ledger's harm mechanism, measured); SELWIPE next-seq repeat 10% vs control 56%, notes kept 6/6, but deaths/run 1.00 vs 0.90 and levels 17 vs 18 → a validated FIX, not a gain. Earlier 25-game pair (16 Sep 08:15): all predictions in the predicted direction (notes wiped 2/2 vs 0/1; deaths/run 0.16 vs 0.08;
   fatal repeats 25% vs 0%; levels 16 vs 23) but only 6 deaths total → UNDER-POWERED (games get ~27% of Kaggle's tokens). Not evidence yet. Decides whether to spend 2.5 h of Kaggle quota on a NEW pre-registered selwipe Kaggle cell on Wed
   (gate calibrated against the base cells' spread, declared before the run) → Friday's free slot. No replication → no cell, slot stays free.
3. NO-WIPE local: STOPPED 08:30 (same under-powered design). REDESIGN (new PREREG first): 8 death-heavy games, Kaggle-equivalent tokens/game, fp8 KV server; control/selwipe/no-wipe ~4–5 h each → tells us whether the perseveration harm is robust; sets how Thursday's
   no-wipe hidden sample is read (perseveration vs ledger-text).
4. Next (Wed night): whichever lever the pair points to; candidates: context-window policy (Kaggle decodes only 6/25 games at a
   time, KV-starved — a harness-side history/prompt budget is ours and testable here), or a selwipe v2 wording if v1 replicates.
Kaggle (hidden, one/day): control Wed 01:05 (sign of our patch; box cannot inform this), no-wipe Thu, Fri = selwipe #2 only via the path above.

## Decision tree (next 48 h) — updated 15 Sep 13:05
- Selective wipe (ours): mechanism P1 holds on public-25 transcripts (deaths/run 0.72, fatal repeat 50%, notes kept 15/15) but the
  frozen bundle gate failed (4.95 < 5.51) → 18 Sep slot NOT used. Unblock only via a new pre-registered cell (Kaggle, 2.5 h quota)
  or local runs: the box now serves the exact Kaggle model, Qwen3.8-Flash-Next RadixArk NVFP4 (vision OK, 77 tok/s aggregate @24 streams ≈ 1/3 of Kaggle; local/flashnext/MANIFEST.md). Pilot OK (2 games: 4 levels in 30 min). Local cell pair CONTROL→SELWIPE (25 games each, 3.2× budget) running since 15 Sep 17:52 (server reload first), done ~08:30 Wed; PREREG local/flashnext/PREREG_local_cells.md.
- **17 Sep 17:20** Kaggle selwipe cell #2: 40 levels but deaths/run 1.64 and next-seq repeat 44% → mechanism gates FAIL, no Friday submission; perseveration-fix claim downgraded (does not replicate on Kaggle). NEW LEVER (ours, box-measured): Kaggle's 5 GiB game-memory pool serves ~3 of 25 games at once; emulated locally it costs 43% of turns and 7/18 levels. Testing ways to relieve it (16k window: weak; bigger pool: tonight).
- **NO-WIPE SCORED 2.89 (17 Sep 10:14; predicted ≤ 2.9 beforehand)**: all three no-wipe-carrying samples (2.60, 2.93, 2.89) sit ~0.55 below the control → the wipe removal is the harm, the ledger text is neutral. Selective wipe (ours) is the fix; hidden sample Fri if Kaggle cell #2 passes.
- **CONTROL SCORED 3.37 (16 Sep 14:00)**. Ours 2.60/2.93 → −0.6 vs base: no gain, likely mild harm (single-sample noise ~±0.3). 2× met only via the copied base; our component subtracts. No-wipe (17 Sep) splits ledger-text vs wipe-removal as the cause.
- Public-25 is closed as an instrument for these variants: 7 identical-base cells span 26-36 levels; ours 32-35. Only hidden samples decide.
- No-wipe-only ablation (ours, nowipe/) built and queued behind the control save-run; earliest submission 17 Sep.
- Control approved: taaf-duck-flashnext-control save-run running (also = floor #2 public-25 sample); submits 16 Sep 01:05.
- Hidden 2.60 (ours) vs base bests 4.17/4.33: fluke vs harm vs base-is-lower is undetermined. 15 Sep slot = identical
  re-submission of ours (sample #2). If it repeats ~2.6, a declared BASE control submission is needed (user's OK required).
- Restart-on-no-progress: falsified by simulation (net ~0). Local cells: feasible (~4 min/turn) but weak model.
- Hidden-set A/B is the instrument: sample #2 of the ledger (kernel v2) goes in tomorrow's submission slot.
0. Public-25 noise on this base is ~±5 levels per cell: harness nudges of a few levels are unvalidatable. Only
   deterministic components (solve a game every time) or hidden-set submissions can show an effect.
1. Hidden score of 56219787 lands:
   - >= ~4.6 (clearly above the base's 4.17/4.33): our component adds on the hidden set → go to 3.
   - within 4.0-4.5: indistinguishable from the base → the public-25 gain was noise or public-only → go to 3 anyway,
     but the claim stays "no demonstrated effect".
   - < 4.0: the ledger hurts on the hidden set → retire v1.1, keep the analysis, next lever.
2. Ledger #2 lands (or is killed by quota): ~7 → effect replicates on public-25; ~4 → cell #1 was a high draw.
3. Next week's 30 h: ablation cells to isolate WHICH line works (level-up recipe / tally / death lines / no-wipe),
   2 cells per variant minimum; only then a mechanism claim. Submit the best understood variant (1 slot/day).
4. If the ledger is noise: next measured levers (analysis/ ledger): never-solved games (g50t, sk48, sc25 ...),
   the ~40-50% of budget burned after the last level, no-action turns (~55% of turns).

## Live machinery (everything detached + cron-watched; check by PID/status.json, never by name)
- ledger/ledger_runner.py  → WAIT_SCORE: polls submission 56219787, journals the hidden score.
- replicates/saverun_cell.py --name ledger2 → WAIT_SAVE: pulls outputs to ledger_kaggle/saverun_output_v2, journals.
- Retired (RUNNER_FINISHED present, cron removed): flashnext (floor, STOPPED_NO_SUBMIT), animflash (STOPPED_NO_SUBMIT),
  animqwen (cancelled for quota), replicates/floor2 (cancelled for quota), gptoss (HARM, superseded), qwen38 (paused),
  xgpt (KILLED).
- Kaggle notebooks: taaf-duck-episode-ledger-on-flash-next (v1 = submitted cell, v2 = replicate). Deleted today to
  free the queue: taaf-duck-flashnext (outputs kept locally in flashnext_kaggle/saverun_output), taaf-duck-anim-qwen36.
- Quota: 45 h/week GPU since 14 Sep (Colab Pro linked; 15.4 h left this week); read via the Kaggle MCP (guide: ~/docs/guides/20260914_kaggle-mcp-howto.md).

## Analysis toolbox (analysis/, ledger/)
stall_inventory.py (per-turn timeline), death_wipe_replay.py (wipe/eviction exposure), death_guard_replay.py (hard-guard
precision: 18%, rejected), death_recurrence.py, postdeath_levels.py, level_gaps.py, never_solved_beliefs.py,
ledger/analyze_cell.py CELL CONTROL (PREREG readout). Control corpora: duck-harness/kaggle_gate/output +
kaggle_ctrl3/output (100 Duck+Qwen3.6 runs); Flash-Next cells in *_kaggle/saverun_output*.

## Standing rules
No pure copies submitted; credit sources; pre-register gates before results and never edit after; frozen v13 untouched;
sp80 runs need prior approval; long jobs detached (setsid nohup + cron); journal every session (docs/journal.md).
