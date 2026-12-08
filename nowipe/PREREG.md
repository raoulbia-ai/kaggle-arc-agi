# Pre-registration — NO-WIPE-ONLY cell (ablation of the episode ledger; ours)
Frozen 2026-09-14 14:10, before any result of this cell exists. Kernel raoulbiagioni/taaf-duck-nowipe-flashnext;
bundle raoulbiagioni/taaf-nowipe-flashnext-bundle (patch no-wipe-v1, tool_agent.py sha256 2195e4810793 — one condition
changed: GAME_OVER no longer wipes the model-authored carried world model; level transition / run end still do).

## Mechanism (measured)
RESET after GAME_OVER restarts the same level, so the model's notes (world/goal/action model, findings, plan) remain
valid; the stock harness erases them at every death. Floor cell (Flash-Next base): 12 of 19 deaths had such notes and
10 of those were lost in the death report; re-population takes a median 1.5 turns and never happens in 17%. The ledger
cells (which include this change) lost 0 of 11.

## Predictions
P1 (mechanism, transcript-level): notes lost at death = 0% (control 83%). Decidable from this cell's transcripts.
P2 (score): NOT predicted to be detectable on public-25 (noise ±5 levels/cell). Hidden set: this cell is submitted as
the least invasive version of our change; expectation is "no harm" (>= the single-run base control), not a gain.

## Gates (submission)
25 runs, 25 transcripts, no crashed run, Flash-Next served, "NOWIPE ACTIVE: True" in the log, bundle >= 0.75 x the
control cell's bundle. Submitted only after the ledger replicate (15 Sep) and the base control (16 Sep) have used their
slots — i.e. the 17 Sep slot at the earliest — and only if the ledger replicate did not show consistent harm that this
ablation cannot escape (decided on the mechanism reading, not the score). Nothing here changes after results.
