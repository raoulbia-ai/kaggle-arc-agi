# Pre-registration — SELECTIVE-WIPE cell (ours, sel-wipe-v1, sha c08df0b698f5)
Frozen 2026-09-15 10:25, before any result. Kernel raoulbiagioni/taaf-duck-selwipe-flashnext; bundle
raoulbiagioni/taaf-selwipe-flashnext-bundle. Change: on GAME_OVER keep world/goal/action models + cross-level notes,
clear plan + open questions, prepend "GAME_OVER at action N after [seq]: the previous plan failed" to recent findings.

## Mechanism and predictions
Measured: stock wipe loses valid notes (11/11 in the control cell); no-wipe keeps the killing plan and dies more
(1.40 vs 0.76-0.88 deaths/run; fatal action re-executed within 3 sequences 66% vs 47-55%).
P1 (transcripts): notes present after death ~100% (as no-wipe), AND deaths/run and fatal-repeat share at or below the
base's (<= 0.9/run; <= 55%). Both decidable from this cell's public-25 transcripts.
P2 (score, public-25): no prediction (noise ±5 levels).
P3 (hidden): submitted Fri 18 Sep as the fourth hidden sample of ours; expectation >= the no-wipe sample and >= the
control if the perseveration mechanism is real; if the control ≈ 2.8 (base itself), expectation is parity.

## Gates
25 runs, 25 transcripts, no crashed run, Flash-Next served, "SELWIPE ACTIVE: True", bundle >= 0.75 x control (7.35 →
5.51), P1 death-rate half holds (deaths/run <= 0.9; if it fails, the cell is NOT submitted — the mechanism claim would
be falsified on the public games already). Nothing changes after results.
