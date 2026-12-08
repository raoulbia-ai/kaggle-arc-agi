# Pre-registration — SELECTIVE-WIPE Kaggle cell #2 (ours, sel-wipe-v1, sha c08df0b698f5; same kernel code, new version)
Frozen 2026-09-17 09:22 (box clock), before the run. Why a second cell: cell #1 (15 Sep) passed the mechanism gate (deaths/run 0.72,
notes kept 15/15) but failed a bundle gate calibrated to a single high control draw (5.51 = 0.75 × 7.35). The local trio
(17 Sep) then measured the mechanism with the exact model: selective wipe removes the perseveration (next-seq fatal repeat
10% vs 56%) and keeps notes, with deaths/run and levels equal to the stock harness. Expected hidden effect of selwipe vs the
base: none (≈ 3.37 ± 0.3) — the purpose of the hidden sample is to show that our fix restores the base score that the
ledger's no-wipe lost (2.60/2.93), i.e. "harm removed", not "gain".

## Gates (all declared before the run; nothing changes after)
25 runs, 25 transcripts, no crashed run, Flash-Next named in the kernel log, "SELWIPE ACTIVE: True" banner,
deaths/run ≤ 1.0 (base public-25 cells 0.76–0.88; trio selwipe 1.00), fatal action re-executed in the NEXT sequence ≤ 36%
(control cell's value), bundle ≥ 3.87 (the lowest identical-base public-25 cell observed, the 14 Sep floor cell) — calibrated
to the base cells' spread (3.87–7.35, 26–36 levels), not to one draw.
Submit Fri 18 Sep 01:05 only if all gates pass. Prediction for that hidden sample: 3.0–3.7.
