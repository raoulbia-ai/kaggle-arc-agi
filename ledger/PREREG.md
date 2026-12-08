# Pre-registration — EPISODE LEDGER cell (Duck harness + our patch, Flash-Next serving)
Frozen 2026-09-13 23:37, before any result of this cell exists. Kernel raoulbiagioni/taaf-duck-ledger-flashnext;
bundle raoulbiagioni/taaf-ledger-flashnext-bundle (patch episode-ledger-v1, tool_agent.py sha256 8dfa55387103 (v1.1: per-action tally aggregated by action family; identical otherwise)).
Control: the floor cell raoulbiagioni/taaf-duck-flashnext v1 (byte-identical base, same day, same serving stack).

## Mechanism (measured on 100 control runs; docs/journal.md 2026-09-13 23:55)
Death knowledge is lost three ways in the stock harness: (1) the model-authored carried world model is absent before
77% of deaths; (2) when present it is wiped by the harness on every GAME_OVER (35/35 observed); (3) the raw record
leaves the 31.7k context after ~5 turns, and 19/47 identical-final-action repeat deaths happen beyond that horizon.
The patch: a harness-maintained ledger (deaths + executed sequence + repeat count, level-ups + preceding sequence,
per-action board-change tallies) rendered into every prompt, kept across deaths, cleared on level transition; and no
wipe of the model's own notes on GAME_OVER. No ground truth, nothing game-specific.

## Predictions (mechanism level; each decidable from the transcripts of this cell vs the floor cell)
P1 Repeat deaths beyond the 5-turn horizon fall: control 19/47 of repeats (12.7% of deaths). Prediction: < half that
   share among this cell's deaths (< 6.5% of deaths). Metric: analysis/death_wipe_replay.py "gap > 5 turns".
P2 The share of budget spent in identical-final-action death loops falls below the control's 13.5%
   (analysis/death_recurrence.py). Direction only; magnitude not predicted.
P3 The ledger is rendered in every run that has a death (harness-side, model-independent): "Episode ledger" appears in
   100% of transcripts that contain "The game is over." (control: 0%).
P4 Carried-model prevalence (model-authored block) is unchanged or higher (no wipe on death): control 52% of runs.
Falsification: if P1 fails (repeats beyond the horizon not reduced) the ledger is not doing what the mechanism says,
and the cell is NOT submitted regardless of its score.

## Score (public-25, noise-limited: MDE ~0.9 at n=25)
Expected effect small (upper bound of the death part alone is 3-13% of budget). We do NOT predict a detectable
public-25 gain. Submission gate: bundle >= 0.75 x floor cell bundle (harm screen only).

## Submission rule (declared now)
Submit iff all gates pass: 25 runs, 25 transcripts, no crashed run, Flash-Next served, "LEDGER ACTIVE: True" in the
log, ledger rendered in >= 1 transcript, P1 holds, bundle >= 0.75 x floor bundle. Credit Tufa Labs (harness) and
keithtyser (serving recipe) in the description; state our component. Hidden-LB reading: the base's identical-code
copies scored 4.17 / 4.33; a hidden score is attributable to the ledger only if it lies outside that range by more
than the noise those copies imply. Nothing in this file is changed after results are seen.

## Amendment 1 — 2026-09-14 00:40 (before any result of this cell exists)
P1 is underpowered as a BLOCK at one cell: with ~35 deaths, P(observing <= 2 beyond-horizon repeats | control rate
12.7%) ~ 0.18, and P(failing the block | true rate halved to 6.3%) ~ 0.38. Therefore: P1 is reported, not blocking —
the runner prints the observed count, the count expected at the control rate, and the one-sided binomial p-value
P(X <= observed | n = deaths, p0 = 0.127). Submission blocks only on the quality gates (25 runs/transcripts, no crash,
Flash-Next served, LEDGER ACTIVE, ledger rendered) and the harm screen (bundle >= 0.75 x floor cell). A P1 failure
(p-value > 0.5, i.e. no evidence of reduction) is recorded as "mechanism effect not demonstrated at n = 25" and no
mechanism claim is made until a further cell has been pooled. Nothing else changes.
