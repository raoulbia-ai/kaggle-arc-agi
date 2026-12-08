# PILOT — PRE-REFREEZE — NOT PART OF FINAL A/B GATE

Runs under the pre-refreeze workbench harness (commit 5ccbcae, prereg 0a8a9db).
Interrupted 2026-09-04 ~08:1x UTC by user instruction: the first finished pair
exposed a throughput/state-tracking confound (B: 16 env actions in 30 calls,
position confusion) that mixes "does evidence access improve reasoning" with
"does the harness suppress acting".

- A_CondPassage.json  COMPLETED  (F60 scientist; 0 levels, 58 actions, ~1177s)
- B_CondPassage.json  COMPLETED  (workbench; 0 levels, 16 actions, 30 calls,
  ~583s; independently queried its trace and identified the remote/toggle
  effect of bumping (1,2) — the strongest positive signal — but never
  converted it: analysis-heavy turns + stale self-position)
- A_RemoteToggle run  INTERRUPTED mid-flight (no final JSON written; the file
  here is the earlier 2-call smoke test)
- B_RemoteToggle.json / B_dc22.json: 2-call / 1-call SMOKE tests only.

Preserved finding: on CondPassage the workbench made an evidence-grounded
remote-effect discovery the F60 arm did not explicitly make; not yet evidence
of superior task solving (zero conversion).
