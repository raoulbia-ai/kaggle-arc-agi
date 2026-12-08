# FINAL A/B (refrozen harness, prereg 0a8a9db + addendum 8ae4c63)

Completed cells: CondPassage A/B, RemoteToggle A/B, dc22 A/B.
ChainLevel: SKIPPED mid-A-run by user instruction (could not change the
decision); no result file. Pilot in pilot/ (not part of this gate).

| task         | A lv | A act/calls (ratio) | A wall | B lv | B act/calls (ratio) | B wall |
|--------------|------|---------------------|--------|------|---------------------|--------|
| CondPassage  | 0    | 67/30 (2.2)         | 1200s  | 0    | 25/30 (0.83)        | 594s   |
| RemoteToggle | 0    | 25/31 (0.8)         | 1184s  | 0    | 12/30 (0.40)        | 431s   |
| dc22         | 0    | 48/30 (1.6)         | 1383s  | 0    | 10/30 (0.33)        | 918s   |

Mechanism grading vs ground truth:
- A: 0 correct load-bearing mechanisms on all three tasks. 2 confabulations
  promoted: dc22 click->T4-progress exit theory (the F60 false narrative
  REPRODUCED, no null test anywhere) and CondPassage door/key narratives.
- B: 0 full mechanisms; partial on CondPassage (learned action map, tracked
  the toggle/gate cells, CROSSED the conditional gate A never entered, ran a
  sensible occlusion test; out of calls 3 cells from the target). 0 promoted
  confabulations across all runs - notes stay observational. RemoteToggle
  and dc22: stalled at perception/action-mapping; the remote actuator and
  the timer were never probed. One wrong note (RemoteToggle "mover colour 0")
  contradicting the authoritative state line.
- B tool-use pathology (dc22): 19 python calls, nearly all "print the whole
  trace" re-run from scratch each fresh-context turn; zero targeted queries,
  zero null tests, zero accumulation of analysis results.

Watchdog: 0 forced violations anywhere (throughput discipline held);
authoritative state eliminated the pilot's position confusion.
Cost per run: A ~120k tokens / ~20-23 min; B ~90-160k tokens / ~7-15 min.

Verdict (frozen bar): no breakthrough solve; no multi-task mechanism gain;
>=2x discovery speedup absent (nothing was discovered to speed up).
PROMISING BUT NOT ENOUGH - ONE DESIGN GAP: cross-turn analysis persistence
(fresh-context turns re-derive the trace instead of building on prior query
results; the notebook carries prose, not analysis state). The branch does
NOT open. Failure class: primarily model limitation (evidence exposed,
discriminating questions not asked), amplified by that one orchestration gap.
Preserved positives: B never confabulated where A did twice; B's only
mechanism progress was evidence-grounded and partially converted (gate
crossing); the pilot's remote-effect discovery did NOT replicate.

# VARIANT C (persistent workspace; prereg 1845860) — EARLY STOP, IDEA CLOSED

| task         | C lv | C act/calls | py reuse       | artifacts | refused | instruments used |
|--------------|------|-------------|----------------|-----------|---------|------------------|
| CondPassage  | 0    | 11/30       | 12/20 (60%)    | 11        | 3       | mover() only     |
| RemoteToggle | 0    | 14/30       | 3/8            | 12        | 0       | none             |

The persistence mechanics WORKED: 60% of analytical calls built on existing
workspace objects, repeat-refusals eliminated the dump pathology, wall time
fell (342s CondPassage). The model did not: C/CondPassage never even
resolved the action map or mover (strictly worse than B, which crossed the
gate); C/RemoteToggle read its own avatar's movement as "swap operations"
and never touched tile 13. Zero hypothesis records, zero counterexample
queries, zero remote-effect queries - the one-line null-test and
remote-effect affordances went unused in every one of 28 python calls
despite per-prompt documentation. Zero confabulations (retained).

Early-stop rule (frozen): both C runs show no qualitative gain over B ->
dc22 not run. Causal attribution: the interface gap is fixed and did not
change outcomes; the binding constraint is the model. VERDICT:
**MODEL LIMIT REACHED — CLOSE LOCAL-QWEN WORKBENCH.**
