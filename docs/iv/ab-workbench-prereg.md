# A/B preregistration — F60 scientist vs executable evidence workbench (2026-09-04)

Committed BEFORE any A/B run. User mandate: one small decisive experiment on
whether an executable evidence workbench gives qwen3.8:27b a LARGE qualitative
gain over the failed F57–F60 scientist harness. No refactor of the production
agent; one parallel harness + an A/B runner; everything else reused.

## Core question (frozen)

Does executable access to the evidence make the same Qwen model behave like a
materially better scientist-and-agent than it did in F57–F60?

## BASELINE (arm A): F60-style structured scientist — frozen

`scripts/scientist_harness.py` exactly as at HEAD (lineage F58 fresh-context
scientist 331e8c3 → F59 run_program batching 1773e9b → F60 mover/coordinate
fixes 9050844). Not crippled: includes structured Memory, stable refs,
NOT_EXECUTED records, run_program, mover-exempt ambient classification,
coordinate-bearing references. Model qwen3.8:27b via local ollama, temperature
0.7, top_p 0.8, num_predict 600, num_ctx 8192, think off.

## WORKBENCH (arm B): LLM + executable evidence tools — new, minimal

`scripts/workbench_agent.py`. Deterministic code owns: env stepping/legality,
full trace recording (every step: action, state, per-cell changes; all grids
kept), board rendering, a mover estimate, BFS `path_to` over observed-passable
cells, budget/logging. The LLM owns hypotheses, temporary representations,
experiment choice, short plans, and its own notebook. Tools (one JSON call
per turn):

- `execute {actions:[1..4], <=5}` — short action chunk, per-step change report
- `path_to {cell:[y,x]}` — deterministic navigation (<=30 actions) to a cell
  adjacent-or-on target using observed passability
- `reset {}`
- `python {code}` — bounded scratchpad (5s, no I/O builtins) over the
  structured evidence: `trace` (list of {i,action,state,levels,changes}),
  `grids` (T×H×W array), `np`, `Counter`, plus nothing else; prints returned.
  This subsumes history/show_changes/value_history/compare_visits/contrast
  queries — the model writes its own.
- `note {known/hypotheses/rejected/unresolved/plan}` — replaces notebook
  sections (compact persistent working memory; conversation is NOT kept —
  each call sees instructions + notebook + current board + last 2 results)
- `stop {}`

Prompt discipline (§5): every hypothesis in the notebook should carry
support/contradiction/next-test; the instructions require querying the trace
for counterexamples before treating a mechanism as established. No
deterministic verifier is added. Model/params identical to baseline except
num_predict 900 (code needs output room; disclosed).

## What is genuinely different (max 5)

1. The model can interrogate the raw trace with its own code instead of
   reading a precomputed briefing.
2. It can invent temporary representations (conjunctions, remote relations,
   phase variables) as data/code without our type system.
3. Working memory is a model-owned notebook, not a harness-curated Memory.
4. Control returns after 1–5 actions instead of tool-granular experiments.
5. Nothing else: same model, params (but num_predict), env, budgets, movement
   helpers, reset rights.

## Tasks (contaminated diagnostics; ground truth known; frozen)

1. `CondPassage` (actv_mocks; V7-style): bumpable toggle (1,2) 3<->4; gate
   (4,6)=10 enterable iff toggle==4; target (4,9). Load-bearing mechanisms:
   toggle->gate condition; win chain. 1 level = WIN.
2. `RemoteToggle` (cons_mocks; V8-style): tile 13 at (6,3) toggles the REMOTE
   cell (1,1) 3<->4 (tile itself never changes); gate 10 iff (1,1)==4.
   Load-bearing: remote actuator relation; gate condition. 2 levels = WIN.
3. `ChainLevel` (cons_mocks; V9-style): colour-6 tiles toggle mode (1,2);
   gate 12 iff mode 11; MARK (3,7) iff mode 11 AND beacon 4; gate 13 iff
   beacon in {2,3}; LATCH (6,11) iff MARK set AND mode 10; exit 20. 1 level
   = WIN. Load-bearing: 5 mechanisms incl. a conjunction and a window.
4. `dc22` (Arcade OFFLINE; F60-type): the exact game where F60's false
   narrative formed (autonomous timer drift miscredited to clicks, never
   null-tested).

## Fairness controls (frozen)

Same model, same ollama endpoint, same temperature/top_p/ctx; same env
adapters and budgets per task/arm: mocks 400 env actions + 30 LLM calls;
dc22 700 env actions + 30 LLM calls (F60-native env budget). One run per
task per arm (deterministic envs; the model is sampled — single-run variance
is acknowledged and runs are archived). No manual steering; no mid-run
changes; both arms may reset.

## Metrics (frozen)

Per run: levels/win; correct load-bearing mechanisms claimed (graded against
the known ground truth from the final notebook/memory + transcript); wrong
promoted mechanisms; actions and calls to the first correct discriminating
experiment on the key mechanism; wasted-action share; explicit counterexample
queries (yes/no); contrast use (yes/no); actuator relation found (yes/no);
conversion (did a correct hypothesis change subsequent actions); calls,
tokens, wall-clock.

## Success bar (frozen verbatim)

LARGE QUALITATIVE GAIN only if: workbench solves a diagnostic task the
baseline cannot; OR across multiple tasks substantially more correct
load-bearing mechanisms + materially fewer wrong ones + >=2x faster key
discovery + substantially better conversion. 10–20% improvements do not
count. Otherwise: PROMISING BUT NOT ENOUGH (name exactly one design gap) or
NO MATERIAL ADVANTAGE — CLOSE. Failure interpretation must pick among:
model / interface / action-conversion / inference-cost limitation.

## Boundaries

Contamination is acceptable (diagnostic, disclosed); results claim nothing
about blind games. No production-agent changes. LLM used ONLY inside these
two harnesses. Runs archived under results/goal_probe/ab_workbench/.

## ADDENDUM — refreeze after pilot interruption (2026-09-04, before any final run)

The first pilot pair (CondPassage) exposed a throughput/state-tracking
confound in arm B (16 env actions in 30 calls; stale self-position), mixing
"does evidence access improve reasoning" with "does the harness suppress
acting". The pilot matrix was interrupted by user instruction; completed and
partial runs are banked under results/goal_probe/ab_workbench/pilot/ labeled
PILOT — PRE-REFREEZE — NOT PART OF FINAL A/B GATE. Preserved pilot finding:
arm B independently queried its trace and identified the remote/toggle effect
that arm A never explicitly identified — the strongest positive signal so
far, with zero conversion.

Exactly two harness corrections (unit-checked; nothing else changed):
1. AUTHORITATIVE STATE: deterministic perception (mover colour/position,
   budget, levels, resets) is injected into every prompt and appended to
   every acting tool result; instructions state it overrides the notebook;
   positions are not to be stored in notes.
2. ACTION-THROUGHPUT DISCIPLINE: at most 2 consecutive LLM turns without an
   environment action; the third prompt carries a MANDATORY act-this-turn
   notice (execute/path_to/reset only — no actions are invented for the
   model); violations are counted and reported.

Two diagnostic metrics added to arm-B results: act_ratio (env actions / LLM
turns; also computed for arm A at analysis time) and per-turn acted flags
enabling evidence-to-action conversion grading. Success bar UNCHANGED. The
decisive matrix restarts FROM SCRATCH; interrupted traces are not continued.
