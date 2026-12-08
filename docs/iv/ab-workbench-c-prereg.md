# Variant C preregistration — persistent computational workspace (2026-09-04)

Committed BEFORE any C run. User mandate: the A/B result is established (less
confabulation, one evidence-grounded partial success, no material capability
gain); exactly one design gap is worth testing before closing — CROSS-TURN
COMPUTATIONAL ANALYSIS PERSISTENCE. Nothing else is redesigned.

## Hypothesis (frozen)

If qwen3.8:27b can accumulate executable analysis state across turns, it will
stop rediscovering the same evidence and instead build increasingly useful
models that generate the next discriminating experiment and convert into
action.

## C implementation (exact)

`scripts/workbench_c.py`, copy-iterated from the frozen B harness. Changes:

1. PERSISTENT WORKSPACE: one namespace survives across all `python` calls.
   `trace`/`grids` are rebound fresh each call; every other name the model
   binds persists. A compact WORKSPACE inventory (name -> type/size, capped)
   is shown in every prompt; contents are inspected only on demand.
2. LAB INSTRUMENTS (optional, inside the python namespace; the model decides
   when to call them; nothing runs automatically):
   `find_changes(cell|value|action)`, `value_history(cell)`,
   `remote_effects(action)` (non-mover cells changed on steps with that
   action - nothing is labeled "actuator"), `contexts(indices)` (snapshot of
   all multi-valued cells at given steps, for success/failure contrasts),
   `counterexamples(pred, outcome)` (steps where pred holds but outcome
   fails - the cheap null-test affordance), `record_hypo(id, effect,
   condition, support, counterex, status, next_test)` + `hypos()` (model-
   owned structured hypothesis records; no semantic gating), `mover()`
   (authoritative). <=10 instruments; reachability/navigation stays in the
   `path_to` tool.
3. TRACE-DUMP GUARD (interface constraint): one full-trace inspection is
   allowed; afterwards python output is hard-capped (1,200 chars) with
   guidance to filter/aggregate, and a call whose normalized code repeats an
   earlier call is REFUSED with a pointer to the earlier result and turn.
4. NOTEBOOK/WORKSPACE SPLIT: notebook = compact KNOWN/OPEN/REJECTED/GOAL/
   NEXT referencing workspace names; evidence lives in the workspace.
5. TURN DISCIPLINE kept from B (authoritative state; 1-5 actions; max 2
   consecutive no-action turns) with one amendment: a no-action python turn
   that binds >=1 NEW persistent workspace name does not advance the
   no-action streak; repeated/refused queries do.
6. Same model, same params as final B (num_predict 900 retained - no
   evidence it confounded), same 30-call / 400-action budgets.

## Protocol (frozen)

A and B cells are BANKED from the final A/B (same tasks, budgets, harnesses;
no reruns). C runs, in order: CondPassage, RemoteToggle; EARLY STOP if both
show no qualitative gain over B (then dc22 is not run and the idea closes);
otherwise dc22 completes the set. ChainLevel only if C gains clearly on all
three and a compositional stress is then needed.

## Quantitative bars (frozen)

Meaningful improvement requires >=2 of: (a) full load-bearing mechanism
identified on >=2 diagnostics where B had none; (b) solve or substantially
deeper progress on >=1 diagnostic; (c) the RemoteToggle remote-actuator
relation found in the frozen final run; (d) after ambiguous evidence, a
genuinely discriminating query/test within <=3 turns; (e) >=70% of
analytical turns build on existing workspace artifacts; (f) >=2x fewer
repeated/equivalent analysis queries than B. AND C must retain: zero major
confabulations, authoritative-state correctness, acceptable throughput.
BREAKTHROUGH (opens the branch) only if: C solves a diagnostic A and B both
failed, OR correctly identifies and exploits the key mechanism on >=2
diagnostics with clear action conversion. If C has persistence + cheap
counterexamples + remote-effect query + authoritative state + bounded loop
and still fails to ask discriminating questions, the verdict is MODEL LIMIT
REACHED - CLOSE LOCAL-QWEN WORKBENCH; no further harness layers.

## Preserved A/B bank (context, not re-litigated)

B: zero promoted confabulations; CondPassage gate crossed (A never entered);
pilot remote-effect discovery (unreplicated post-refreeze). A: reproduced
the dc22 false narrative. Negatives: 0 levels anywhere; B stalled at
perception on RemoteToggle/dc22; 19 near-identical whole-trace dumps.

## Pre-run checks (frozen)

Unit tests: workspace persistence (object from turn 1 used on turn 5),
dump-guard refusal of repeated code, output cap, auth state present,
watchdog incl. the new-artifact exemption. Then the diagnostics.
