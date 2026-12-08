# IV-4 spec + prereg — two-ledger composition architecture (Route C)

*2026-09-03. Mandated by the V3 judgement pass ("OPEN ONE BLIND COMPOSITION EXPERIMENT").
Gates and stop rules frozen HERE, before implementation and before the v4 bundle is
opened.*

## Blind-gate commitment (logged BEFORE the run, bundle UNOPENED)

- Bundle: /home/raoulbia/heldout_composition_v4_blind_bundle.zip — present on disk but
  NOT opened, listed, or inspected in any form until the architecture freeze commit
  exists.  Protocol deviation note: the bundle arrived before the freeze; blindness is
  preserved by strict ordering (zero bundle bytes read pre-freeze), attested in the run
  report.
- Ground-truth commitment (user-supplied): 
  4a670851d390cb6295a96ad78adee43f30fa829205125f7d453c1758a0e750d1

## Architecture (from the judgement pass; no V3-specific predicates)

1. **Two ledgers.** Validated operators: existing bar, unchanged, report-bearing.
   Controllable options: transitions intentionally reproduced on REAL executions
   (>=5 attempts, >=80% success, outcome signature verified per execution),
   plan-bearing only, always labelled "condition partially understood".
2. **Options** = (action sig, transition event, context template from observed
   positive states / best sound conjunction, execution program, reliability stats).
   Induced from event families with >=2 presences (validated or not) whose effect
   persists >=3 subsequent steps - closing the common-mode twin blind spot by
   measuring on real executions.
3. **Law probes** per level: contrast battery (blocked-move vs successful move vs each
   non-move action) classifying every volatile feature's driver class; NO residue/period
   assumptions anywhere - clock context is handled as OBSERVED signature values.
4. **Signature-based coverage**: coverage demands become (colour, observed
   clock-signature) pairs over signatures actually seen (cap 8) - replaces
   prefix-length residues.
5. **Composition drive**: greedy stacking of distinct executable options in ONE
   trajectory (reset forbidden while any unexecuted executable option remains);
   signature-seeking to satisfy contexts (pad-wait if pad drives the variable, small
   movement cycles if movement drives it; cap 16 steps); per-option verification with
   abort on mismatch; preference for compositions whose composite end-state hash is
   unvisited; depth cap 4; per-level attempt cap 12; failures decrement option
   reliability.  Reproduction trials and compositions are the same mechanism
   (a solo trial = composition of length 1).

## Gates (verbatim application)

1. **Mocks**: all 11 existing checks PASS, plus a new TwoLatch mock (V3 mechanics
   rebuilt as dev - two phase-coded latch devices, move-driven period-8 binary clock,
   win = both latched in one episode): IV-4 must WIN it via composition.
2. **V3 dev regression** (source now open, dev material): within 48k, >=2 controllable
   options and a composition reaching the both-latched state (win = +1 done).
3. **dc22 sanity**: >=10 validated @8k (regression floor; epistemic ledger must not
   degrade).
4. **Frozen blind gate (v4 bundle)**: architecture frozen by commit BEFORE the bundle
   is opened; one run @48k; frozen report before any reveal; grading vs the committed
   ground truth.
   - GO: WIN, or (>=2 distinct options composed in one episode reaching a never-visited
     composite state AND author-graded mechanism >=50%).
   - PROMISING: >=2 options composed, no win, mechanism >=33%.
   - NO-GO: <2 options composed despite ground truth containing >=2 reproducible
     mechanisms; or ANY wrong causal claim in the validated ledger; or composition via
     weakened evidence.

## Stop rules (binding)

No V3-specific predicates; no hardcoded clock/period assumptions; no manual target
semantics; one implementation + bugfix-only reruns; no post-ground-truth patching; no
second blind game after a clear NO-GO unless the run is procedurally invalid; if
reproducible effects fail to compose, the agent line CLOSES; if composition works only
by weakening evidence until a false operator appears, the line CLOSES; after the gate,
return to writing regardless of outcome.
