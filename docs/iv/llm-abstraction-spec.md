# LLM-as-latent-abstraction-proposer: frozen spec + retrospective protocol (2026-09-03)

Question (only): can an LLM propose compact joint control variables that the
deterministic factorisation misses, with deterministic machinery the sole
authority for validation and use?  Motivating failure: V7's coordinated
indicator cells ((1,1),(1,2)) jointly encoded one categorical latent predicting
gate-10 passability, gate-11 passability, and the (2,8) 8->9 write; the frozen
learner treated them independently.

Committed BEFORE the single retrospective replay.  No re-tuning after.

## Evidence packet (identical for any proposer)

Anonymized variable ids v1..vn (the frozen learner's masked control variables),
values renumbered 0..k.  Contents ONLY: per-variable persistence class;
joint-tuple occupancy counts; same-step co-transition counts; event tables -
for each event id eN (an option outcome or passability attempt from the frozen
ledger): success/failure counts conditioned on each observed parent tuple.  No
coordinates, no colours, no prose, no raw trajectories.

## Proposal DSL (frozen bounds)

    LATENT z: parents=[vi,...]  (<=3)
              states=partition of observed parent tuples (<=4 states)
              predicts=[eN,...] (>=2 distinct events)

No other fields; no names beyond z/vN/eN; no free-form predicates.

## Trigger (one rule)

Factorisation failure: some event with >=3 occurrences has NO single variable
whose best value predicts it with precision >=0.8, while some observed
multi-variable tuple reaches precision >=0.8 with support >=3.  Evaluated when
an option fails certification or >=3 passability counterexamples accumulate.

## Verifier (frozen)

Episodes split chronologically: proposal evidence = first 60%, held-out = last
40%.  Proposals generated from the train split only.  ACCEPT iff on held-out:
(i) each claimed event's precision under the proposed z-state >=0.8 with >=3
occurrences (rare-event clause: >=2 successes and 0 counterexamples);
(ii) >=2 DISTINCT events beat the best single-parent predictor by >=0.2
held-out precision; (iii) live use would additionally require 3 confirming
planned interventions (the held-out split is the weaker retrospective
substitute, and is reported as such).  Any held-out failure rate >20% on a
claimed event rejects the whole proposal; rejected proposals leave no trace in
control state.

## Complexity control

score = sum of held-out precision gains - 0.1*(n_parents + n_states); admit at
most the single best proposal per trigger; smallest parent set wins ties; an
admitted z must subsume >=2 previously unexplained events.

## Deterministic baseline

Exhaustive enumeration of the ENTIRE DSL space: all parent pairs and triples
(budget 500 combinations), each scored/verified identically.

## Predeclared comparison metrics

m1 grouping found; m2 earliest train-prefix at which acceptance is possible;
m3 held-out precision gain per event; m4 combinations evaluated; m5
counterfactual abstract-state/option-predictability change.  The LLM earns a
role ONLY if strictly better on m1 (finds an accepted grouping enumeration
misses) or m2 with materially less search where search is expensive.  DECLARED
NOW: at <=500 combinations, search is not expensive, so m4 cannot justify an
LLM; and within a frozen enumerable DSL, exhaustive enumeration upper-bounds
any proposer on m1/m3/m5 by construction.

## Retrospective protocol (one run)

Build the packet from the frozen V7 trace via the frozen learner's bookkeeping
(no ground-truth access); run the baseline enumeration once; report trigger
firing, accepted proposal(s), held-out results, counterfactual effect.  The
LLM (frozen local qwen3.8:27b, thinking off) is run ONLY if the baseline fails
to find an acceptable grouping - per failure condition: "deterministic pairwise
search performs equally well or better" is NO-GO for the LLM role.

## Gate

GO (for an LLM integration phase): LLM strictly better per the metrics above.
PROMISING: LLM equal but materially cheaper at realistic variable counts.
NO-GO: baseline equal-or-better, or verifier rejects all proposals, or the
correct grouping is unverifiable on available evidence (an evidence-collection
failure, not a proposer failure).
