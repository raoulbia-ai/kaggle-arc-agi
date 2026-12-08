# CID-v2 (conditional causal identification) — phase judgement (2026-09-02)

## F62 conditionality audit (offline, non-oracle, from saved traces/grids)
Over the 54 demoted CAUSED candidates: **24 (44%) show a compact SINGLE-factor separation**
between success and failure trigger contexts using only 6 crude generic observables;
23 no 1-factor separator (2-factor/latent/confounded unknown); 7 insufficient evidence.
The dominant separator is **previous value (size) of the affected object class** - e.g. on
one game, clicking object A makes B vanish only when B's class-size reads 14, failing at
23/32/41; multiple candidates in the same game share the SAME separating variable,
consistent with one underlying stage variable conditioning many effects (compact structure,
exactly conditionality's fingerprint). Caveat: 1-5 trials per side - individually weak,
collectively the predicted pattern. -> Proceeding to a proper mechanical test is justified;
a build is not yet.

## Novelty verdict: SUBSTANTIAL BUT RISKY EXTENSION
Not post-hoc grammar expansion IF AND ONLY IF the context generator is frozen, closed and
counterexample-driven (below). The v1 machinery (urns, odds, EIG, validation, bridge) is
reused unchanged; conditionality enters ONLY as refinement-on-demotion. The risk is real:
generic features will rediscover contact/facing-like predicates - admissible by provenance
(frozen generator), inadmissible by curation.

## Conditional representation (chosen: D+A hybrid)
CONDITIONAL(a*, c) hypotheses in the SAME family machinery: occ-urn on (a* AND c) steps,
abs-urn on (a* AND NOT c) and NOT-a* steps; same Beta(9,1)/(1,9), same 20:1 odds, same
validation. c = conjunction of <=2 admissible atoms. Spawned ONLY when the unconditional
CAUSED is demoted (counterexample-driven); top-K=3 single-atom refinements ranked by Bayes
factor on the family's stored history; a second conjunct ONLY if the best single-atom
refinement is itself validation-demoted AND residual separation exists. Depth cap 2 is a
hard evidence rule: routine need for >2 conjuncts = evidence AGAINST the approach.

## Frozen generic feature families (closed algebra, defined now, before any prospective run)
(1) previous value of the affected variable (size/position/presence); (2) presence/count of
each tracked ref class; (3) pairwise L1 distance / overlap between the intervention target,
the affected ref, and the mover (quantised at data-driven split points only); (4) attempt
phase modulo any VALIDATED period; (5) last-k action signatures (k<=2); (6) persistence flag
of the previous change. Nothing else. No named semantics. Thresholds only at observed split
points chosen by the frozen criterion.

## Induction algorithm
1 unconditional op demoted -> 2 collect success/failure trigger contexts from stored history
-> 3 rank single atoms by Bayes factor of the split -> 4 spawn top-3 CONDITIONAL hyps
(back-scored on full history, v1 bug-fix discipline) -> 5 EIG now includes boundary
experiments -> 6 promote/validate exactly as v1 -> 7 refine to 2 conjuncts only on demand.

## Active boundary testing
Validation spec for CONDITIONAL(a*, c): 4 trials = trigger-in-c (novel instance), trigger-
in-c, trigger-in-NOT-c (predict ABSENT - the matched boundary test), trigger-in-NOT-c; 4/4.
Where c is controllable, the agent DELIBERATELY creates c and NOT-c (movement for relational
atoms; validated ops for value/presence atoms; pads for phase); where not controllable,
opportunistic scheduling (wait for both sides) - and if both sides never occur, the operator
stays unvalidated. EIG framework extends naturally (candidate = context-setup + trigger).

## Causal claim (exact wording)
Where c was interventionally manipulated on both sides: "behaviourally validated conditional
intervention effect". Where c occurred only opportunistically: "predictively stable
intervention context". Never "cause" beyond these.

## Executable-operator bridge / tiering
IF c THEN a* CAUSES e compiles to: plan-to-c (movement BFS for relational atoms; validated
ops for value/presence/phase atoms) -> verify c observed -> execute a* -> predict e -> observe
-> continue. Tiering is explicit and honest: EXECUTABLE (c creatable from current control),
OPPORTUNISTIC (c observable, not creatable), OBSERVATION-ONLY (c never manipulable) - only
EXECUTABLE operators count toward gates. Known bottleneck stated: the existing BFS/F59
executor can create relational and phase contexts; value contexts require other validated
ops - context-creation is expected to be the binding constraint and is measured, not hidden.

## Exploitation objective (one)
Controllable state-space expansion: prefer target states that maximise (newly-EXECUTABLE
operators unlocked) + (unseen signatures reached), persistence-weighted. Subsumes v1's
frontier; consumes conditional structure (prerequisite discovery) without semantic goals.

## LLM role: ALGORITHMIC ONLY for the decisive test
The constrained-proposer role (sparse condition proposal from a success/failure table,
deterministically tested) is reserved and pre-registered as a fallback arm ONLY if Phase A
shows algorithmic atom-ranking failing where a proposal could succeed. Not used first.

## Anti-GoalAgent binding rule
A condition atom is admissible iff it is generated by the frozen feature algebra above,
committed before any prospective/matched run, with no additions, no renames, no per-game
atoms, and no post-result threshold edits. Any atom addition after results = phase
termination. Rediscovery of contact/facing THROUGH the frozen algebra is a result;
insertion of them is a violation.

## Provenance / evaluation audit
No clean prospective public games remain (every one of the 25 is now touched; F62 consumed
the weak-clean six). Strongest remaining evidence: (a) Phase A - RETROSPECTIVE on frozen F62
traces (diagnostic tier; no interaction; mechanical, not tuned per game); (b) Phase B - if A
passes - a MATCHED RE-EVALUATION on the same six games (new tier, named honestly: evidence
of architecture capability on known-hard cases, NOT generalisation) plus the pre-registered
synthetic conditional-mechanism suite for controlled ground truth. Any generalisation claim
from Phase B is forbidden by construction.

## Decisive experiment (bounded)
Phase A (offline, first): freeze algebra+algorithm+priors; run mechanically over all 54
demoted candidates in the six frozen trace sets. Gates: A-GO if >=8 candidates across >=3
games yield depth-<=2 conditional hypotheses that (i) reach 20:1 odds on history and
(ii) survive a within-trace temporal holdout (fit on first 60% of that family's trials,
test on last 40%, zero definite misses); A-NO-GO otherwise -> CLOSE the causal-ID direction.
Phase B (only on A-GO, one run): CID-v2 vs CID-v1 on the six games, same budgets/seeds;
B-GO = >=3 EXECUTABLE conditional operators prospectively validated (boundary tests included)
across >=2 games AND >=1 deliberate context-creation plan executed AND controlled transitions
CID-v1 could not reach; B-PROMISING = validated conditional operators with clean boundaries
but no executable tier; B-NO-GO otherwise (incl. routine >2-conjunct pressure).

## Contrary-case verdicts
1 identity-instability-dominant: PARTLY (23 unseparated candidates may include this; Phase A
holdout will not rescue them - measured, not assumed). 2 too-high-dimensional: TESTED by the
depth-2 cap as evidence rule. 3 history-dependent latent: PARTLY COVERED (previous-value and
last-k atoms); deeper latents out of scope - acknowledged limit. 4 rediscovers hand
semantics: handled by provenance rule; rediscovery-through-algebra is a finding. 5 goals
still uninferred: TRUE and carried - v2 can win only if progress correlates with controllable
expansion; explicit residual risk. 6 evidence contamination: TRUE for real games - hence the
matched-re-evaluation tier naming and the synthetic suite; generalisation claims excluded.

## Rabbit-hole stop (binding)
Terminate on ANY: atom/threshold/depth change after results; a game-specific predicate; a
dev-game failure motivating an atom; routine >2-conjunct need; validated-but-never-executable
operators at Phase B end; A-NO-GO; one v2 iteration only.

## Final recommendation: DO ONE RETROSPECTIVE FEASIBILITY TEST FIRST
Phase A is cheap, offline, uses no new evidence, mechanically tests the only load-bearing
uncertainty (compact separability at scale), and its NO-GO cleanly closes the whole
causal-ID direction before any further build.
