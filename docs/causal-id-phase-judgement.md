# Active causal system identification — phase judgement (2026-09-02)

Verdict summary: SUBSTANTIAL GENERALISATION (not genuinely new, not mere relabelling);
recommendation: DO FOCUSED DEEP RESEARCH FIRST. Full detail in session report; key content:

## Novelty audit (strict)
The atoms all exist in F35-F61 as hand-built one-offs: the F45c vanish gate is literally a
two-hypothesis likelihood test (redirect vs replacement); F45 _collision_explained adjudicates
agent-kill vs autonomous-collision; F49 carry confirmation is a scripted repeated-trial causal
check; F57c/F60 ambient baseline is a passive per-colour null model. What was NEVER built:
competing hypotheses as first-class objects, intervention selection BY expected discrimination
(the F54/F55 manager is coverage/novelty only), interventional controls (no run ever executed
"trigger vs matched control"), and deterministic adjudication (F57-F60 left hypothesis status
to LLM narrative). The repeated independent invention of special cases is evidence the
abstraction is load-bearing. Verdict: SUBSTANTIAL GENERALISATION.

## Failure-fit
- F53 premature commitment: DIRECTLY addressed (commitment = promotion without discriminating
  evidence; exploitation gated on low uncertainty).
- F60 spurious autonomous attribution: DIRECTLY addressed - the canonical case; one control
  trial (click a known-inert cell, watch the "affected" object) plus an autonomous-period
  hypothesis kills the F60 theory in ~2 interventions.
- dc22 late discovery: INDIRECTLY (selection helps only over represented hypotheses;
  hypothesis QUALITY was the LLM's contribution).
- F61 interference: LARGELY UNRELATED (a property of the old co-developed stack; this is a
  replacement architecture, changing the question).
- Hidden 0.02: NO CLAIM.

## Minimum viable representation (chosen: symbolic templates + count-based Bayesian scoring)
Entities = stable refs (exists); channels = legal actions. Hypotheses auto-instantiated from
every observed action-conditioned effect via a fixed CAUSATION-STRUCTURE template set (not
game semantics): {caused by that specific (action,target); caused by any action; autonomous
periodic(p); autonomous random(r)}; conditionals EXCLUDED from v1. Each hypothesis carries
trial counts for/against -> posterior weight. No latent learning, no program synthesis in v1.

## Hypothesis source
Template instantiation from observed transitions (nonparametric in content, fixed in
structure). Avoids rebuilding GoalAgent vocabulary because templates quantify WHO causes WHAT,
never what game concept it is. LLM reserved for role 2 (DSL-constrained proposer, deterministic
acceptance) as a later arm - v1 decisive experiment runs WITHOUT the LLM.

## Experiment selection (stronger than novelty/coverage)
Myopic expected-disagreement: for live hypothesis pairs (weight product above floor), find
interventions whose predicted outcomes differ; choose cheapest (action+travel cost) with max
weighted disagreement. Worked example - H1 click-A-toggles-B, H2 B-autonomous-every-N,
H3 any-click-advances-B: (i) control click on known-inert cell at an off-phase step separates
H3 (1 action); (ii) B-inert key presses across a predicted tick separates H2; (iii) double
click-A at controlled spacing confirms H1's toggle signature. Interventions: keys (also as
timing pads / B-inert controls), clicks (target + control cells), ACTION5/7, repeats, and
RESET as a phase-reset instrument (F49 determinism makes resets precise re-sync of autonomous
clocks - previously unused as an experimental tool).

## Identification -> exploitation bridge
Promoted mechanisms become factored operators: state (mover pos + per-ref effect variables);
operators = movement BFS (exists) + click/press causal ops. Planner = forward search over
operator sequences toward generically enumerated candidate goal states (extremize controllable
variables, cover reachable salient statics, trigger mechanisms in novel joint states), cycled
under the F55 progress clock. Reuse: F59 program executor as intervention runtime, BFS, refs,
denoiser (as observation layer, demoted from attribution authority). Replaced: GoalAgent's
semantic scheduler/goal vocabulary. Residual open problem: goal inference (named, not hidden).

## Decisive experiment (one)
Frozen set (provenance-checked, cleanest available - never used to design any agent
mechanism; nothing is fully virgin any more): ls20, s5i5, su15, bp35, m0r0, tr87. Arms:
CID-v1 vs frozen F55 manager, 1000 actions/game, seed 0, one implementation pass + bugfix-only
rerun. Metrics: M1 zero spurious causal promotions (post-hoc scripted trigger-vs-control
replay on fresh resets); M2 actions-to-first-verified-controllable-mechanism <= baseline;
M3 planner-over-learned-model reaches >=1 planner-chosen novel target state per game that the
baseline never reaches, or any level. Gates (pre-registered): GO = M1 clean AND (M3 on >=2
games OR a level the baseline lacks); PROMISING = M1 clean + M2 better + M3 weak;
NO-GO = any spurious promotion pattern or no metric advantage. No Kaggle submission.

## Focused research questions (for the deep-research mandate)
1. Practical online active causal-structure identification for small discrete action spaces
   and unknown factored state at 10^2-10^3 interaction budgets - which methods actually run?
2. Cheap myopic approximations to expected information gain over ~10-100 explicit competing
   mechanism hypotheses (pairwise-disagreement, BAMCP-lite) - accuracy/cost trade-offs?
3. Formal hypothesis languages for object-centric causal mechanisms that avoid pre-enumerated
   domain semantics (relational templates, schema networks, OO-MDP operator learning).
4. Systems coupling LLM-proposed formal hypotheses with programmatic statistical verification
   - reported failure modes (narrative confidence vs evidence).
5. Planning over interaction-learned relational/factored operators (learned-STRIPS style) at
   small sample sizes - maturity and pitfalls.
6. Generic goal priors for reward-free interactive play (empowerment/controllability) that
   convert identification into progress.

## Rabbit-hole stop rule (binding now)
Terminate the phase if ANY of: (a) the template grammar needs a game-motivated addition to
pass a specific game; (b) two consecutive iterations tune thresholds/priors without improving
the pre-registered metrics on the frozen set; (c) M1 unachievable without per-game exceptions;
(d) the decisive experiment returns NO-GO. One experiment; no retry beyond defect repair.

## Recommendation: DO FOCUSED DEEP RESEARCH FIRST
Questions 2 and 3 materially change the v1 design (selection rule and hypothesis language);
a bounded external pass de-risks the single permitted experiment. Paper writing (READY -
WRITE) proceeds independently and is not blocked by this.
