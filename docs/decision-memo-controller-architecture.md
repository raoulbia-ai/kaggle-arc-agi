# Decision memo — controller architecture after the workbench closure (2026-09-04)

Inputs: F57–F60 (LLM scientist, closed PROMISING), A/B/C workbench experiments
(closed: MODEL LIMIT REACHED for local Qwen), phases CTRL→ABST→ACTV→CONTR→CONS
with blind gates V5–V9, hidden-set submissions (explicit agent 0.02 twice,
random scaffold 0.09, explore-first prelude 0.10 = current best).

## What the leaderboard lesson looks like after our A/B/C

Survives: executable evidence access measurably suppresses confabulation
(zero promoted confabulations in five workbench runs vs two full false
narratives from the F60 harness on the same games); lightweight harnesses,
authoritative deterministic state, and short act-observe loops are correct
engineering; persistent workspaces remove real inefficiency (60% analytical
reuse in C).

Does not survive at our model scale: model-led hypothesis formation. With
evidence, one-line counterexample/remote-effect/contrast affordances,
persistence, and bounded loops all present, qwen3.8:27b did not once call
the scientific instruments across 28 python turns and never generated the
discriminating question. The leaderboard architecture lesson is confounded
with controller quality: those systems run materially stronger reasoners.
Conclusion: the ARCHITECTURE hypothesis is still open; the LOCAL-27B
INSTANTIATION is closed.

## Our actual competitive edge (top capabilities by expected task value)

1. Matched success/failure contrast over RETAINED NULL EVIDENCE with
   consistency screening (found V9's true conjunction from stored data at
   zero action cost).
2. Converse-trial falsification (structurally kills false contexts that
   in-context confirmation can never kill).
3. Remote-effect attribution + guarded actuator replication (426/426 on V9's
   own trace; T4 guard never false-fires).
4. Conditional reachability as planner-consumable affordances (single-value
   and set windows, wait-routing, full-converse gate rules).
5. Meta-edge: a library of PRECISE, GROUND-TRUTH-GRADED decision-failure
   traces (V6–V9, F60, dc22) — raw material no public system has.

## Path assessment

- STRONGER-MODEL LLM-FIRST: untested; the instrument-neglect failure mode is
  exactly the kind that improves sharply with controller quality, and the
  epistemic benefits already appeared at 27B. But magnitude unknown, and a
  frontier controller cannot ship offline (distillation would be required).
  P(breakthrough | full build) unknowable today; testable for near-zero cost
  first. Rank: test cheaply, do not build.
- DETERMINISTIC CONS++: real, compounding wins on diagnostics; but V6→V9 is
  a diagnose→add-mechanism→new-gap cycle (joint latents, evidence
  acquisition, consistency/remote, parity lock...), each repair another
  formalism. Ceiling: fixed hypothesis language + no goal inference (V8/V9
  both starved with zero goal gradient). Caveat kept honest: the 0.02s came
  from the OLDER explicit agent — the IV/CONS line has never been externally
  measured. P(breakthrough) low-moderate as-is. Rank: keep as substrate.
- PROACTIVE HYBRID: deterministic machinery emits small structured
  "scientific packets" (event, contrasts, counterexamples, remote effects,
  control, reachability, open question) and a model makes ONLY the few
  judgements that cannot be enumerated: goal inference, abstraction repair,
  choice among precomputed candidates. This directly fixes the observed
  failure (instruments sat unused: the model receives ANSWERS, not tools)
  and preserves the anti-confabulation result. Still gated on some model
  making good judgements from packets — unproven. P(breakthrough) moderate,
  the highest of the three, but conditional on the same open question as A.
- BETTER (D): none identified beyond the hybrid; the honest addition is the
  meta-observation that BOTH A and C hinge on one measurable unknown —
  can any accessible model turn a complete evidence packet into the correct
  next discriminating experiment? That is a benchmark, not an architecture.

## The single cheapest discriminating experiment

FROZEN DECISION-SNAPSHOT BENCHMARK. Extract 20–50 graded moments from
V6–V9/F60/dc22 where all required evidence existed and the agent chose
wrongly (we have the traces AND the ground truth). Each snapshot: compact
board/state, the deterministic evidence packet, available actions, no truth.
Score four controllers per snapshot: qwen3.8:27b; 2–3 stronger local models
(gpt-oss:120b, qwen3:32b, deepseek-r1:32b are already on ollama; frontier
API optional for dev-only ceiling-reading); the CONS deterministic rule; and
packet+model hybrid prompting. Metrics: correct next discriminating
experiment, correct mechanism hypothesis, unsupported claims, token cost.
Hours of work; answers A-viability, C-viability, and B-baseline in one shot;
uses our unique graded-trace asset; requires zero refactoring.

## Breakthrough bars (frozen intent)

- Benchmark: some controller reaches ≥80% correct-next-experiment on
  snapshots where the deterministic CONS rule scores materially lower, with
  near-zero unsupported claims. Qwen-27B is expected to fail this; if ALL
  models fail it, no credible LLM path exists and CONS++ continues alone.
- Any later hybrid build: solves ≥2 contaminated diagnostics with ≥2× fewer
  actions than CONS alone, or a new independently blind win WITHOUT adding
  post-hoc mechanism types.
- External: a hidden-set score materially above 0.10 (the current best,
  which is an explore-first prelude — a standing reminder that engineered
  depth has not yet beaten breadth outside).

## Rabbit-hole guard (refusals)

No further qwen3.8:27b orchestration layers. No new bespoke variable types,
condition syntaxes, or game-specific rules in the deterministic line. No
full agent refactor before the snapshot benchmark. No distillation project
before benchmark evidence that stronger-model judgement patterns exist to
distill. No claims of hidden-set transfer without an external measurement of
the IV/CONS line itself.

## Recommendation

RUN CONTROLLER-SNAPSHOT BENCHMARK BEFORE ANY REFACTOR. Every downstream
choice (stronger-model test, hybrid branch, CONS++-only) is decided by its
outcome, it is the cheapest possible discriminator, and it converts our most
distinctive asset — graded failure traces — into the decision.
