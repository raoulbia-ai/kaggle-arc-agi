# Decision memo — F35–F60 closeout (2026-09-01)

Scope: judgement only. No implementation. LLM research line CLOSED at F60 as
LLM AGENT ROLE PROMISING; explicit-agent line frozen at 625b485 pending external decision.

## 1. Explicit agent — what is established

- **Local capability (established):** a non-oracle, deterministic explicit agent wins 12
  levels across 6 dev games (tu93 5, re86 3, r11l 2, tn36 1, cn04 1, wa30 1) through the
  real competition framework, byte-stable across seeds, audited free of game-specific logic.
- **Reusable abstractions (established locally, partially cross-game):** directional
  passability, frequency-mask object identity, pose/avatar grouping, carry vocabulary,
  facing-dependent contact, budget/timer inference. Each generic-by-construction; carry+facing
  and pose machinery demonstrably reused across games.
- **External failure diagnosed (established):** v9 capped scored 0.02 (below the 0.09 random
  scaffold). Causally decomposed into (a) a 1000-action self-cap vs the uncapped random
  baseline (budget artifact - at matched budgets GoalAgent >= random: 1k 1-0, 5k 2-1 on 7
  untouched games) and (b) genuine exploration narrowness: premature commitment to one
  channel/interpretation, no global no-progress detection (F53 taxonomy).
- **Generic correction works on public-unfamiliar games (established):** the F54/F55
  stagnation/exploration manager won cd82 L1 (never previously won), tripled sp80 L1 speed,
  restored full channel coverage - with every dev-game win byte-identical, all seeds.
- **External generalisation: UNKNOWN.** The F55 manager (625b485) is built, audited,
  equivalence-verified, uncapped - and unscored. Nothing about its external transfer may be
  claimed until it is.

## 2. Frozen LLM (F51–F60) — causal progression and terminal limits

Established capabilities (each verified against a non-LLM control at its rung):
semantic hypothesis generation (retrospective rank-1 hits; prospective dc22 interaction
hypothesis verified by environment); discriminating experiment selection (9-click sweep found
the mechanism at action 599 vs 1616 for the strongest generic manager); hypothesis revision
(rejected its own contradicted models, twice); predictive state-machine reasoning (explicit
transition table); goal-frame construction (agent/collectibles/unlock; exit-threshold theory);
use of persistent external scientific memory; deliberate bounded multi-step experiment design
(18 programs, aborts respected).

Not established: level completion (0 across all configurations); evidence auditing - the model
never ran a null experiment and in F60 built its most coherent theory on systematically
miscredited evidence; robust exploitation under noisy causal attribution; competition-practical
throughput (median 100-125 s/call; ~1 h per 28-call attempt).

Attribution split: the **model** contributed genuine semantics at every rung; the **harness**
determined which semantics could appear at all (each new capability appeared only after a
specific interface improvement); the **boundary** reached is model-side: missing
meta-scientific instincts (null-testing, restraint under fixation) plus one representation
dilemma (controlled-and-autonomous same-colour motion cannot be attributed by colour-level
rules) that only an out-of-scope observation redesign could address.

## 3. Context/harness engineering result

Supported (within the tested setting - one game family, one model pair, n~1 per config):
frozen-weight agent capability is strongly modulated by context construction, external memory,
causal observation quality, reference stability and tool grammar. The ladder, weights fixed
from F57 on: 7B/noisy = fixed-point loops -> 27B/noisy = notice+reuse without interpretation ->
+denoising = durable discovery and localisation -> +rejection memory/stable refs = predictive
modelling and deliberate experimentation (wasted calls 15+/28 -> 6/28) -> +program batching =
1.7 -> 4.5 actions/call and native multi-step programs -> +agency/coordinate fixes = complete
goal-directed win-condition pursuit. Monotone semantic improvement; zero levels throughout.
NOT supported: generality beyond this setting, or any claim that further harness quality would
have crossed the conversion boundary.

## 4. Closed / deprioritised

- LoRA: closed (F49: no dynamics-limited frontier). Rational again only if a genuinely
  prediction-limited hidden-state frontier appears.
- Incremental dc22 harness repair: closed (F60 hard rule). Rational again only as a NEW
  research question (event-level causal attribution) - not as a win-chasing patch.
- Game-by-game vocabulary accretion: falsified as a growth strategy by the 0.02 arc.
- Larger local model search: deprioritised; rational only with a materially faster serving
  stack or a capability question decoupled from wins.
- Further scaffolding toward a forced LLM win: closed by the terminal rule.

## 5. External submission (625b485)

**Recommendation: SUBMIT WHEN APPROVED.** Information value is high in every regime:
- **> 0.09:** the corrective arc (budget fix + exploration manager) produced real external
  generalisation above the random scaffold - the strongest possible external datum, and the
  Accuracy input the paper needs.
- **0.02-0.09:** confirms the budget confound as dominant, quantifies how much the manager
  transfers - an honest calibration either way.
- **~0.02:** falsifies budget-plus-exploration as sufficient explanation; reopens the
  deployment-vs-architecture question with new data (diagnosis, not patching).
There is no substantive reason to hold: the artifact is frozen, audited, equivalence-verified;
cost is one daily quota. Requires: fresh explicit approval + a kernel push of the v6 notebook.

## 6. Project value ranking

1. **Consolidate (B)** - with the 625b485 score as the final external measurement folded in.
   The evidence base is rich, internally coherent, and at a natural narrative close; marginal
   agent-building value without new external data is low; the paper rubric (Kaggle score =
   Accuracy; novelty positioning vs TTT lines; earlier ties win) rewards finishing now.
2. **One genuinely new experiment (C)** - only candidate that clears the bar: a breadth run of
   the frozen F55 manager across the remaining untouched public games (cheap, closes the
   cross-game evidence gap for the manager claim, reopens no loop). Fold into B as validation.
3. **Continue general-agent research (A)** - lowest now. The justified next architecture
   (event-level causal attribution + uncertainty-driven exploration as first-class citizens)
   is a real direction but a bigger bet than pre-paper time supports.

## 7. Research story (assessment, not a draft)

The proposed framing is approximately right; sharpened to what the evidence carries:

> A generic, non-oracle explicit agent wins 12 levels across 6 ARC-AGI-3 games locally; its
> external failure was causally decomposed (budget artifact + premature commitment) and
> partially corrected by one generic stagnation-driven exploration mechanism (a first-ever
> unfamiliar-game win with zero regression). Above the same grounded toolbox, a frozen local
> LLM contributes real, monotonically harness-modulated semantic capability - hypothesis
> generation, discriminating experiments, predictive modelling, goal theories - but the tested
> 27B never converts understanding into completion, failing at evidence auditing rather than
> reasoning.

- Strongest positive claim: the explicit local capability + the diagnosed-and-corrected
  generalisation arc (with the external score pending as its endpoint).
- Strongest negative result: ten findings of pre-registered, no-goalpost-moving evidence that
  context engineering monotonically improves frozen-LLM scientific behaviour without producing
  a single level - a disciplined boundary result for small-model LLM-as-scientist claims.
- Most surprising: (a) the 0.09-vs-0.02 "worse than random" inversion being an action-budget
  artifact; (b) F60 - the model's most coherent goal-directed theory built on systematically
  miscredited evidence it never null-tested.
- Most useful engineering lesson: the load-bearing interface is CAUSAL ATTRIBUTION. Every
  major failure across both lines (F56 unconsumed discovery, F59 agency masking, F60
  miscredit) was an attribution-boundary failure; harness owns memory/legality/attribution,
  model owns semantics.
- Still needed for publication-quality: the 625b836/625b485 external score; seed/game
  replication of the ladder runs (currently n~1 per config); at least one further unfamiliar
  manager win to firm the cross-game claim; mock-based ablations of harness components.

## 8. Single recommended next action

**Obtain approval and submit 625b485** (kernel push + submit on approval) - it is the only
remaining action that adds external evidence, it is prerequisite to the highest-value path
(consolidation), and every possible score is informative.
