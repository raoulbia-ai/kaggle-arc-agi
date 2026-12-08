> **SUPERSEDED 2026-08-19** — this document belongs to the retired disagreement-exploration
> plan (everything before git tag `v1-disagreement-retired`). Kept as history. The current
> plan is [`PRD-v2_world-model-in-weights.md`](PRD-v2_world-model-in-weights.md).

# When does information-gain exploration stop paying?
### Capability-dependent returns to exploration policy in interactive reasoning agents

**Research brief** · v2.2 · 2026-08
*Supersedes v2.1 (architecture presented as contribution — see §7b), v2.0 (symbolic hypothesis sets as general apparatus), v1.0 (binary framing). See §10.*

---

## The question

> **At what base-model capability does information-gain exploration stop paying — and why?**

With a stated mechanism to be tested, not merely observed:

> **The value of an experiment is proportional to the disagreement it can resolve.** Stronger models arrive at a confident account of their environment from fewer observations, leaving less residual uncertainty for information-gain selection to exploit. If this is the operative mechanism, returns to exploration policy should track the **dispersion of the agent's own sampled predictions**, and the crossover point should be *predictable* rather than merely observable.

---

## 1. Motivation

A widely-held position — argued most explicitly in Chollet's *On the Measure of Intelligence* (2019) — holds that intelligence is best measured as the **efficiency with which experience is converted into competence**, rather than as final task performance. Benchmarks built on this premise score agents by how many environment interactions they need, relative to a measured human baseline.

Within that setting there is an unresolved and consequential disagreement about **where efficiency comes from**:

- One position holds that efficiency is largely a function of the **prior knowledge embedded in the underlying model**, and that agent scaffolding — exploration policy, memory structure, planning machinery — contributes little. Practitioners holding this view report that their gains came from better base models, not hand-built tooling.
- The other holds that **how an agent chooses what to try next** is the dominant term, and that principled exploration substantially outperforms heuristic search.

These are usually argued as competing accounts. **They are more plausibly both true, in different capability regimes** — which reframes the interesting question from *which is right* to *where is the crossover, and what governs it*.

This matters practically. If returns to exploration policy collapse above some capability level, then effort spent on sophisticated agent scaffolding is misdirected for frontier models and highly leveraged for smaller ones. That is directly actionable guidance, and it is currently unavailable.

## 2. Setting

The testbed is an **interactive reasoning benchmark**: an agent is placed in a novel environment with no instructions, receives a low-dimensional symbolic observation (a grid of ≤64×64 cells over 16 discrete values), and has a small discrete action set whose semantics are unspecified and environment-dependent. It must determine through interaction what the actions do, what the goal is, and how to reach it. Performance is scored as interactions taken relative to a **controlled human baseline** on the same environment.

Two properties make this setting well-suited. Human baselines are **empirically measured rather than assumed**. And environments are numerous and held out, so transfer is measurable rather than anecdotal.

## 3. Measurement apparatus

The headline question cannot be answered with aggregate efficiency scores, because those conflate two categorically different quantities:

- **Discovery cost** — interactions spent reducing uncertainty about dynamics and objective. An epistemic problem.
- **Execution cost** — interactions spent achieving a known objective under known dynamics. A control problem.

Exploration policy should affect the first and not the second. Measuring the aggregate cannot distinguish an exploration policy that helped the agent *learn* from one that merely helped it *act*. **Decomposing the score is therefore a prerequisite, not a separate contribution.**

### 3.1 Making the transition observable

Decomposition requires knowing when discovery ended — not observable in most agent designs. A reactive policy mapping observations to actions maintains no inspectable representation of its own understanding.

**The resolution is a prediction probe.** Before each interaction, elicit from the agent a prediction of the resulting state, together with a statement of the objective it currently believes it is pursuing. Compare both against what is observed, and log the result.

This yields **predictive accuracy as a function of interactions spent** — a continuous, directly measurable trace of the agent's developing model of its environment. **Discovery cost** is then defined as the number of interactions before predictive accuracy crosses a stated threshold; **execution cost** is the remainder.

The probe is deliberately architecture-light. It attaches to any agent capable of emitting a prediction, imposes no representational commitments, and requires no separately-trained dynamics model — an important property, since a learned dynamics model would be confounded for this purpose: its training data consists of environment interactions, which are precisely the resource under study.

**Exploration policy under this design.** Where a formal hypothesis set would supply disagreement directly, the probe supplies it by sampling: draw K predictions per candidate interaction and measure their dispersion. Interactions on which the agent's own predictions disagree most are those with the greatest expected information gain. This preserves the logic of optimal experiment design while remaining tractable over large or structured action spaces, where enumerating candidate models is not.

**On explicit symbolic hypotheses.** Maintaining a set of candidate transition programs, refuted exactly against observed history, is the sharper instrument where it is available: disagreement becomes exact rather than sampled. It is retained here as a **secondary condition on environments with small rule vocabularies**, and reported as a comparison against the sampled proxy. It is not adopted as the general apparatus, for two reasons. In environments whose mechanics differ in kind rather than degree, the candidate space cannot be enumerated, so system behaviour collapses onto the proposal mechanism rather than the refutation mechanism. And where an action is parameterised over a large domain — a coordinate on a grid, for instance — pairwise disagreement between candidates is not computable by enumeration.

### 3.2 Operationalising capability

The independent variable must be defined without circularity. Parameter count is a poor proxy across architectures (a sparse mixture-of-experts model with 3B active parameters is not comparable to a dense model of similar total size on any axis relevant here), and external benchmark scores import an unrelated task distribution.

**Capability is therefore measured endogenously, as predictive accuracy achieved per interaction spent** — how quickly a model becomes able to predict its environment. This is intrinsic to the task, requires no external benchmark, is instrumented by the probe in §3.1, and is available for every condition including non-model-based controls.

(Where the symbolic secondary condition applies, rule-survival rate — the proportion of proposed hypotheses surviving refutation — provides a sharper capability measure, and the two should be reported against each other.)

## 4. Design

A two-factor sweep: **capability ladder × exploration policy**, over held-out environments, with repeats.

**Capability ladder** (~5 rungs, ordered post hoc by measured predictive accuracy per interaction rather than assumed a priori):

| Rung | Proposer |
|---|---|
| 0 | Non-LLM heuristic hypothesis generator (control) |
| 1 | Small model (~4B class) |
| 2 | Mid model (~30B class, sparse) |
| 3 | Mid model (~31B class, dense) |
| 4 | Large model (~80B class, sparse) |

**Exploration policy:** expected-information-gain selection versus heuristic/random selection, held identical in every other respect.

**Mechanism test:** log **prediction dispersion** — the disagreement across K sampled predictions — at every decision point. The mechanism in §0 predicts that the marginal benefit of information-gain selection is proportional to this dispersion. If it holds, the crossover is predictable from dispersion alone — a substantially stronger claim than observing where the curves meet.

## 5. Hypotheses

| | Statement |
|---|---|
| **H1 — Capability-dependent returns** | The benefit of information-gain exploration declines monotonically with proposer capability, and the decline is steep enough to identify a regime where it ceases to be worth its cost. |
| **H2 — Predictive uncertainty is the mechanism** | The marginal benefit of information-gain selection is proportional to the dispersion of the agent's own sampled predictions, making the crossover predictable rather than merely observable. |
| **H3 — Discovery dominates the human gap** | Decomposed, the agent-to-human ratio is substantially larger for discovery cost than for execution cost — the gap is primarily epistemic. |
| **H4 — Priors transfer** | Because environments share structural priors (objectness, persistence, collision, counting, symmetry, causality), discovery cost declines with the number of environments previously encountered; execution cost does not. |
| **H0 — Null** | Returns to exploration policy are flat across the capability ladder, or noise dominates the effect at every rung. |

H2 is the load-bearing hypothesis. H1 without H2 yields an empirical curve; H1 with H2 yields an explanation, and a prediction that transfers to models outside the ladder.

## 6. Measurements

- **Discovery cost** and **execution cost**, separately, per environment, per rung, per policy, against human baselines.
- **Predictive accuracy per interaction spent** — the capability axis.
- **Prediction dispersion** across K samples, per decision point — the mechanism variable.
- **Marginal benefit of information gain** = discovery cost (heuristic) − discovery cost (info-gain), per rung.
- **Model fidelity** — next-state prediction accuracy on held-out transitions as a function of interactions spent.
- **Sensitivity of the decomposition to the accuracy threshold.** The threshold is a free parameter; robustness must be demonstrated or the dependence reported.
- **Discovery cost versus environment ordinal** (tests H4).
- Variance across repeated runs. Not optional — run-to-run variance in this class of environment is severe and single-run results are uninterpretable.

## 7. Why this is tractable now

The design is a two-factor sweep with repeats: roughly five proposer rungs × two exploration policies × many environments × multiple runs, each step involving inference. Under metered inference this is prohibitive. Under local high-throughput inference on desk-class accelerators it is routine — bounded by patience rather than budget, which is what permits variance to be characterised properly rather than assumed away.

## 7b. Relation to existing work

A survey conducted before committing to this design established that the **architecture is not the contribution**; the measurement is. Three neighbouring results bound the claim:

- **Programmatic world models with model-based planning and uncertainty-guided exploration** have been demonstrated in this benchmark family, reaching high accuracy on public environments using a frontier hosted model. This establishes the architecture and removes any claim to it. Notably, that work's own limitations section defers a **same-model comparison** — holding the agent fixed while varying the underlying model — to future work. That deferred study is the present proposal.
- **Predictor disagreement as an exploration signal** has been implemented in this setting, following the established ensemble-disagreement line of work in model-based exploration. The present proposal therefore does **not** claim that disagreement can guide exploration. It claims that **the magnitude of that disagreement predicts where the returns to exploration vanish** — a narrower and testable statement.
- **The qualitative capability claim is already in print**: at least one report observes that exploration is necessary for a very small model and optional for a moderately larger one. Two points, at small scale, without a mechanism. The present proposal converts that observation into a controlled multi-rung relationship with a stated and tested mechanism.

**A methodological observation from the same survey**, which bears directly on §6: a widely-used agent in this benchmark reports a score of **1.60 ± 0.45 across twenty runs of an identical submission** — a coefficient of variation near 28%. Single-run comparisons in this literature are therefore largely uninterpretable. The repeat discipline specified in §6 is not conservatism; it is a precondition for any claim made here, and its absence elsewhere is a substantive limitation of the existing results.

## 8. Expected contributions

1. **A controlled capability-conditioned account of returns to exploration policy** — one harness, everything held fixed except the underlying model and the exploration rule. This is the same-model comparison deferred as future work by the leading architecture result (§7b), and it converts an existing two-point observation into a multi-rung relationship.
2. **A mechanism** — the agent's own predictive uncertainty as the quantity governing those returns, tested rather than asserted. The claim is not that disagreement guides exploration, which is established, but that its magnitude *predicts where exploration stops paying*.
3. **A decomposition methodology** separating discovery from execution cost, applicable to any interactive benchmark scored on interaction efficiency, and independent of whether the specific agent performs well.
4. **Empirical estimates** of discovery and execution cost against measured human baselines, which do not currently exist.
5. **An open instrument** for reproducing all of the above.

Contribution 3 is deliberately independent of agent performance and remains valid — arguably becomes more interesting — if the agent performs poorly.

## 9. Limitations

- **Resolution.** Roughly five rungs may reveal a monotone decline without resolving a sharp crossover. The claim must be scaled to what the ladder can support; a knee should not be promised in advance.
- **Threshold choice.** The accuracy threshold defining "discovery complete" is a modelling decision. Mitigated by sensitivity analysis, not eliminated.
- **Sampled disagreement is a proxy.** Prediction dispersion approximates the disagreement a formal hypothesis set would make exact. A model may be confidently wrong — low dispersion, low accuracy — which the proxy cannot distinguish from confidently right. The symbolic secondary condition (§3.1) exists partly to bound this error; the divergence between the two measures should be reported.
- **Probe reactivity.** Eliciting a prediction before each action may itself change the agent's behaviour, in the manner of a think-aloud protocol. A no-probe control condition is required to establish that the measurement does not create the effect it measures.
- **Ladder confounds.** Rungs differ in training data and architecture as well as capability. Endogenous capability measurement mitigates but does not remove this; the ordering is empirical, and any non-monotonicity is itself a finding.
- **Baseline population.** Human baselines derive from a specific participant population and inherit its characteristics.

## 10. Revision note

**v1.0 → v2.0.** v1.0 framed this as a binary adjudication: does exploration policy matter, or does base-model capability dominate? That framing assumes a winner. Disagreements of this shape more often resolve to *both, in different regimes*, in which case a binary test yields a muddy verdict where a two-factor sweep yields a curve. v2.0 promoted the crossover question to the headline, added an explicit mechanism (§0, H2), and demoted the discovery/execution decomposition from research question to measurement apparatus.

**v2.1 → v2.2.** A survey of neighbouring work (§7b) established that the architecture — programmatic world models, model-based planning, disagreement-guided exploration — is already occupied, and that the qualitative capability claim has been reported at small scale. The contribution is therefore repositioned from architecture to **measurement**: the controlled sweep, the mechanism, the decomposition, and the variance discipline. **No element of the experimental design changes.** What changes is the claim, the related-work framing, and the removal of a fallback position that was never defensible.

**v2.0 → v2.1.** v2.0 made an explicit symbolic hypothesis set the general measurement apparatus. That commitment does not survive contact with environments whose mechanics differ in kind rather than degree: the candidate space cannot be enumerated, so system behaviour collapses onto the proposal mechanism rather than the refutation mechanism, and disagreement becomes incomputable for actions parameterised over large domains. v2.1 replaces it with a **prediction probe** — elicit a prediction before each interaction, compare against outcome — which measures the same quantity with no representational commitments, and approximates disagreement by **sampling dispersion** rather than enumeration. Symbolic hypotheses are retained as a secondary condition where the rule vocabulary is genuinely small, and reported against the sampled proxy. No hypothesis is lost; the apparatus is lighter and its assumptions weaker.

## 11. Key references

- Chollet, F. *On the Measure of Intelligence* (2019). [arXiv:1911.01547](https://arxiv.org/abs/1911.01547) — the efficiency-as-intelligence argument these benchmarks operationalise.
- *Human-Level Reinforcement Learning through Theory-Based Modeling, Exploration, and Planning* (2021). [arXiv:2107.12544](https://arxiv.org/abs/2107.12544) — theory-based agents in interactive environments; the work from Tenenbaum's lab that scoring frameworks in this area cite as their inspiration, and the closest existing account to the architecture in §3.1.
- [ARC-AGI-3 technical report](https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf) and [benchmark documentation](https://docs.arcprize.org/) — the interactive reasoning benchmark used as testbed, including scoring methodology and human-baseline protocol.
- Chroma, *Context Rot: How Increasing Input Tokens Impacts LLM Performance*. [trychroma.com/research/context-rot](https://www.trychroma.com/research/context-rot) — why accumulated interaction history degrades rather than improves long-horizon agent performance.
