> **SUPERSEDED 2026-08-19** — this document belongs to the retired disagreement-exploration
> plan (everything before git tag `v1-disagreement-retired`). Kept as history. The current
> plan is [`PRD-v2_world-model-in-weights.md`](PRD-v2_world-model-in-weights.md).

# PRD — `arc-action-economy`
## Treating actions as the scarce resource in ARC-AGI-3

**Version:** 3.4 · **Date:** 2026-08 · **Owner:** raoulbia
**Status:** Gates 0+1 complete; harness live, pilot run · **Target:** ARC Prize 2026 Paper Track, 2026-11-09
**Supersedes:** v3.3 (claimed paired probes require a resident ladder — retracted in §5.1d), v3.2 (pre-pilot metric definitions — see §5.1c/§5.1d for the corrections measurement forced), v3.1 (claimed the architecture — see §3.4 field scan), v3.0 (symbolic-engine backbone, §5.2b), v2.0 (architecture-led), v1.0 (`arc-context-broker`, retained as the fallback track in §6).

---

## 0. The research question

> **At what base-model capability does information-gain exploration stop paying — and why?**

**Mechanism under test:** the value of an experiment is proportional to the disagreement it can resolve. Stronger models propose better-concentrated hypothesis sets from fewer observations, leaving less residual disagreement for information-gain selection to exploit. If this holds, returns to exploration policy track the **dispersion of the agent's own sampled predictions** (v2.1+ apparatus; "hypothesis-set entropy" was the v2.0 formulation), and the crossover becomes **predictable** rather than merely observable.

**Why this framing.** There is a standing disagreement in this field about whether efficiency comes from base-model quality or from agent scaffolding — the Milestone 1 winner argues the former explicitly (§3.3). Framed as a binary, it yields a muddy verdict; framed as a two-factor sweep over capability × exploration policy, it yields a curve, a mechanism, and actionable guidance: *above capability X, sophisticated exploration is not worth its cost; below it, it is the highest-leverage component you can build.*

Everything below serves this question. The architecture (§5) is the **instrument** that makes it measurable, not the contribution. The full academic framing is in `research-question_discovery-vs-execution.md`.

> **Contribution claim (v3.2, post-field-scan).** The contribution is the **measurement, not the architecture**. World models, model-based planning and uncertainty-guided exploration in this benchmark are all now occupied territory (§3.4). What is not occupied: a **controlled two-factor sweep** holding the harness fixed across a capability ladder, a **tested mechanism** for where exploration returns vanish, a **discovery/execution decomposition** against measured human baselines, and **variance discipline** in a field where single-run results are demonstrably noise. Claim those four. Claim nothing about inventing the agent.

---

## 1. Summary

ARC-AGI-3 scores agents on `min(human_actions / agent_actions, 1.0)` **squared**. Almost every published solution treats *reasoning* as the expensive resource and actions as free. **The scoring function says the opposite.**

This project derives its approach from the metric rather than from the field: build an agent that **learns a simulator of the game from the fewest possible real actions, does all hypothesis-testing and planning inside that simulator where actions cost nothing, and spends real actions only on execution or on resolving genuine uncertainty** — with each exploratory action chosen to maximise expected information gain.

Two tracks run on one harness:

- **Track 1 (primary)** — the action-economy agent. High novelty, high risk.
- **Track 2 (floor)** — memory-structure and representation ablations, guaranteed to yield a publishable result. Runs on the same instrumentation.

**Rationale for two tracks:** the objective is original, defensible work published by Nov 9. Track 1 is where the novelty is; Track 2 guarantees the deadline is met regardless of whether Track 1 converges.

---

## 2. The argument from the scoring function

```
per-level score  = min(human_actions / agent_actions, 1.0) ** 2
per-game score   = weighted average of level scores (weighted by level index, 1-indexed)
total score      = average of per-game scores          → 0–100%
```

Work through what squaring does to an action budget, given human baselines are efficient:

| Agent actions vs human | Score |
|---|---|
| 1× | 1.00 |
| 1.5× | 0.44 |
| 2× | 0.25 |
| 3× | 0.11 |
| 10× | 0.01 |

**The agent has roughly 1–2× a human's action count before its score collapses.** A competitor reported solving ~15 public levels and scoring **0.00** — inefficiency is indistinguishable from failure. Meanwhile the Milestone 1 preview field routinely spent 100,000–275,000 actions.

This yields the project's thesis:

> Real actions are currency. An agent cannot afford to *learn* by acting. It must extract the maximum information from each action it does spend, and do all of its trial-and-error somewhere free.

That "somewhere free" is a learned simulator. This is the contribution.

---

## 3. Background

### 3.1 Environment mechanics (verified)

- Agent receives **frames**: JSON with game state and metadata.
- Each frame contains a **grid**, max **64×64**, integer values **0–15**, origin `(0,0)` top-left.
- State ∈ {`NOT_FINISHED`, `WIN`, `GAME_OVER`}. Games contain multiple levels of increasing difficulty.
- Actions: `RESET`, `ACTION1`–`ACTION5` (simple), **`ACTION6` (requires `(x, y)`)**, `ACTION7`. Each game defines which are valid and what they do — the agent must discover this.
- **The environment emits no images.** Any visual representation is rendered by the agent from the integer grid.
- Agent interface: `is_done(frames, latest_frame)`, `choose_action(frames, latest_frame)`; a `Swarm` runs games in parallel.

### 3.2 Submission constraints

| Constraint | Value |
|---|---|
| Type | Kaggle Notebooks only |
| Runtime | **≤ 9 hours** |
| Internet | **Disabled** — no API models |
| Pretrained models | Allowed if freely and publicly available |
| Eval set | **110 private games**, half public LB / half private LB |
| Submissions | **1 per day**, 2 selected as final |
| Team | ≤ 8 |
| Hardware | `g4-standard-48` — **NVIDIA RTX PRO 6000 Blackwell, 96 GB GDDR7**, 48 vCPU, 180 GB RAM. ARC-AGI-3 only; internet must be disabled. |
| Licensing | Open system, model **and weights** per the OSI Open Source AI definition; CC-BY 4.0 |

**≤9 hours for 110 games is ~5 minutes per game.** This constrains Track 1 as much as the action budget does: the simulator must be cheap to learn and cheap to roll out.

### 3.3 Prior art — Milestone 1 (June 30, $37.5K)

| | Approach | Memory | Representation |
|---|---|---|---|
| **1st — Tufa Labs, "The Duck"** | Game state → Python variables via a **REPL** loop | **FIFO eviction** | Rendered image + ASCII grid + segmentation tool, switching per situation |
| **2nd — Reki** | Vision-LLM-as-policy → JSON with change description, plan, next 1–4 actions; numpy click heuristics | Reflection memory every ~10 steps; **"dead-signature"** rule | Rendered images → **Gemma-4-31B served locally** |
| **3rd — "forge"** | As Reki, in a profile-driven framework with candidate generator + arbiter | Reflection memory | Rendered images → **Gemma-4-31B served locally** |

**What this tells us:**

1. **Local model serving is the prevailing winning pattern** — 2nd and 3rd both serve Gemma-4-31B on competition hardware. Local inference is not a contrarian bet.
2. **All three are per-step reactive policies** — none learns a transition model, plans in simulation, or selects actions by information value. **This was previously read as a structural gap. The field scan (§3.4) shows it is not: the Milestone 1 top three are simply not where that work is happening.**
3. **1st place claims the harness barely matters** — gains came from "multimodality and better base models, not hand-built tools." 3rd place's best run disabled its own machinery. This is the strongest argument against Track 2, and a reason to lead with Track 1.
4. Live leaderboard scores are **~0.3–0.9%**. The field is early; there is unexplored ground.

**Caveat:** these are the top-three summaries, not the whole field. 2,362 teams have entered. "Not in the Milestone 1 write-ups" is not "nobody is doing it" — see §7 Gate 0.

---

## 3.4 Field scan (Gate 0) — what is already occupied

Completed 2026-08. **Outcome: the architecture is not novel; the measurement is.** Recorded in full because it changes the paper's claim and must not be forgotten.

| Work | What it does | Bearing |
|---|---|---|
| **OPINE-World** (arXiv, July 2026) | LLM-synthesised **programmatic world models**, model-based planning, uncertainty-guided exploration. **78.4%, 20/25 public games.** Runs Claude via API — **competition-ineligible offline**, but it owns this architecture in the literature. | Kills any claim to the symbolic world-model architecture. **Also supplies the strongest citable motivation available** — its own limitations section defers a same-model study to future work, which is precisely this project. |
| **Redpill** (Kaggle notebook, in-competition) | Online-trained **JEPA latent dynamics**, beam-search planning in latent space, **dual-predictor disagreement as the exploration signal** — the Plan2Explore recipe. Competition-legal. No reported score; code is public. | Kills any claim to *using* disagreement as an exploration signal. H2 must narrow accordingly (below). |
| **AERA** (arXiv) | Reports that exploration is **necessary for a 0.5B model and optional for a 1.5B model.** | **The seed of H1 is already in print.** Two data points, tiny models, no mechanism — but the qualitative claim exists and must be cited, not rediscovered. |

**Two numbers worth carrying forward.**

- **OPINE-World's 78.4% on public games sits against a leaderboard under 1%.** That gap is either overfitting to the 25 development games or a frontier API model doing work no offline model can do. Both readings are evidence *for* the capability thesis, and the discrepancy is worth addressing directly in the paper.
- **The Duck reports 1.60 ± 0.45 across 20 runs of an identical submission** — a ~28% coefficient of variation. **Most single-run comparisons published in this competition are indistinguishable from noise.** This makes the ≥3-repeats discipline (§6) a substantive contribution rather than good hygiene, and it should be stated as one.

**What survives as novel, precisely stated:**

1. **The controlled two-factor sweep** — ~5-rung capability ladder × exploration policy, one harness, everything else held fixed. Not done by anyone; explicitly deferred by OPINE-World.
2. **The mechanism (H2), now the headline** — not *that* disagreement can guide exploration (Redpill does that), but that **its magnitude predicts where exploration returns vanish**. This converts AERA's two-point observation into a tested, transferable relationship.
3. **The discovery/execution decomposition (H3)** against measured human baselines. Nobody does it.
4. **Variance discipline**, justified by the Duck's own numbers.

**Citations require verification.** These were surfaced by scan and have not been independently confirmed here. Exact references, versions and reported figures must be checked before the writeup — a miscited neighbour is worse than an unfound one.

---

## 4. Goals and non-goals

### Goals

- **G1.** Demonstrate that an agent which learns a transition model and plans within it achieves better action efficiency than per-step reactive policies at matched wall-clock.
- **G2.** Quantify the action cost of *learning* a game's rules, and show information-gain action selection reduces it.
- **G3.** Produce a valid, non-trivial ARC-AGI-3 leaderboard submission.
- **G4.** Submit a Paper Track writeup by **Nov 9** that scores on all six rubric criteria — including Novelty, which Track 1 exists to secure.
- **G5.** Release `arc-action-economy` as an open, reusable harness.

### Non-goals

- Winning the ARC-AGI-3 leaderboard. 2,362 teams; the $700K bonus needs a 100% score.
- Beating state of the art. A well-measured negative result satisfies G1–G5.
- Training foundation models. Open-weights models are used off the shelf; the *simulator* is learned online, per game.
- A general-purpose agent framework. The deliverable is a measurement rig plus an agent, not a platform.

### Success criteria

**Minimum:** Track 2 complete (dose curves, both ablations, held-out games, variance, exact competition metric); one accepted AGI-3 submission with non-zero score; paper *submitted* by Nov 9 with all attachments.

**Target:** Track 1 produces a measured comparison of action-economy vs reactive baseline, with simulator accuracy and real:simulated action ratios; per-action budget validated against the 9-hour / 110-game envelope.

**Stretch:** paper ≥4.5/5 (bonus pool); leaderboard score competitive with the Milestone 1 range.

---

## 5. Track 1 — the action-economy agent (primary)

### 5.1 Hypotheses

| | Statement |
|---|---|
| **H1 — Capability-dependent returns** | The benefit of information-gain exploration declines monotonically with proposer capability, steeply enough to identify a regime where it ceases to be worth its cost. **The headline result — but note AERA has already published two points consistent with it (§3.4).** The contribution is the controlled sweep, the resolution, and the mechanism, not the qualitative claim. |
| **H2 — Predictive dispersion predicts the returns** | **Not** that disagreement can guide exploration — Redpill already does that (§3.4). The claim is that **the magnitude of prediction dispersion predicts where exploration returns vanish**, making the crossover predictable rather than merely observable. **The load-bearing hypothesis** — H1 without H2 is a curve, and AERA already has two points on it; H1 with H2 is an explanation that transfers beyond the ladder. |
| **H3 — Discovery dominates the human gap** | Decomposed, the agent-to-human ratio is far larger for discovery cost than execution cost. The gap is epistemic, not a control failure. |
| **H4 — Simulation substitutes for action** *(optional arm only)* | At matched wall-clock, an agent that learns an explicit transition model and plans inside it achieves higher action efficiency than a per-step reactive policy. **Demoted in v3.1** — testable only on the simplest games, where a symbolic rule vocabulary is small enough to be viable. See §5.2b. |
| **H5 — Priors transfer** | Shared core priors (objectness, movement, collision, counting, symmetry, causality) mean discovery cost falls with games previously seen; execution cost does not. Measurable as score vs game order. |
| **H0 — Null** | Returns to exploration policy are flat across the ladder, or noise dominates at every rung. Alternatively, the simulator may be infeasible to learn within ~5 min/game. **Both are legitimate publishable outcomes** and the design must detect them. |

### 5.1b Design — the two-factor sweep

**Capability ladder** (~5 rungs, ordered *post hoc* by measured predictive accuracy per interaction, not assumed a priori):

| Rung | Proposer |
|---|---|
| 0 | Non-LLM heuristic hypothesis generator (control) |
| 1 | Small model, ~4B class (e.g. Qwen3-4B-Instruct) |
| 2 | Mid, ~30B sparse (Nemotron 3.5 Lightning 30B-A3B) |
| 3 | Mid, ~31B dense (Gemma-4-31B) |
| 4 | Large, ~80B sparse (Qwen3-Coder-Next 80B-A3B) |

**Exploration policy:** expected-information-gain selection vs heuristic/random, identical in all other respects.

**Capability must be measured endogenously.** Parameter count is a poor proxy across architectures — an 80B MoE with 3B active is not comparable to a 31B dense model on any relevant axis — and external benchmark scores import an unrelated task distribution. Use **next-frame prediction accuracy achieved per interaction spent**: how quickly a model becomes able to predict its environment. Intrinsic to the task, needs no external benchmark, instrumented by the prediction probe (§5.2b), and available on every rung including the non-LLM control.

**Mechanism instrumentation:** log **sample disagreement** (variance across K sampled predictions) at every decision point. This stands in for hypothesis-set entropy and is what tests H2. **Use excess dispersion, not raw** — see §5.1c.

### 5.1c Design corrections from the pilot (v3.3, harness-derived)

Three corrections forced by measured data rather than argument. Each is recorded with the finding that produced it (`docs/findings.md`).

**(a) Fidelity must be measured on policy-independent steps (F1).** Scoring prediction accuracy on the actions a policy *chose* is biased by construction: an information-gain policy deliberately executes the actions whose outcomes it predicts worst, so its measured fidelity is depressed relative to a random policy on the same model. **Interleave probe steps** — every Nth step, every arm executes an identically-seeded random action, and *only those steps* feed the fidelity trace. §5.3's "prediction accuracy per interaction" means **probe-step accuracy**.

**(b) Fidelity must be reported against the base rate (F3).** Boards change on ~80% of transitions in the pilot game, so a model that always answers "it will change" scores ~0.8 while knowing nothing. Report **lift over the trivial majority-class predictor**, balanced accuracy, and MCC — never bare accuracy. This is not pedantry: the pilot's 12B rung scored 0.31 raw, which looks like weak-but-positive knowledge and is in fact **MCC −0.26, anti-correlated with reality**. A rung below the trivial baseline is a legitimate ladder datum; a rung *reported* as 0.31 accuracy is a fabrication.

**(c) Dispersion must be measured above a per-rung noise floor (F4).** Observed K-sample disagreement conflates epistemic scatter (the H2 signal) with sampling noise present even when the model's belief is settled — and the floor differs per rung for architectural reasons unrelated to task understanding.

> observed dispersion = per-rung noise floor + **excess dispersion** (the H2 variable)

The floor is **not** to be corrected away wholesale: lower dispersion at higher capability *is* the mechanism. Measure it two ways — in-episode, on transitions the agent has executed repeatedly with consistent outcomes ("mastered"); and via a pre-sweep **calibration battery** of trivially predictable prediction prompts run K× per rung. The battery doubles as a per-rung sanity check, and combined with probe scoring makes *confidently wrong* (low dispersion, low accuracy) a detectable category rather than silent contamination.

### 5.1d Paired probes, and what the hardware is actually for

The probe-step fix (a) removes selection bias *within* an arm but not the **state-distribution confound across conditions**: after the first differing action, each arm and each rung visits different states, so their fidelity curves are not measured on comparable ground. This is R12 wearing a different hat, and it is the residual caveat on every cross-rung comparison.

**Paired probes resolve it — by identical inputs, not by simultaneous residency.**
Record one seeded episode *with no model at all*, capturing the frame, candidate set and observed outcome at each probe point. Then replay those exact probe points against each rung in turn. Every rung answers the same question about the same frame and is scored against the same outcome, so the capability axis is measured on an identical state distribution and the cross-rung confound largely vanishes.

> **Retraction (v3.4).** v3.3 claimed this measurement requires the whole ladder resident (~90–110 GB) and therefore 128 GB of unified memory, and presented that as the honest hardware justification. **That is wrong.** Correctness requires identical *inputs*, which record-then-replay delivers with one model resident at a time; simultaneous residency buys only wall-clock. The claim was falsified in practice too: a third concurrent server computed *"Available KV cache memory: −6.18 GiB"*, because vLLM's `--gpu-memory-utilization` is a ceiling on **total device usage** including other processes, not a private budget.
>
> **The honest hardware story is therefore the plain one:** unmetered local inference makes variance discipline (≥3 repeats, §6) and a multi-rung sweep affordable, and 128 GB comfortably holds a large rung alongside other work. That is economics and convenience, not necessity — a rented accelerator could run this measurement. Do not re-inflate this claim; it has been made and withdrawn once.

**Scope limit, stated plainly:** paired probes cover the *fidelity/capability* axis only. The policy arms still need separate episodes per arm per rung, because a policy that steers the episode necessarily changes the states visited. Those remain ordinary sweeps whose only requirement is unmetered compute.

**Cost:** ~5 rungs × 2 policies × environments × repeats — roughly double the single-agent design. Local and parallel, so within envelope, but it makes Gate 1 (offline evaluation) even more load-bearing.

**Resolution caveat:** five rungs may show a monotone decline without resolving a sharp crossover. Scale the claim to what the ladder supports; do not promise a knee in advance.

### 5.2 Architecture

```
                    ┌──────────────────────────────┐
   frames ─────────▶│  Perception encoder          │ image | ascii | both | split
                    └──────────────┬───────────────┘
                                   ▼
                    ┌──────────────────────────────┐
                    │  Hypothesis set              │  N candidate transition models
                    │  f(grid, action) → grid'     │  consistent with observations
                    └──────┬───────────────┬───────┘
                           │               │
              disagreement │               │ consensus
                           ▼               ▼
        ┌──────────────────────┐   ┌──────────────────────┐
        │ Info-gain selector   │   │ Planner (in-sim)     │
        │ pick the real action │   │ rollouts are FREE    │
        │ that best splits the │   │ search for a goal    │
        │ hypothesis set       │   │ path, then execute   │
        └──────────┬───────────┘   └──────────┬───────────┘
                   └─────────┬────────────────┘
                             ▼  real action (expensive)
                    ┌──────────────────────────────┐
                    │  Budget accountant           │ real vs simulated actions,
                    └──────────────┬───────────────┘ tokens, GPU-s, wall-clock
                                   ▼
                    ┌──────────────────────────────┐
                    │  Sweep runner + exact scorer │
                    └──────────────────────────────┘
```

**Components:**

| Component | Requirement |
|---|---|
| **Reflection agent (base)** | Milestone-1-style: structured running memory of observed mechanics, refreshed periodically. Forked from Reki's open-sourced solution rather than rebuilt. |
| **Prediction probe** | Before each action, elicit a next-frame prediction and a stated goal; compare against the observed result; log accuracy. **This is the belief state, and the instrument that makes discovery cost measurable.** No program synthesis. |
| **Sample-disagreement selector** | Samples K predictions per candidate action; measures disagreement among them as a proxy for hypothesis-set entropy; acts where the model is least certain of its own prediction. Handles `ACTION6` by sampling candidate coordinates rather than enumerating them. |
| **Symbolic hypothesis arm** *(optional)* | Explicit candidate rule programs with exact refutation, on simplest games only. A secondary result about where formal methods remain viable — **not the backbone**. See §5.2b. |
| **Info-gain selector** | Picks the real action maximising expected disambiguation — in practice, where candidate models disagree most about the next frame. Classic optimal experiment design. |
| **Planner** | Once the hypothesis set is sufficiently concentrated, searches for a goal path *inside* the simulator. Rollouts cost no real actions. |
| **Perception encoder** | Pluggable — shared with Track 2. |
| **Budget accountant** | Real actions, simulated actions, tokens, GPU-seconds, wall-clock. The **real:simulated ratio is a headline metric.** |
| **Scorer** | Exact reimplementation of the competition metric, verified against a known submission score. |

### 5.2b Design detail — the belief probe, and why *not* a full symbolic hypothesis engine

> **Revision note (v3.1).** Earlier versions of this PRD made a formal symbolic hypothesis set the backbone of the agent. That design does not survive contact with 110 unseen games. It is demoted here to an optional arm, and replaced by a much lighter apparatus that preserves every research claim. The reasoning is recorded below because the rejected design is seductive and will otherwise be re-proposed.

> **Correction (v3.2).** The argument below was originally stated as a general claim that symbolic world models fail at this benchmark's scale. **OPINE-World's 78.4% on public games (§3.4) shows that is too strong.** The argument survives only in its narrow form: symbolic hypothesis engines are impractical *for this project's specific envelope* — offline, a locally-served model, ~5 minutes per game, solo, eleven weeks. With a frontier API model and no time limit, the approach evidently works. Read every point below as scoped to that envelope, not as a claim about the method.

#### Why the full symbolic engine fails *in this envelope*

1. **The hypothesis space is not enumerable.** Games differ in kind, not degree — the preview alone contained an avatar-movement game, a non-agentic pattern-matching game, and an "orchestration" game about adjusting object volumes to target levels. No single rule vocabulary spans that. The LLM must therefore *generate* the space, which collapses system performance back onto proposal quality; if the correct rule is never proposed, refutation empties the set and the agent is stuck.
2. **Set exhaustion is the common case, not the edge case.** Recovery means re-proposing with more observations, which puts the LLM back in the loop constantly and destroys the "called rarely" property that made the ~5-minutes-per-game budget viable.
3. **`ACTION6` breaks the formalism.** It takes `(x, y)` coordinates — over 4,000 distinct actions on a 64×64 grid. "Enumerate candidates and find where they disagree" is tractable over seven buttons and absurd over four thousand.
4. **The empirical evidence points the other way.** All three Milestone 1 winners used per-step LLM policies. Program synthesis has been attempted on ARC for years with mixed results. Building a synthesis-and-refutation engine that generalises across 110 unseen games, solo, in eleven weeks, is not a realistic plan.

#### What the research question actually requires

Not a symbolic engine — an **inspectable belief state**. That is a far weaker requirement, and it can be obtained cheaply on top of an agent design that already works.

**The prediction probe.** Before each action, ask the model to predict the next frame. Compare against the observed result. Log it.

- This yields **model fidelity as a function of interactions spent** — precisely the quantity against which discovery cost is defined.
- It requires no program synthesis anywhere.
- It bolts onto a reflection-memory agent of the kind that already places well, so the project inherits a working baseline instead of building one.

**Sample-disagreement as an information-gain proxy.** For each candidate action, sample K predictions from the model and measure disagreement among them. That variance is a usable proxy for hypothesis-set entropy: act where the model is least certain of its own prediction.

- Preserves **H2's mechanism claim** without ever materialising a formal hypothesis set.
- Tractable over `ACTION6`'s large action space by sampling candidate coordinates rather than enumerating them.
- Cost is K forward passes per decision point, which is budgetable and measurable.

#### The corrected architecture

> Milestone-1-style reflection agent · **+ next-frame prediction probe** · **+ sample-disagreement action selection** · run across the capability ladder.

**Symbolic hypothesis sets are retained as an optional arm** on the simplest games only, where the rule vocabulary genuinely is small. If they work there, they are a strong secondary result about where formal methods remain viable. They are not the backbone.

**The goal is unknown too.** The agent must form beliefs about *what it is trying to achieve* as well as *how the world works*. Under the probe design this is handled by asking for a stated goal alongside the frame prediction, and scoring it against level completion.

**Alignment with the benchmark's foundations.** ARC's scoring methodology cites [*Human-Level Reinforcement Learning through Theory-Based Modeling, Exploration, and Planning*](https://arxiv.org/abs/2107.12544) as the inspiration for the efficiency framework — the benchmark was designed around agents that model, explore and plan. The probe design keeps that alignment: it measures whether an agent is building a predictive model of its environment, without asserting that the model must be symbolic. This remains the strongest argument for the *Theory* criterion.

**What this costs the science: nothing.** The crossover question (H1), the dispersion mechanism (H2), the discovery/execution decomposition (H3) and priors transfer (H5) all survive intact. Only **H4** — simulation substituting for action — is weakened, since there is no longer a rollout-capable simulator to plan inside. H4 is accordingly demoted to the optional symbolic arm.

### 5.2c Model selection

In this architecture the LLM is a **hypothesis generator emitting code**, not a per-step policy. That changes the requirements: it is called far less often (so a larger, slower model per call is affordable), and what matters is **code generation and reliable structured output**, not per-frame vision.

**Hardware, verified.** Kaggle's `g4-standard-48` is an **NVIDIA RTX PRO 6000 Blackwell: 96 GB GDDR7, 48 vCPUs, 180 GB system RAM.** Same Blackwell generation as the Spark's GB10, so NVFP4 quantisation and vLLM / TensorRT-LLM work ports across. Note the asymmetry: the Spark's 128 GB is **unified** and shared with the system, while the Kaggle box's 96 GB is **dedicated VRAM**. Practically, **anything that fits and runs on the Spark will fit on Kaggle** — the safe direction for that constraint to point.

| Model | Case for | Case against |
|---|---|---|
| **Qwen3-Coder-Next (80B-A3B)** — *ladder rung 4, and submission candidate* | MoE, ~3B active → fast despite size; strong code generation, which is the actual job. ~40 GB at NVFP4, comfortable within 96 GB. | Licence and real footprint **unverified**. All 80B must be resident despite 3B active. |
| **Gemma-4-31B** — *rung 3, and perception module* | Served locally by **both** the 2nd and 3rd place Milestone 1 solutions — proven to fit this envelope and work. Vision-capable, so it doubles as perception if the representation ablation favours images. | Generalist, not a code specialist. |
| **Nemotron 3.5 Lightning 30B-A3B NVFP4 + DSpark** — *rung 2* | Very fast on the Spark (~422 tok/s at 8 concurrent streams), 1M context, small footprint, OpenMDW-1.1. | **Text-only** — as a submission model, viable only if the representation ablation favours ASCII. |
| **Qwen3-4B-Instruct-2507** — *rung 1* | Cheap, fast; anchors the low end of the ladder where info-gain should pay most. | Not a submission candidate. |

**Note the dual role.** Under the v3.0 framing these models are not competitors for a single slot — **they are the capability ladder** (§5.1b). The bake-off selects the *submission* model; the full set is retained as the independent variable. This is a strict improvement: work that would have been throwaway model selection becomes the experiment's primary axis.

**Decision procedure (Week 2):** run all candidates on the same held-out games, judged on **predictive accuracy per interaction spent** — the metric that matters for this architecture, and simultaneously the capability axis for H1. General benchmark scores are not used.

**Unverified, and week-1 checks:** (a) Qwen3-Coder-Next's licence against the OSI open-weights prize requirement; (b) its real memory footprint under NVFP4 with a working KV cache; (c) which model Tufa's Duck used — the host summary credits "better base models" without naming one, and this is worth establishing from their notebook.

### 5.3 Metrics

**Primary:** the competition metric, computed exactly.

**Track 1 specific:**
- **Marginal benefit of info-gain** = discovery cost (heuristic) − discovery cost (info-gain), **per rung**. This is the headline curve (H1).
- **Excess sample disagreement** per decision point — the mechanism variable (H2). Raw K-sample dispersion **minus the per-rung noise floor** (§5.1c(c)); reporting raw dispersion across rungs conflates confusion with each model's baseline output entropy.
- **Prediction accuracy** per interaction — the belief-state signal; discovery cost is defined against its crossing of a threshold. Measured **on probe steps only** (§5.1c(a)) and reported as **lift over the trivial majority-class predictor**, with balanced accuracy and MCC (§5.1c(b)). Bare accuracy is not a reportable number in this project.
- **Capability axis:** probe-step prediction fidelity achieved per interaction spent, measured on **paired probes** where available (§5.1d). (Rule-survival rate is only available in the optional symbolic arm; the probe-based measure is the general one and applies to every rung.)
- **Discovery cost vs execution cost**, separately, against human baselines (H3).
- **Actions-to-model-convergence** — real actions before the simulator predicts held-out transitions above threshold.
- **Threshold sensitivity** — the decomposition must be shown robust to the convergence threshold, or the dependence reported honestly.
- **Simulator fidelity** — next-frame prediction accuracy on held-out transitions.
- **Real : simulated action ratio** (H4).
- **Score vs game order** (H5).
- Wasted-exploration ratio; GPU-seconds per real action; projected 9-hour envelope.

### 5.4 Key design risk

The simulator must be learnable from **very few observations** and cheap to roll out within ~5 minutes per game. If it needs hundreds of real actions to converge, the action budget is spent before planning begins and H1 fails on its own terms. **Establish the convergence cost early (§7, Week 2) — it is the go/no-go signal for Track 1.**

---

## 6. Track 2 — ablation floor (fallback, runs in parallel)

Retained from PRD v1.0. Guarantees a publishable result and produces the reactive baseline Track 1 measures against.

**Ablation 1 — memory structure**, at matched token budget, budgets {1K, 2K, 4K, 8K, 16K}:

| Arm | Description |
|---|---|
| A1-FIFO | Drop oldest messages (Tufa) |
| A1-REFLECT | Unstructured summary every ~10 steps (Reki) |
| A1-BRIEF | Structured: mechanics · confirmed hypotheses · **refuted hypotheses** · goal · affordances |
| A1-BRIEF−R | As above, refutation removed (isolates the refutation contribution) |

**Ablation 2 — state representation:**

| Arm | Description |
|---|---|
| A2-IMAGE | Rendered image → vision model |
| A2-ASCII | Raw integer grid as text → text model |
| A2-BOTH | Both, model selects (Tufa) |
| A2-SPLIT | Image for perception, ASCII for `ACTION6` coordinates |

**Controls (both tracks):** fork **Reki's Milestone 1 notebook** as the reactive baseline — open-sourced by rule, already scores, and makes comparisons verifiable by judges. **Hold out 5 of the 25 public games.** **Minimum 3 repeats per cell** — an identical notebook scored 0.86 and 0.00 on two runs due to an infra/timeout failure; single-run results are meaningless.

**Prior-art honesty:** Reki's dead-signature rule is a narrow hand-coded form of refutation tracking. Track 2's novelty is generalising it and measuring the dose–response, not inventing it. Judges have read these solutions.

---

## 7. Plan

### Gate 0 — field scan (Week 1, blocking, ~2 days)

Before committing to Track 1, establish that it isn't already the third implementation of the same idea.

- Search competition notebooks and forum for: world models, transition/dynamics models, planning, model-based RL, information gain, active learning, cross-game transfer.
- Read the Milestone 1 notebooks in full, not just the host summaries.
- **Exit criteria:** if Track 1 is already well-explored, demote it and promote Track 2 to primary. If it's open, proceed.

### Gate 1 — offline evaluation (Week 1, blocking)

**The project's critical dependency.** Everything assumes thousands of local episodes.

- Install `arc-agi`, clone `ARC-AGI-3-Agents`, pull the 25 public games from `environment_files/`.
- Stand up **fully offline local evaluation**. Start from the community "ARC3 Offline Agent Evaluation and Recording Viewer" thread; check whether ARC's official offline engine shipped.
- Verify the scorer reproduces the competition metric exactly.
- **If offline evaluation is unachievable, stop and re-plan.** Rate-capped hosted evaluation kills both tracks.

### Week 1–2 — baseline and instrumentation

- Fork Reki's notebook; reproduce its score locally. This is the reactive baseline.
- **Representation decision** (Track 2 Ablation 2, run early because it selects the model): four arms on held-out games; pick on measured score. Vision-capable is the likely answer — Gemma-4-31B is the evidenced choice. **Verify licence against the open-weights prize requirement before building on it.**
- Serve the chosen model via vLLM on the Spark. Record achievable context and sustained tok/s at 8 concurrent streams **with a real KV cache**.
- Stand up the budget accountant.
- **Make one AGI-3 submission as soon as anything runs** — validate the pipeline; don't wait for a good agent.

### Week 2–4 — Track 1 feasibility

- Implement the hypothesis set and simulator over the simplest game first.
- **Measure actions-to-model-convergence. This is the go/no-go.** If convergence costs more actions than a human takes to finish the level, H1 fails and Track 1 is descoped to a negative result.
- Implement info-gain selection; compare against heuristic exploration (H2).

### Sept — both tracks

- Track 1: planner in simulation; full comparison against the reactive baseline; H3 cross-game transfer.
- Track 2: run both ablation sweeps with repeats.
- **Sept 30:** publish the notebook publicly. Milestone 2 is a forcing function, not a prize expectation.

### Oct–Nov — endgame

- **Oct 26 — entry and team-merger deadline for both AGI-3 and the Paper Track. Unrecoverable if missed.**
- **Nov 2** — final AGI-3 submission.
- **Nov 9** — Paper Track writeup. 1,500 words max; media gallery with **required cover image**; attached public notebook. **Submit, don't leave as a draft.**

---

## 8. Deliverables

| # | Deliverable | Due |
|---|---|---|
| D0 | Field-scan memo (Gate 0 outcome) | Week 1 |
| D1 | Offline evaluation loop reproducing the competition metric | Week 1 |
| D2 | Reki baseline reproduced locally | Week 1–2 |
| D3 | Representation decision, with evidence | Week 2 |
| D4 | First AGI-3 submission | Week 2 |
| D5 | Track 1 feasibility verdict (actions-to-convergence) | Week 4 |
| D6 | Track 1 results — action-economy vs reactive | Sept |
| D7 | Track 2 results — both ablations, with variance | Sept |
| D8 | Public notebook | Sept 30 |
| D9 | Final AGI-3 submission | Nov 2 |
| D10 | Paper Track writeup + attachments | **Nov 9** |
| D11 | `arc-action-economy` public repo | Nov 9 |

---

## 9. Risks

| # | Risk | Severity | Mitigation |
|---|---|---|---|
| **R1** | Offline evaluation unachievable; only rate-capped hosted API available | **Critical — kills both tracks** | Gate 1, Week 1, before any other work. If unachievable, stop and re-plan. |
| **R2** | Prediction accuracy never crosses a usable threshold within the action budget — no measurable discovery/execution boundary | **Critical for Track 1** | Explicit go/no-go at Week 4. Much lower risk under v3.1 than under the symbolic design, since the probe measures a continuous quantity rather than requiring a hypothesis set to converge. Track 2 guarantees the deadline is met regardless. |
| R3 | K-sample disagreement costs too much inference within 5 min/game | High | Budget accountant from Week 2. K is a swept parameter — reduce it, or apply sampling only at decision points flagged as uncertain, before reducing repeats. |
| **R14** | **Reversion to the symbolic design.** It is intellectually attractive and was the backbone until v3.1 | Medium | §5.2b records why it fails at 110-game scale. It stays an optional arm on simplest games only. Do not re-promote it without new evidence. |
| R4 | Track 1 already well-explored by other teams | Medium | Gate 0 before committing. |
| R5 | Run-to-run variance swamps effects | High | ≥3 repeats per cell; report variance as a first-class result. |
| R6 | Two tracks halve the focus | Medium | Shared harness; Track 2 is mostly config sweeps over components Track 1 needs anyway. Hard-cap Track 2 effort if Track 1 is live. |
| **R11** | **Ladder resolution insufficient** — 5 rungs show a trend but no locatable crossover | Medium | Scale the claim to the evidence; a monotone decline with a fitted dispersion relationship (H2) is publishable without a sharp knee. Do not promise a crossover in the abstract. |
| **R12** | **Ladder confounds** — rungs differ in training data and architecture, not just capability; and each rung/arm visits a different state distribution, so fidelity curves are not measured on comparable ground | Medium | Endogenous capability measurement mitigates the first part. The second is addressed directly by **paired probes** (§5.1d — every rung answers the same question about the same frame) and by the **per-rung noise floor** (§5.1c(c)), which separates baseline output entropy from epistemic dispersion. Order rungs empirically; treat any non-monotonicity as a finding rather than an error. |
| **R13** | **Sweep cost doubles** under the two-factor design | Medium | Local and parallel, so within envelope — but Gate 1 becomes even more load-bearing. Reduce environments before reducing repeats: variance is not optional. |
| R7 | Model licence incompatible with open-weights prize rules | High | Verify Week 1, before the model is load-bearing. |
| R8 | Overfitting to the 25 public games | Medium | 5 held out from the start; private set is 110 unseen games. |
| **R9** | Missing the Oct 26 entry deadline for the Paper Track | **Critical — unrecoverable** | Join this week; verify team membership matches the AGI-3 team. |
| R10 | Overclaiming novelty against known prior art | **Resolved by Gate 0** | The scan (§3.4) found OPINE-World, Redpill and AERA and the claim has been repositioned from architecture to measurement. Lead the related-work section with all three. Credit Reki's dead-signature rule explicitly. **The repositioned claim cannot be punctured by a citation, because the neighbours are already absorbed.** |
| **R15** | **Concurrent publication** — OPINE-World, Redpill or another team runs the same controlled sweep before November | Medium-High | Gate 0 removes the *already-done* risk but not the *done-concurrently* risk. Mitigate by publishing the notebook early (Sept 30) to establish precedence, and by leaning on the components hardest to replicate quickly: the human-baseline decomposition and the repeats discipline. Monitor the forum and arXiv monthly, not once. |
| **R16** | **Citations unverified** — §3.4 rests on a scan, not on confirmed references | Medium | Verify exact references, versions and reported figures before the writeup. A miscited neighbour is worse than an unfound one, and the judges have read this literature. |

---

## 10. Open questions

1. ~~Hypothesis-set representation.~~ **Resolved in §5.2b — symbolic rule programs, with an LLM as proposer and code as refuter.** Learned neural dynamics is rejected because its training data is real actions, which are the scarce resource. Remaining sub-question: how expressive the rule vocabulary needs to be, and whether it should be a fixed DSL or free-form Python.
2. **Convergence threshold.** What simulator accuracy is "good enough" to switch from exploring to planning? Likely tunable, and itself a publishable dose curve.
2b. **Hypothesis-set size (N).** How many candidates to maintain? Too few risks excluding the truth; too many makes the info-gain computation expensive. Sweepable.
3. **Leaderboard visibility.** The Kaggle MCP leaderboard endpoint returns `Unauthenticated` on both ARC competitions while every other endpoint works — a connector scope limitation, not a membership issue. Check standings manually.
4. ~~Vision model choice.~~ **Addressed in §5.2c** — Gemma-4-31B is the low-risk default (proven in this envelope by two Milestone 1 solutions, and vision-capable); Qwen3-Coder-Next is retained as a ladder rung and a submission candidate. Bake-off in Week 2, judged on predictive accuracy per interaction. Licences still to verify. **Note:** under v3.1 the model no longer needs to emit Python rule programs, which weakens the case for a code-specialist model as the primary choice.
5. **Does an official ARC offline engine exist yet?** They stated they were exploring one after the preview.
6. **Team size.** Up to 8 permitted; solo assumed. Collaborators must join before Oct 26.

---

## 11. Why this matters beyond the benchmark — and where it doesn't

An honest assessment of the work's significance, recorded so that neither the ambition nor the limits get lost between now and November.

### 11.1 The pattern this is an instance of

Scaffolding built to compensate for model limitations has a shelf life, and nobody can estimate it in advance.

Retrieval augmentation mattered enormously until context windows grew. Prompt engineering mattered enormously until instruction-following became reliable. Chain-of-thought scaffolding was absorbed into the models themselves. Each generation, some accumulation of careful engineering is eaten by the next release. Teams keep building it anyway, because the alternative — waiting — is also wrong, and there is no principled way to tell which case you are in.

**The crossover claim is the first predictive handle on that decision.** If the value of scaffolding is proportional to the model's own residual uncertainty, then the residual uncertainty is measurable *before* the scaffolding is built. That converts a guess into a measurement.

### 11.2 Where it applies

- **Build/don't-build decisions in agent engineering.** The same question governs retrieval layers, orchestration graphs, verification passes, retry logic, tool routers — anything built to compensate for model limitations rather than to add capability. Exploration policy is one instance; the reasoning transfers.
- **Cost.** Scaffolding costs engineering time to build, inference overhead to run, and maintenance to keep alive across model upgrades. Knowing where it stops paying is directly financial.
- **An immediately usable operational heuristic.** *Act where the model disagrees with itself across samples* is deployable in production agents today, independent of whether any of the research conclusions hold. Self-consistency as a controller rather than as a post-hoc filter.

### 11.3 The honest deflation

Three things to state plainly rather than let a reviewer state first.

1. **The mechanism is close to tautological in Bayesian terms.** The value of an experiment scaling with prior uncertainty is approximately the definition of an experiment. **The contribution is empirical, not conceptual** — the magnitude of the effect, and where the crossover actually falls with real models on a real task. It must be claimed as measurement. Anyone familiar with active learning or Bayesian experimental design will otherwise say so, correctly.
   **The field scan (§3.4) turned this from a caveat into the only defensible framing.** With OPINE-World holding the architecture, Redpill holding the disagreement signal, and AERA holding the qualitative capability claim, "we built a novel agent" is not available. That is a smaller loss than it appears: §11.3 already said the contribution was measurement. The scan removed the fallback, not the plan.
2. **The ARC-specific apparatus is instrumentation, not the finding.** The discovery/execution decomposition exists to get a clean read in a narrow, unusually well-controlled domain. It is a means, not a result.
3. **The mechanism may generalise; the crossover point will not.** A number obtained on grid puzzles with unknown mechanics does not transfer to code agents or customer-support agents. The paper must claim the *relationship* as potentially general and the *location* as domain-specific. Conflating the two is the single most likely way to overclaim.

### 11.4 Bearing on the rubric

§11.1–11.2 are the *Universality* and *Progress* argument, and should be made explicitly in the writeup — the work is about a recurring engineering problem, not about a puzzle benchmark. §11.3 is what keeps *Theory* and *Novelty* credible: a paper that states its own limits precisely reads as more authoritative than one that does not, and the judges have read the surrounding literature.

---

## 12. Appendix

### Key links

- [ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3) · [Paper Track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track) · [ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2)
- [Milestone 1 official results](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/725002)
- [Tufa "Duck" write-up](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133) · [notebook](https://www.kaggle.com/code/jeroencottaar/tufa-labs-duck-harness-june-30-milestone-winner)
- [Reki 2nd-place notebook](https://www.kaggle.com/code/ruichardliu/milestone1-2nd-solution) — the baseline to fork
- [forge 3rd-place notebook](https://www.kaggle.com/code/mbmmurad/arc-agi-3-lb-0-86-3rd-place-candidate-milestone)
- [Scoring methodology](https://docs.arcprize.org/methodology) · [Docs + SDK](https://docs.arcprize.org/)
- [`arcprize/arc-agi`](https://github.com/arcprize/arc-agi) · [`arcprize/ARC-AGI-3-Agents`](https://github.com/arcprize/ARC-AGI-3-Agents)
- [Technical report (PDF)](https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf)
- [Leaderboard scale discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/691696)
- [On the Measure of Intelligence — Chollet](https://arxiv.org/abs/1911.01547) — the efficiency-as-intelligence argument the metric implements
- [Human-Level RL through Theory-Based Modeling, Exploration, and Planning](https://arxiv.org/abs/2107.12544) — **the scoring framework's stated inspiration, and the direct intellectual basis for Track 1**
- [G4 VMs powered by NVIDIA RTX 6000 Blackwell GPUs are GA — Google Cloud](https://cloud.google.com/blog/products/compute/g4-vms-powered-by-nvidia-rtx-6000-blackwell-gpus-are-ga) · [g4-standard-48 specs](https://northflank.com/cloud/gcp/instances/g4-standard-48)

### Paper Track rubric

Six criteria, 0–5, averaged. Top 3 win ($50K / $20K / $5K); **any paper above 4.5/5 shares a $375K pool.**

| Criterion | What it asks | What serves it |
|---|---|---|
| Accuracy | Leaderboard performance | Track 1 submission |
| Universality | Generalises beyond the competition? | H1 — a capability-conditioned account of exploration returns applies to any interactive agent |
| Progress | Increases anyone's chance of a top score? | H1's actionable form: *above capability X, don't build sophisticated exploration; below it, it's your highest-leverage component* |
| **Theory** | Explains **why**, not merely how? | **H2 — excess predictive dispersion as the governing mechanism, tested rather than asserted. This is the strongest card in the deck.** |
| Completeness | Thoroughness of coverage | Track 2 ablations + threshold-sensitivity analysis |
| **Novelty** | Novel relative to public research? | **A novel question and instrument, not a novel agent** (§3.4) — the controlled two-factor sweep OPINE-World defers, a mechanism that turns AERA's two points into a relationship, and the first discovery/execution decomposition against human baselines |

Format: **1,500 words max**, media gallery with **required cover image**, attached public notebook, optional PDF. **Drafts are not judged.**

### Glossary

- **Frame** — JSON object with the current grid and metadata.
- **Action efficiency** — `min(human_actions / agent_actions, 1.0)`, squared.
- **Real vs simulated action** — real actions are spent in the environment and cost score; simulated actions occur inside the learned model and are free.
- **Actions-to-convergence** — real actions needed before the simulator predicts held-out transitions reliably.
- **Dead-signature** — Reki's heuristic: stop clicking an object type that never causes change.
- **Infinite play via eviction** — Tufa's FIFO context management.
