> **SUPERSEDED 2026-08-19** — this document belongs to the retired disagreement-exploration
> plan (everything before git tag `v1-disagreement-retired`). Kept as history. The current
> plan is [`PRD-v2_world-model-in-weights.md`](PRD-v2_world-model-in-weights.md).

# Paper Track writeup — tentative outline (v1, 2026-08-18)

**Format constraints:** 1,500 words hard cap · required cover image · media gallery · attached public notebook (the Sept 30 artifact) · optional PDF. **Drafts are not judged — submit by Nov 9.**

**Claim (PRD v3.2):** the measurement, not the architecture — controlled sweep + dispersion mechanism + discovery/execution decomposition + variance discipline.

Budgets sum to ~1,450, leaving slack.

## Title (working)
*When does information-gain exploration stop paying? Capability-dependent returns to exploration in ARC-AGI-3*

## Sections

| § | Content | Words | Rubric served | Draftable |
|---|---|---|---|---|
| 1 | **Question + answer.** Field disagreement (base model vs scaffolding) reframed as a regime question; headline result in one sentence, finding first. | ~150 | Novelty, Progress | after sweep |
| 2 | **The metric forces the question.** Squared efficiency score → actions scarce; 1–2× human budget; discovery vs execution decomposition. One scoring-table row max. | ~120 | Accuracy framing, Theory setup | now |
| 3 | **What's already known.** OPINE-World (architecture occupied; their limitations defer our same-model study), Redpill (disagreement signal occupied), AERA (2-point capability claim in print), Reki dead-signature credit. Then the four-part gap. **R16: verify citations before drafting.** | ~150 | Novelty (puncture-proofing) | now |
| 4 | **The instrument.** Prediction probe; policy-independent fidelity via interleaved probe steps (F1 as methods contribution); K-sample dispersion selector; two-factor design; endogenous capability measure; paired-probe cross-rung design (if adopted). Architecture figure = cover image candidate. | ~250 | Theory, Completeness | now |
| 5 | **Results.** H1 curve (marginal benefit per rung, variance bands) · H2 test (dispersion vs benefit — second figure, strongest card) · H3 decomposition vs human baselines · variance as first-class result (anchor: Duck 1.60 ± 0.45) · final submission score stated plainly. **Written to survive any result — H0 fills the same slots as negative-result framing.** | ~400 | Accuracy, Completeness, Theory | after sweep |
| 6 | **Beyond ARC.** Scaffolding shelf-life argument; applies to retrieval/verification/tool-routing decisions; deployable heuristic: *act where the model disagrees with itself*. | ~180 | Universality, Progress | now |
| 7 | **Limits.** §11.3 deflations stated first: mechanism near-tautological (contribution = measured magnitude/location); apparatus is instrumentation; relationship may generalize, crossover point will not. Ladder resolution, threshold sensitivity. | ~130 | Theory credibility | now |
| 8 | **Reproducibility.** Open harness, notebook, exact scorer, seeds, repeats. | ~70 | Completeness | now |

## Attachments checklist
- [ ] Cover image (required) — architecture/curve composite
- [ ] 2–3 result figures (H1 curve, H2 mechanism scatter, decomposition bar)
- [ ] Public notebook attached (D8, Sept 30)
- [ ] Optional PDF (overflow valve for full-length version)

## Deliberate choices
- §3 gets ~10% of budget: Novelty is the most at-risk criterion post-Gate-0.
- §5 must be result-agnostic: H0/negative outcome is publishable per PRD.
- Terminology: use **dispersion** consistently (not "entropy") — pending rubric-row harmonization in PRD.

## Maintenance
Loop: update this outline whenever a §5-relevant result lands or the design changes (paired-probe adoption, ladder changes). Draft the "now"-draftable sections late Sept; full assembly late Oct; **submit before Nov 9**.
