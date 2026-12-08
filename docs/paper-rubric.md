# ARC Prize 2026 Paper Prize — rubric and what it means for our draft

*Fetched 2026-08-27 from https://arcprize.org/competitions/2026/paper. This memo governs the
drafting phase (step 4). The paper is submitted only after user review (LOOP_GOAL rule).*

## The rubric — six equally-weighted categories, each scored 0–5

| Category | Their wording (paraphrase) | Our angle |
|---|---|---|
| Accuracy | leaderboard performance of the linked Kaggle submission | iteration-2 agent's score feeds this directly; near-zero for everyone in our neighbourhood, so this category is not where we compete |
| Universality | does the method generalize beyond the competition? | test-time weight-learning of environment dynamics applies to any interactive domain with recordable transitions |
| Progress | does it raise anyone's chance of 85% on ARC-AGI? | small-model TTT as a component others can build on; honest negative results (random-play windows, cd82) count here too |
| Theory | why it works, not just how | own section: why weights beat context — g50t is the exhibit (same examples: 0.00 in-context vs 2.7× floor trained); prompt-capacity vs gradient-integration argument |
| Completeness | how thoroughly the paper covers the submission | the paper must be about the **submitted playing agent**; the 17-game prediction study is the supporting evidence, not the headline |
| Novelty | vs existing public research | position precisely against Akyürek et al. 2024 (TTT, 2nd place 2024 paper award): TTT itself is established; ours is TTT of *interactive game dynamics* — a world model learned during play, agentic setting, heuristic-floor + in-context controls |

## Hard requirements

- Paper links to a Kaggle code submission demonstrating the approach (score need not be high).
- Structure: abstract / introduction / prior work / approach (algorithm-level) / results / conclusion.
- Results: **Kaggle leaderboard and public eval scores only** — no training/dev-set performance.
- Rubric evaluations are confidential; papers >4.5 may be awarded at host discretion.
- **Ties broken by earlier submission date** → submit when ready (post-review), not at the Nov 9 wire.

## Style

Their words: "shorter and clearer is always better. No filler, no unnecessary equations."

## Prior work to cite and position against

- Akyürek et al. 2024, "The Surprising Effectiveness of Test-Time Training for Abstract Reasoning" — the TTT precedent; our delta is the interactive/agentic setting and the dynamics (world-model) target.
- Li et al. 2024, "Combining Induction and Transduction for Abstract Reasoning" (1st place 2024).
- Bonnet & Macfarlane 2024, "Searching Latent Program Spaces" (3rd place 2024).
- Jolicoeur-Martineau 2025, "The Tiny Recursive Model" (1st place 2025) — precedent that small models are prized.
- PRD §3.4 citation list (R16: verify all before writeup).

## Consequences already folded into planning

1. Iteration-2 agent matters to the paper (Accuracy + Completeness), not just the leaderboard.
2. Drafting starts from committed tables once the 17-game sweep lands; agent narrative first, prediction study as evidence.
3. Theory section drafted around the g50t contrast.
