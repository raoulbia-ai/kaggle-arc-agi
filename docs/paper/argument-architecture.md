# Paper argument architecture (v2, 2026-09-03, binding for the draft)

Supersedes v1 (2026-09-02). Reason: the blind-diagnosis line (blind games #1–#3) and
the terminal V5 result (GO CONFIRMED, graded against commitment `f63f8c7a…ea51`)
change the thesis from purely negative to negative-plus-one-prospective-recovery.

Thesis: Iterative development produced substantial local capability that failed to
transfer to hidden evaluation; by separating evaluation from development, a sequence
of independently authored blind tests localized the failure into specific missing
capabilities — relational exploration, causal interpretation, compositional
exploitation — and the last of these was then repaired prospectively: with the
architecture frozen in advance, the agent won a new independently authored blind
game whose solution required exactly that capability.

Both truths carried with equal weight: broad transfer remained poor (hidden 0.02);
one specifically diagnosed missing capability was recovered under a new independent
blind test.

## Top 3 claims (exactly three)

1. **Development capability does not imply transfer.** 12 dev-suite levels
   (non-oracle, ablation-backed) vs 1 clean held-out level and hidden 0.02 (twice)
   vs 0.09 for a trivial random scaffold.
2. **Independent blind evaluation can localize specific capability failures.**
   Blind game #1: relational-context exploration gap (task 0). Blind game #2:
   real regularities found but 4 one-way-correlation causal errors in the report
   (graded 18/100). Blind game #3: both mechanisms discovered and reproduced
   separately (119× and 448×) with **0 wrong causal claims** — the interpretation
   failure diagnosed at #2 was already repaired — but never composed in one
   episode: composition isolated as the frontier. F62/F63 show the epistemic
   controls also falsifying attractive post-hoc stories, not just confirming.
3. **A diagnosed missing capability can be repaired prospectively.** Blind game #3
   identified composition; a two-ledger composition architecture was built and
   frozen (`3a9ce5f`) before receipt of the test; an invalid test instance (V4) was
   discarded correctly without architecture change; the independently authored V5
   game required preserving persistent state, deliberately reversing an earlier
   useful state, and exploiting the conjunction — and the frozen agent WON
   (report frozen `c5f5c1f` before ground-truth reveal; graded GO CONFIRMED).

The former claim 3 (LLM semantics/action separability) is demoted to supporting
evidence: it independently corroborates the causal-attribution bottleneck of
claim 2 but no longer carries a headline.

## V5 scientific claim (one sentence, binding)

With the architecture frozen before game receipt, the agent won an independently
authored, source-sealed blind game whose ground truth required preserving a
persistent state change, deliberately reversing an earlier useful one, and
exploiting their conjunction — the specific compositional capability diagnosed
missing in blind game #3.

## Evidence tiers (updated hierarchy)

DEV (adaptive) < QUASI-ADAPTED PUBLIC < FROZEN-PUBLIC < CLEAN HELD-OUT <
**INDEPENDENTLY AUTHORED SYNTHETIC BLIND TRANSFER** < HIDDEN COMPETITION.

New tier definition (V5 qualifies; requirements all auditable from commits):
architecture frozen before game receipt; game authored independently; source and
ground truth sealed; blind report frozen before reveal; no post-result repair;
ground-truth grading only after freeze. This tier is **stronger than
development/regression evidence and weaker than hidden competition evaluation**;
it demonstrates transfer of a specific capability under controlled independent
test design, not broad distributional generalisation. Never imply equivalence to
the hidden set.

What each evidence class does/does not establish:
- Dev-suite wins: mechanisms exist and are causally ablated; say nothing about transfer.
- Frozen-public: per-action competence ≥ random at matched budgets; not hidden-gap explanation.
- Hidden 0.02: the transfer headline; supports only the negative claim.
- V5 blind WIN: one diagnosed capability transfers under prospective independent
  test; not distributional, not efficient, not competition readiness.

## Claim ledger (allowed / forbidden wording)

| claim | tier | artifacts | counterevidence | allowed | forbidden |
|---|---|---|---|---|---|
| 12 levels, 6 games, non-oracle | DEV | play_eval suite, 3 seeds; ablations | adaptive vocabulary selection | "solves 12 development-suite levels; mechanisms causally ablated" | "generalises across six games" |
| matched-budget >= random | FROZEN-PUBLIC | F53 discriminator (7 games, pre-declared) | n=1 seed | "per-action competence >= random at matched budgets on a pre-declared sample" | "explains the hidden gap" |
| hidden scores | EXTERNAL | refs 55596569/55913836/55947359 | logs withheld | frozen wording below | any mechanism attribution beyond it |
| blind diagnosis #1–#3 | INDEPENDENT BLIND SYNTHETIC (diagnostic) | frozen reports h1–h3; grades 0 / 18/100 / 0-task-with-0-wrong-claims; F62/F63 | synthetic; n=1 per failure class | "three blind games localized three distinct failures: relational exploration, causal interpretation, compositional exploitation; the #2-diagnosed interpretation failure did not recur at #3" | "the agent understands held-out games"; treating grades as distribution estimates |
| V5 composition WIN | INDEPENDENTLY AUTHORED SYNTHETIC BLIND TRANSFER | freeze `3a9ce5f`; runner `06aa3cc`; frozen report `c5f5c1f`; commitment `f63f8c7a…ea51`; trace (39,968 calls) | 40k-call discovery cost; 0/21 option-ledger certifications; single environment | "compositional exploitation transferred prospectively to an independently authored blind environment"; "the winning trajectory preserved persistent state and deliberately reversed a previously useful state"; "behavioural compositional capability" | "understands the V5 mechanisms"; "efficient discovery"; "ARC-AGI-3 hidden-set generalisation"; "competition-ready"; "explicit subgoal reasoning produced the reversal"; "the option ledger validated the composition" |
| LLM semantic behaviours | ADAPTED FRONTIER (dc22) | F53/F55/F58–F60 records | single game; 0 levels | "prospective semantic hypotheses and deliberate experiments on an adapted frontier; discovery 2.7x earlier than strongest non-LLM control; conversion never happened — same attribution joint" | "LLM agent succeeds"; unqualified "reasons scientifically"; any transfer claim |

V5 established vs not-established (audit, binding):
- ESTABLISHED: winning trajectory necessarily contained four distinct state
  transitions; persistent state preserved; reversible state deliberately undone
  later; final state depended on the composition; source sealed; architecture
  frozen before test; independent author; WIN.
- NOT ESTABLISHED: that composition was explicitly represented as subgoal
  reasoning; that operators were correctly certified by the option ledger (0/21
  were, despite hundreds of empirical reproductions — known internal limitation,
  disclosed, not repaired per prereg); efficient understanding of the game; any
  transfer to ARC hidden games.

## Placement decisions

- LLM strand: SUPPORTING subsection inside the diagnosis section (§5) — it shows
  the same causal-attribution joint failing in a second architecture; ladder table
  and harness engineering to appendix. Not a headline claim.
- F62/F63: SUPPORTING, inside methods/evaluation-discipline — "sparse
  retrospective traces generated persuasive but false conditional patterns;
  prospective controls prevented them from becoming claims." No storyline space.
- V4 invalid run: METHODS FOOTNOTE in main text (one-two sentences: the authored
  environment depended on action ID 0, which the frozen adapter did not expose;
  reachable-space diagnosis was correct; test discarded; no architecture change;
  V5 authored as replacement before any valid composition result existed) + full
  record in the experiment log. Not dramatized, not omitted.
- LoRA/prediction strand: unchanged — separate technical note, one sentence in
  limitations.
- Evidence-tier methodology: organising principle, still NOT claimed as a novelty
  contribution — though the new tier's protocol (freeze → commit → blind report →
  reveal) is described precisely enough to reuse.
- Interaction efficiency: FIRST-CLASS limitation in Discussion — V5 shows the
  capability exists while discovery remains extremely inefficient (≈40,000
  environment calls and 1,620 resets to find a 99-step solution, ≈400× solution
  length). Not reopened experimentally.

## Structure (lean)

1. Problem: adaptive development vs generalisation on ARC-AGI-3. No figure.
2. Setup & evidence tiers incl. the new blind-transfer tier and its protocol.
   FIG 1. F62/F63 lesson lives here. Must-not: tiers as contribution.
3. Development-suite capability: 12 levels, ablations. TABLE 2. Must-not: transfer implication.
4. Transfer: tiered results incl. hidden 0.09/0.02/0.02. FIG 3. Must-not: excuses.
5. Blind diagnosis: h1/h2/h3 localize exploration / interpretation / composition;
   interpretation repair validated at h3 (0 wrong claims). LLM strand as
   supporting subsection (same attribution joint, second architecture). FIG 4.
   Must-not: "understands held-out games".
6. Prospective repair: two-ledger composer; freeze; V4 footnote; V5 protocol and
   WIN; established/not-established audit verbatim. FIG 5. Must-not: efficiency,
   understanding, or hidden-set implications.
7. Discussion: both truths; interaction efficiency as the remaining limitation;
   option-ledger under-certification disclosed; adaptive overfitting accepted as
   result; LoRA note.

## External-score frozen wording

(unchanged from v1)
"Established: the random scaffold scored 0.09; the capped explicit agent and the
uncapped exploration-corrected agent each scored 0.02. Neither the explicit
architecture nor its exploration correction demonstrated hidden-set transfer.
Supported locally (frozen public sample): per-action competence at or above the
random policy at matched budgets; earlier discovery and isolated additional wins
from exploration corrections. Not established: that wall-clock throughput caused
the hidden gap; that hidden games specifically reward breadth-first play; that
additional evaluation time would change the hidden score. Rerun telemetry is
withheld by the platform; these remain open confounds."

## Figures (5, final)

F1 Evidence-tier diagram with per-tier outcomes (dev 12 | quasi +2 | clean 1/5 |
   blind synthetic: 3 diagnostic failures → 1 prospective WIN | hidden 0.02).
   Five seconds: capability shrinks as independence grows — except where a
   diagnosed capability was rebuilt and retested blind.
F2 TABLE: dev-suite levels + ablation deltas (carry off → 0/9 wa30; pose-cycle
   off → cn04 0; manager off → cd82 unwon).
F3 External submissions bar (0.09 / 0.00 / 0.06 / 0.02 / 0.02, annotated) — the
   hidden evaluation is flat across our corrections.
F4 Blind-diagnosis panel: h1 (relational exploration, task 0) → h2 (causal
   interpretation, 18/100, 4 one-way errors) → h3 (composition: A 119×, B 448×,
   never both; 0 wrong claims) — each blind game isolates one failure and
   confirms the previous repair.
F5 From diagnosed failure to prospective transfer: V3/h3 (both transitions
   discovered separately; no composition; no WIN) → architecture change frozen →
   V5 (preservation + deliberate reversal + conjunction required; WIN at 99-step
   episode). Five seconds: a failure diagnosed under blind evaluation was
   corrected and then succeeded prospectively on a new independent test.

Dropped from main to appendix: v1-F4 (matched-budget/timing panel) and v1-F5
(LLM ladder table) — both survive as appendix exhibits supporting claims 1 and 2.

## Skeptical reviewer (5) and responses

1. "You designed a synthetic game to match the capability you had just added." —
   The game was independently authored, after the architecture freeze and before
   any valid composition result existed; source and ground truth stayed sealed
   until after the frozen report. It targets the diagnosed capability class by
   design — that is what a prospective capability probe is — and the claim is
   correspondingly narrow. Notably, V5's core demand (deliberately reversing a
   previously useful state, plus an irrelevant persistent decoy) was present in
   no development environment; the dev mocks were monotonic.
2. "One synthetic WIN proves nothing about ARC generalisation." — Agreed, and
   claimed nowhere: the tier wording is 'independently authored synthetic blind
   transfer evidence'; the paper's headline transfer result remains hidden 0.02.
3. "40k interactions for a 99-step solution is impractical." — Correct; reported
   as a first-class limitation: V5 shows the capability exists while discovery
   remains extremely inefficient. No efficiency claim is made anywhere.
4. "The option ledger itself says zero options were certified." — Disclosed in the
   frozen report before reveal. The composition claim rests on trajectory
   necessity (ground truth requires the composition; the frozen winning
   trajectory executed it), not on the ledger's certification mechanism; the
   corresponding stronger claim (explicit subgoal representation) is on the
   forbidden list.
5. "This is post-hoc benchmark construction." — The ordering is auditable from
   commits: prereg gates (`4e82e1e`), architecture freeze (`3a9ce5f`) before
   bundle receipt, commitment hash logged before the run (`06aa3cc`), blind
   report frozen (`c5f5c1f`) before reveal, grading after. The one invalid
   instance (V4) was discarded before its ground truth was known to favour or
   disfavour the agent, with no architecture change.

## Abstract skeleton (6 sentences)

1. Interactive benchmarks like ARC-AGI-3 invite iterative agent engineering,
   raising the question of whether resulting capability reflects generalisation
   or adaptation to the development games.
2. We build a non-oracle explicit agent under explicit evidence tiers and find
   that development capability does not transfer: 12 development levels, one
   clean held-out level, and hidden scores of 0.02 versus 0.09 for a trivial
   random scaffold.
3. We then separate evaluation from development: a sequence of independently
   authored, source-sealed blind games localizes the failure into relational
   exploration, causal interpretation, and compositional exploitation, with each
   subsequent game confirming the previous repair.
4. Targeting the last failure, we freeze a two-ledger composition architecture in
   advance and test it on a new independently authored blind game whose solution
   requires preserving one state change, deliberately reversing another, and
   exploiting their conjunction.
5. The frozen agent wins, with the blind report committed before ground-truth
   reveal — a prospective recovery of a specifically diagnosed capability,
   achieved at high interaction cost (≈40,000 calls for a 99-step solution).
6. We conclude that development-suite capability is a poor proxy for transfer,
   but that independent blind diagnosis can localize missing capabilities
   precisely enough to repair them one at a time — while broad hidden-set
   generalisation remains unsolved.

## Readiness: ARGUMENT IMPROVED — READY FOR PROSE

## Next action
Draft prose for §6 (prospective repair: freeze → V4 footnote → V5 protocol →
WIN → audit), the section where all new claim-critical wording lives, using the
ledger's allowed/forbidden lists verbatim.
