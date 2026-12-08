# IV-2 spec + prereg — relational context: expressing, reaching, and firing into it

*2026-09-02. Mandated after F65. Extends `src/arc_intervene/` (IV-1 frozen state = e771282,
recorded; IV-2 modifies the package in place under these gates).  Gates frozen here,
before implementation.*

## Components (exactly three; nothing else)

1. **Relational atoms**: per colour pair (a,b) with both masks ≤ 64 px, feature
   `d{a}_{b}` = min Manhattan distance between their cells.  Phase needs no new feature:
   a visible clock IS a colour-presence feature (n/px of the phase colours) — F65's rule
   was already C2-expressible given distances.
2. **Context-coverage scheduling**: once a mover colour is identified (≥2 validated
   'moved' events), enumerate coverage targets (interactable colour c × delay variant
   d ∈ 0..3) and CONSTRUCT states for them: BFS transport over validated movement
   operators to a cell adjacent to c, plus d in-place delay steps (wall-push using a
   movement op predicted blocked by its own validated scope; else opposite-move pairs).
   A transported state joins the pool and receives a full twin family — every action,
   including the interaction verbs, is tested in context.
3. **Exploit chaining (movement as transport, F64 Gate-C component)**: when a
   non-movement action acquires a CANDIDATE/VALIDATED positive-context rule, run a real
   (non-twin) trajectory chaining transport → check rule side on the ACTUAL grid →
   delay until side-1 (≤4 tries) → fire, across all such contexts.  Level-ups continue
   the chain at the new level.  At most one chain attempt per (level, rule-set).

## Frozen constants

| constant | value |
|---|---|
| delay variants per coverage target | 4 (0..3) |
| pair-distance px cap | 64 px per colour mask |
| transport retries per target | 2 |
| chain delay probes before skip | 4 |
| held-out budgets | 8,000 actions |
| all IV-1 constants | unchanged (n=8/side, perm p<0.05, 4 validations, ...) |

## Gates (in order; applied verbatim)

1. **Mock gate**: all four IV-1 mocks still PASS, plus a new AdjPhase mock (avatar,
   objects, period-4 clock, interaction verb gated on adjacency AND phase, WIN after
   firing on all objects): IV-2 must VALIDATE the gated rule with a condition
   referencing a distance atom and a phase colour, and WIN the game.
2. **Regression gate (heldout #1, source still unopened, ground truth known from
   author's grading)**: within 8,000 actions, (a) a VALIDATED ACTION5 event whose
   condition references a d-atom to a coloured object and a phase colour, and
   (b) level 1 completed.
3. **Sanity (no-regression)**: mock gates green after every change; dc22 @4k rerun
   yields ≥ 20 validated operators (IV-1: 31; the enlarged atom space must not
   collapse identification).
4. **Frozen gate (heldout #2)**: a NEW user-authored blind game under the same
   protocol, agent frozen first.  PASS = author-graded mechanism score ≥ 1 on level 1
   or level 1 completed.  This is the breakthrough test; no post-result tuning.

**Verdicts:** IV2-GO (gates 1-4 pass) / IV2-PARTIAL (1-3 pass, 4 fails: relational
machinery works on known material, does not transfer blind) / IV2-NO-GO (1-3 not all
passable in one implementation + bugfix reruns).  Stop rules, accounting, and non-oracle
boundary exactly as IV-1.

## Amendment 1 (2026-09-02, USER-AUTHORIZED, recorded before the gate reruns)

Context: the original budgets were frozen before the redesigned system's evidence
economics were measurable (validation-grade rigor costs ~33k actions for AdjPhase's two
objects; the duplicate-counting semantics behind the dc22 bar no longer exist after
record deduplication).  User decision: "raise the frozen budgets."

- **Gate 2 (heldout #1 regression): budget 8,000 -> 48,000.** Requirements unchanged:
  (a) a VALIDATED ACTION5 event whose condition references a d-atom to a coloured object
  and a phase colour, and (b) level 1 completed.
- **Gate 3 (dc22 sanity): >= 10 validated operators @ 8,000** (deduplicated record
  semantics; replaces >= 20 @ 4,000 which counted mirror-duplicates).  Honesty note: an
  exploratory 8k run had already shown 12 before this bar was set - Gate 3 therefore
  functions as a regression floor for future changes, not as fresh confirmation, and is
  reported as such.
- Gate 4 (blind heldout #2) unchanged: agent frozen first, mechanism score >= 1 on
  level 1 or level 1 completed; heldout #2 budget follows Gate 2's amended 48,000.
