# Paper outline (v1, 2026-09-03) — section skeleton for prose

Binding source of claims/wording: `argument-architecture.md` (v2). Rubric: six 0-5
categories; short and clear beats long; position novelty vs Akyürek TTT; the paper
must cover the Kaggle submission.

## 1. Introduction — the question
- Interactive benchmark + iterative engineering ⇒ is measured capability
  generalisation or adaptation?
- Preview both truths: broad transfer failed (hidden 0.02); one diagnosed
  capability was repaired and won a prospective blind test.
- No figure. Must-not: motivation overclaim.

## 2. Setup and evidence tiers
- Engine, non-oracle constraints; tier ladder incl. the new tier:
  independently authored synthetic blind transfer (freeze → sealed source →
  frozen blind report → reveal → grade). [FIG 1]
- Evaluation-discipline lesson (F62/F63, one paragraph): sparse retrospective
  traces produced persuasive but false conditional patterns; prospective controls
  stopped them from becoming claims.
- Must-not: tiers claimed as contribution; tier equivalence to hidden set.

## 3. Development-suite capability
- 12 levels / 6 games, non-oracle; mechanism ablations. [TABLE 2]
- Must-not: any transfer implication.

## 4. Transfer collapses across tiers
- Quasi-adapted +2, clean 1/5, hidden 0.09 / 0.02 / 0.02. [FIG 3]
- External-score frozen wording verbatim. Must-not: excuses, throughput claims.

## 5. Blind diagnosis localizes the failure
- h1: relational-context exploration (task 0).
- h2: causal interpretation (18/100; 4 one-way-correlation errors in report).
- h3: interpretation repaired (0 wrong claims; twin-validated operators), but
  composition missing: both mechanisms reproduced separately (119×/448×), never
  composed; win required composition. [FIG 4]
- Supporting subsection — second architecture, same joint: frozen-LLM scientist
  produces improving semantics, never converts; attribution again load-bearing.
  (Ladder table → appendix.)
- Must-not: "understands held-out games".

## 6. Prospective repair: the V5 blind composition gate
- Two-ledger composer (validated operators = report-bearing; controllable
  options = plan-bearing); architecture frozen `3a9ce5f` BEFORE game receipt;
  regression: TwoLatch WIN, V3-dev 21 wins.
- V4 footnote: authored environment depended on action ID 0 not exposed by the
  frozen adapter; agent's reachable-space diagnosis correct; test discarded, no
  architecture change; V5 authored as replacement before any valid result.
- V5 protocol: independent author; commitment `f63f8c7a…ea51` logged pre-run;
  budget 48,000; report frozen `c5f5c1f` pre-reveal; graded GO CONFIRMED.
- Result: WIN; 99-step winning episode preserved persistent state (B, C),
  deliberately reversed a previously useful state (A), and exploited the
  conjunction; irrelevant persistent decoy not blindly hoarded. [FIG 5]
- Established / not-established audit verbatim from the ledger (incl. 0/21
  option-ledger certifications; win via validated-rule exploit chaining).
- Must-not: efficiency, understanding, hidden-set implications, subgoal-reasoning
  claims.

## 7. Discussion
- Both truths, equal weight.
- Interaction efficiency as the remaining first-class limitation: ≈40,000 calls
  and 1,620 resets for a 99-step solution (≈400× solution length).
- Option-ledger under-certification disclosed, unrepaired per preregistration.
- Adaptive overfitting accepted as a result; contamination of public tiers by
  diagnostic use acknowledged; LoRA/prediction one-sentence pointer to note.
- Related work: position vs Akyürek et al. TTT (test-time adaptation of weights)
  — here, test-time experimentation over frozen mechanisms.

## Figures (5): F1 tier diagram+outcomes; F2 dev table+ablations; F3 submissions
bar; F4 blind-diagnosis panel; F5 diagnosed-failure→prospective-transfer.
Appendix exhibits: matched-budget/timing panel; LLM ladder table; F53 taxonomy;
h1–h3+V5 frozen reports; run records.

## Embedded claim ledger
See `argument-architecture.md` v2 ledger — copy verbatim into the appendix of the
draft; every claim sentence in prose must trace to one ledger row's allowed list.
