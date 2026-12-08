# Evidence-tier correction pass (2026-09-02) — adaptive-overfitting audit

Supersedes terminology in earlier findings/memos wherever they conflict. The historical
findings (F35–F61) stand as records; claims drawn from them must use the tiers below.

## Terminology corrections

- **Development/regression suite** (formerly "established games"): tu93, re86, r11l, tn36,
  cn04, wa30. Every architectural element traces to failures observed on these games:
  passability/false-blocked (tu93), coverage/assignment (re86), vanish-gate poses (r11l),
  program control (tn36), interlock/fit/pose-cycling (cn04), carry/facing/timer (wa30),
  plus all thresholds and failure handling. No game-ID branches or oracle data — but the
  SELECTION of mechanisms is fully adapted to these six games. Their 12 levels demonstrate
  real non-oracle capability; they do not independently evidence generalisation. "Suite
  passes" = regression-safe (no-harm), never "cross-game validated".
- **Frozen-public games**: sets declared before results (F53 audit 7; F61's five additions
  ar25 g50t ka59 lp85 vc33). Sub-grades matter: the F54/F55 manager and F61 prelude were
  DESIGNED from the F53 taxonomy of the audit 7, so later gains on those same 7 (cd82, sp80)
  are quasi-adapted — single-shot and pre-declared, but hypothesis-contaminated. The five
  F61 additions are the only fully clean held-outs for the explicit stack. dc22 ceased to be
  frozen-public at F57: the LLM harness was iterated against it, so all post-F57 dc22 results
  are development-frontier evidence (the F53 prospective LLM packets remain clean).
- **External hidden evaluation**: Kaggle reruns (0.09 random / 0.02 capped / 0.02 uncapped).
  The only fully independent test; receives the greatest weight.

## Claim corrections

| claim | verdict | corrected form |
|---|---|---|
| "12 levels across six games" | RETAIN (relabelled) | development-suite capability, non-oracle, deterministic, ablation-supported — not generalisation |
| "generic explicit agent" | RETAIN (narrowed) | "non-oracle, no game-ID branches" is auditable fact; "generic" must not imply "general" — vocabulary selection is dev-set-adapted |
| "reusable cross-game abstractions" | WEAKEN | shared machinery co-developed across the dev set; no independent reuse demonstrated |
| "cross-game validation" | DROP | replace with "regression-safe" |
| "exploration manager transfers" | WEAKEN | quasi-adapted gains on the audit 7 (cd82, sp80); ONE clean frozen-public transfer win (ar25 L1 @458, F61-A, game never previously touched); externally falsified at achievable throughput (0.02) |
| "explore-first improves generality" | WEAKEN | improves early discovery on frozen-public channel-gated games; dev-suite damage = interference with previously engineered capabilities (a co-adaptation symptom, not an external-generalisation result); never externally tested |
| "context/harness engineering modulates frozen-LLM capability" (F57–F60 ladder) | WEAKEN | demonstrated on ONE development frontier (dc22) that shaped each harness iteration; mock tests were the only held-outs; internally controlled A/Bs survive, generality does not |
| F53 taxonomy, matched-budget GoalAgent >= random, budget-artifact decomposition | RETAIN | measured on frozen-public games before any corrective design |
| F53 prospective LLM packets & dc22 evidence-level hit | RETAIN | packets frozen pre-investigation |
| external 0.02/0.02/0.09 | RETAIN | strongest evidence in the project; independent antidote to dev-set adaptation |

## Explicit-agent revised verdict

The explicit agent is a genuinely non-oracle online learner whose 12 development-suite levels
are real capability — but that breadth was produced by iterative manual architecture search
over six games, and the evidence now reads exactly as that hypothesis predicts: on fully
clean held-outs the stack wins 1 level in 5 games (ar25); on quasi-adapted frozen-public games
corrective mechanisms add isolated wins (cd82); on the hidden set it scores 0.02 twice,
below a trivial breadth-first scaffold. The correct scientific object is not "a general agent"
but a well-instrumented case study of the capability-vs-transfer gap under adaptive
development, in which the project's own pre-registered external tests caught its own
overfitting and its corrective mechanisms — each locally validated — still failed to transfer
at achievable throughput.

## Paper-framing impact

The main thesis shifts from "agent + generalisation arc" to the case study above, with three
strands: (1) explicit agent: dev-set capability vs tiered transfer failure, causally
decomposed (budget artifact, exploration timing, throughput, payoff depth — each measured);
(2) frozen-LLM: harness-modulated semantic capability on an adapted frontier with disciplined
negative conversion result; (3) methodology: the evidence-tier / pre-registration machinery
that made the failure measurable. The hidden 0.02 becomes the paper's pivot, not its
embarrassment. Rubric note: Kaggle score = Accuracy is 0.02 regardless of framing; the
paper's value must come from the other rubric axes (clarity, analysis, honesty of the
negative result, novelty of the tiered-evidence discipline vs TTT-style lines).

## Skeptical-reviewer impact

The objection ("apparent breadth = iterative manual architecture search over a small dev
set") is CORRECT, and the honest answer is that the project measured it: survives = external
scores, matched-budget comparisons, frozen-set taxonomy, ar25, prospective LLM packets,
ablation-based causal claims within the dev suite; does not survive = any independent-
generalisation reading of dev-suite breadth or "cross-game validated" mechanisms. Verdict:
**part of the interesting negative result** — manageable with the corrected framing, and
arguably the paper's most useful contribution.

## Consolidation decision

REFRAME BEFORE WRITING — and this document IS the reframe. Writing can begin immediately on
the corrected framing; no further experiments.
