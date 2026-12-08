# CID-v1 PRE-REGISTRATION (2026-09-02) — frozen before implementation

Supersedes docs/causal-id-v1-spec.md where they differ. After this document, only genuine
implementation bugs may be fixed; grammar, priors, rules, gates are frozen.

## Mathematical corrections applied during the sanity audit
1. ANY_ACTION and "clock advancement" are OBSERVATIONALLY EQUIVALENT here (no true no-op:
   every action advances the clock 1:1). They are merged into one form, EVERY_STEP. The
   family is now: CAUSED_BY(a*), EVERY_STEP, PERIODIC(p,phi), STOCHASTIC. This
   equivalence is a stated identifiability limit, not a solvable ambiguity.
2. The STOCHASTIC x0.5 prior is REMOVED. With proper marginal likelihoods the flexible
   catch-all pays its own Occam penalty; the prior over forms is uniform.
3. Structure hypotheses get COMMITTED urn priors: theta_occ ~ Beta(9,1), theta_abs ~
   Beta(1,9) (a CAUSED_BY that "fits" absence no longer scores like a real cause).
   STOCHASTIC uses a single theta ~ Beta(1,1) over all steps.

## Generative model (exact)
For effect class E, step t with action a_t, outcome y_t in {0,1} (E occurred in transition):
- CAUSED_BY(a*): y_t ~ Bern(theta_occ) if a_t=a*, else Bern(theta_abs)
- EVERY_STEP:    y_t ~ Bern(theta_occ) for all steps
- PERIODIC(p,phi): y_t ~ Bern(theta_occ) if (t-phi) mod p = 0 on the attempt clock, else Bern(theta_abs)
- STOCHASTIC:    y_t ~ Bern(theta), theta ~ Beta(1,1)
Sequential update: w_h <- w_h * P(y_t | h, D_<t) (posterior predictive of the urn the step
falls in); this equals the marginal-likelihood posterior P(h|D) with uniform form prior.
EIG predictive: P(y=1 | e, h, D) = (a0+k)/(a0+b0+n) of the relevant urn. Trials where E's
ref is AMBIGUOUS/NOT VISIBLE are VOID for every hypothesis in the family (conditioning kept
identical across the family; missing-at-random assumption disclosed).

## Frozen constants (classification: implied / convention / bound; no other knobs exist)
| parameter | value | status |
|---|---|---|
| urn priors | Beta(9,1)/Beta(1,9); STOCH Beta(1,1) | conservative convention (sets evidence speed only; validation gates correctness) |
| promotion | posterior odds >=20:1 vs rest of family AND >=1 informative trial in EACH urn (structural: co-occurrence alone cannot promote) | convention (Jeffreys-strong); implies >=2 discriminating trials given the priors |
| retirement | odds <=1:20 vs family leader | symmetric to promotion (implied) |
| selector | pure argmax_e sum_f EIG_f(e)/cost(e); EIG exact (families <=5 hyps, binary outcome) | mathematically implied given myopia |
| cost(e) | 1 + travel + pads + reset_cost; reset_cost = actions-since-last-reset (opportunity cost, measured) | implied |
| identification budget | 400 of 1000 actions per game; early exit when all live families resolved (max EIG = 0) | fixed resource budget; results are conditional on the split and logged |
| per-family trial cap | 12 discriminating trials | computational bound (prevents STOCH grind) |
| candidate periods | <=3 (from occurrence-gap GCDs) | computational bound |
| families | <=20 by salience (persistent > large > frequent) | computational bound |
| validation | 4 pre-logged predictions (>=2 controls, >=1 novel condition; PERIODIC: >=1 on- and >=1 off-phase across >=2 periods); PASS = 4/4 (deterministic claims in a deterministic-checked environment; ONE definite miss = DEMOTED) | count = power convention; pass rule implied by determinism |
| STOCHASTIC operators | NEVER validated, NEVER plannable in v1 | audit decision (weak class removed) |
| search depth | <=4 operator applications | computational bound |

## Executable controls (no true no-op exists)
Control step for family F = an executed action for which the tested hypothesis and >=1 rival
predict differently. Preference: (1) globally known-inert action in this state; (2) action
with zero prior occurrences of E across all its trials (effect-orthogonal); (3) any other
legal action (weakest; if it triggers E it simply extends the family with CAUSED_BY(that
action) and the EIG accounting already covers this). Pads = control steps used to reach
phase targets. RESET as instrument: allowed only after an in-run determinism check (first
reset: replay 5 recorded actions, frame-compare; F49 already established reset-replay for
s5i5, su15, ls20, bp35; tr87/sk48 must pass the in-run check or resets are not used there).
Ref disappears/ambiguous: trials void; unresolvable for 30 consecutive steps -> family
SUSPENDED (no budget). Cheapest discriminating interventions per scenario are implied by the
cost model (no special-casing).

## Corrected separation claim (H1 CAUSED_BY(A) / H2 EVERY_STEP / H3 PERIODIC(N))
Off-phase control step: predictions (H1 abs, H2 occ, H3 abs) -> outcome occ: LR 9 for H2
(9:1, not yet 20:1); outcome abs: H2 /9. Off-phase A-step: (occ, occ, abs) separates H3.
QUALITATIVE separation in 2 interventions; PROMOTION odds in 3-4; assumes >=2 prior
occurrences (for period candidates), an available control, resolvable ref, determinism.

## Planning state representation (corrected: per-effect-type variables)
sigma = (mover cell on the learned step lattice) x (one variable per VALIDATED operator's
effect: toggle -> parity; size/counter -> integer; appeared/vanished -> presence; moved ->
quantised position of the affected ref). Frontier targets = signatures predicted reachable
via >=1 validated operator, never observed, ranked by (persistence, compositional depth
desc, cost asc). Plans compile to bounded verified programs (F59-style executor); level-up/
death/new-effect abort to identification. Frontier exhaustion without progress -> resume
identification on weaker effects (the honest failure mode; measured, not hidden).
"Baseline-unreachable signature" (oracle-free): apply CID's final variable extractor
symmetrically to BOTH arms' full recorded traces; a signature is baseline-unreachable if it
never appears in the baseline trace.

## Validation protocol (non-circular, 7 steps)
(1) discovery evidence -> promotion by the odds rule; (2) 4 predictions emitted and logged
BEFORE their trials; (3) trials executed by the selector; (4) outcomes recorded; (5) score:
4/4 -> VALIDATED, any definite miss -> (6) DEMOTED + family reopened + re-promotion needs
2x odds (400:1); (7) end-of-run fresh-reset audit: for reset-deterministic games, trigger
vs matched control n=3 each from level start; else n=3 interleaved within-run late repeats.
AUDIT-SPURIOUS := trigger and control indistinguishable. Promotion evidence never scores
validation; validation trials never enter promotion posteriors.

## Frozen prospective set (weak-clean; NOT held-out)
s5i5, su15, tr87, sk48, bp35, ls20 - previously screened/scanned (goal2/clickG/nav_transfer2
scans; F49 screen for four; lanes for tr87/sk48/bp35), never used to design CID-v1. Design-
origin check: the only CID choice leaning on these games is reset-determinism, a property
established by the F49 screen across 10 games; it is a general environmental property, not a
game mechanic; disclosed. No game removed. Seed 0, 1000 actions/game.

## Baseline
Frozen F55 manager: current HEAD code, all CID/prelude/LLM flags off, seed 0, 1000 actions,
recordings+traces on. Baseline commit recorded at implementation freeze.

## Gates (unchanged from spec, quantified)
GO: 0 AUDIT-SPURIOUS validated operators across the set AND >=2 games with >=1 baseline-
unreachable signature reached by plan (or level progress baseline lacks) AND CID
discriminating-trial count >=3x baseline incidental at equal budget.
PROMISING: 0 AUDIT-SPURIOUS AND median actions-to-first-VALIDATED operator <= 0.5x baseline
actions-to-first-repeatable-effect; no new controlled states.
NO-GO: >=2 AUDIT-SPURIOUS, OR no efficiency advantage, OR no multi-operator plan executed.

## Allowed after results: bug fixes with unchanged spec semantics, re-run of defective runs.
## Prohibited: any constant change, grammar/template change, selector change, new controls,
## per-game handling, gate reinterpretation, second architecture iteration absent PROMISING/GO.

## Implementation scope
NEW scripts/causal_id.py: effect classifier (over existing denoiser output), family/urn
engine, EIG selector, intervention runner (thin, on Executor primitives), validation
scheduler, frontier planner, audit script hooks. REUSED unchanged: llm_tool_agent.Executor
(observer, denoiser, refs-free primitives), scientist_harness.Refs, BFS/move, play_eval for
the baseline arm. NOT touched: src/arc_action_economy (frozen), submission artifacts.
