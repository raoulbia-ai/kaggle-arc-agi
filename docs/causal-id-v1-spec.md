# Causal-ID v1 — full minimal specification (2026-09-02, binding for the single experiment)

## 1. Hypothesis model

Effect class E = (stable ref R via F58 Refs, change-type in {moved(delta), size+/-, appeared,
vanished, recolour}, magnitude bucket), detected by the existing denoiser/observer.
Observation stream: transitions (t, action signature a_t, set of effect occurrences).

Hypothesis = {id, effect E, form, params, urn_occ:(alpha,beta), urn_abs:(alpha,beta), status}.
Forms (fixed, closed set - causation structure only, no game semantics):
  CAUSED_BY(a*)      - E occurs iff intervention a* (predict-occur on a*, predict-absent else)
  ANY_ACTION         - E occurs on any action step
  PERIODIC(p, phi)   - E occurs iff (t - phi) mod p == 0 on the attempt clock (reset re-anchors phi)
  STOCHASTIC(r)      - E occurs each step with prob r (catch-all)
  [COND excluded from v1]
Instantiation: first observed occurrence of a new effect class spawns its full family:
CAUSED_BY(a_t) for the action just taken, ANY_ACTION, PERIODIC(p) for <=3 candidate periods
from occurrence-gap GCDs (updated as gaps accrue), STOCHASTIC(r-hat). Families capped at the
20 most salient effect classes (persistent > large > frequent).

Update: each step is a trial for h only if h makes a definite prediction and R resolves
(AMBIGUOUS/NOT VISIBLE -> trial VOID - identity uncertainty becomes abstention, never
evidence). Definite predictions feed two Beta-Bernoulli urns (predict-occur steps, predict-
absent steps), Beta(1,1) priors; marginal likelihood = product of posterior predictives.
Family posterior w_h proportional to prior x marginal likelihood; prior uniform except
STOCHASTIC x0.5 (catch-all penalised). No free thresholds in the likelihood.

Retirement: w_h < 0.02 of family mass on 2 consecutive updates -> RETIRED (kept on record).
Promotion: w_h > 0.9 AND >=3 discriminating trials (steps where a live rival predicted
differently) AND >=1 matched control among them -> PROMOTED. Contradiction of a PROMOTED/
VALIDATED operator on a definite prediction -> DEMOTED, family reopened from full history;
re-promotion requires double evidence. All constants fixed here, pre-registered.

Worked example (abstract): a 3-px patch on ref Q flips colour; first flip follows press-7.
Spawn: H1 CAUSED_BY(press-7), H2 ANY_ACTION, H3 PERIODIC({gap candidates}), H4 STOCHASTIC.
A later press-3 with a flip: H1 predict-absent fails once, H2 succeeds, H3 per phase; the
selector then schedules the discriminating steps below.

## 2. Intervention selector: exact myopic EIG (computable, not approximated)

Families are tiny (<=6 live hypotheses) and outcomes binary per effect, so exact one-step
expected information gain is affordable - strictly stronger than novelty/least-used/pairwise
heuristics, with no approximation debt.

For candidate intervention e (action + timing pad + optional spacing/reset):
  P_h(occ|e) = posterior predictive of h's relevant urn
  P(occ|e)   = sum_h w_h P_h(occ|e)
  EIG_f(e)   = H(w) - [ P(occ)H(w|occ) + (1-P(occ))H(w|not-occ) ]   (exact, per family)
  score(e)   = sum_families EIG_f(e) / cost(e)
  cost(e)    = 1 + travel_actions(e) + 5*[uses reset] + pad_actions(e)
Candidate set per family: {a* now; matched control now (known-inert action, or a movement key
demonstrated irrelevant to E); pad-to-on-phase / pad-to-off-phase for each candidate period;
a* twice at spacing s; reset-then-a*-at-known-phase}. Bootstrap floor: any never-tried legal
action gets epsilon-score until n_trials>0. Repetition: an intervention repeats while its
marginal EIG >= 0.01 bits. Family stop: entropy < 0.2 bits or 12 discriminating trials.
Global identification->exploitation switch: no family offers EIG >= 0.01 within cost <= 12,
or 40% of the action budget consumed by identification. Ties: cheapest, then lowest action
id, then family FIFO (deterministic).

One decision cycle (pseudocode):
  observe(); update_families(); spawn_new_families()
  if mode==IDENTIFY:
      C = generate_candidates(live_families)
      e* = argmax score(e); execute(e*) via F59 program executor; record trial outcomes
      if switch_condition(): mode=EXPLOIT
  else: run bridge (sec.4); level-up/death/new-effect aborts re-enter IDENTIFY

Canonical ambiguity (H1 A->X, H2 any->X, H3 periodic-N, uniform w): control action at an
off-phase step predicts (H1 no, H2 yes, H3 no) -> EIG ~0.92 bits at cost 1; A-at-off-phase
gives the same EIG but usually costs travel; all-agree steps give ~0. The selector therefore
runs the NULL CONTROL first - the exact experiment F60 never performed - then A-at-off-phase;
two cheap actions fully separate the family.

## 3. Source-free validation protocol (pre-registered)

Time-split evidence: promotion uses only pre-promotion trials. On promotion the operator
enters VALIDATION: the selector schedules V=4 withheld trials whose predictions are logged
BEFORE execution - >=2 matched controls (predict-absent), >=1 novel condition (different
mover position or board phase); PERIODIC: >=1 on-phase and >=1 off-phase check spanning >=2
periods, timing target exact-step; STOCHASTIC: one 20-step window scored by the central 90%
predictive interval (low power acknowledged: such operators can only reach VALIDATED-LOW-POWER
and are excluded from planner use). Pass = >=3/4 correct AND zero control failures ->
VALIDATED. Fail -> DEMOTED (family reopened). FALSE PROMOTION := promoted operator that fails
validation, or a validated operator contradicted >=2x on definite predictions.
Post-hoc audit for the experiment metric (fully source-free, uses F49 determinism): scripted
replay from fresh resets runs each VALIDATED operator's trigger and matched control n=3 each;
AUDIT-SPURIOUS := trigger and control outcomes indistinguishable. Circularity is excluded
structurally: validation trials are flagged before execution and never enter promotion
posteriors.

## 4. Purposeful-action bridge: verified-reachability frontier

State signature sigma = (mover cell quantised to step lattice) + (state variable per
VALIDATED operator's effect: toggle parity / counter value / presence). Operator graph:
edges = movement macros (existing BFS, cost=path length) + VALIDATED operators (cost =
travel-to-trigger + 1, effect = predicted signature delta). Candidate targets = signatures
predicted reachable via >=1 validated operator but never yet observed (the frontier of the
VERIFIED controlled set), ranked by (persistent-effect weight, compositional depth - states
needing operator COMBINATIONS rank higher, cost ascending). Execute: forward search depth<=4
-> compile to a bounded F59 program -> per-step verification; level-up/death/new-effect abort
and re-enter identification. Rationale (stated bet, not smuggled semantics): hidden goals in
these games plausibly correlate with novel PERSISTENT controlled states; the agent seeks
exactly the states only its verified operators can cause (empowerment-style generic prior).
GoalAgent's semantic scheduler/goal vocabulary: DISCARDED. Reused: Refs, denoiser (observer
only - attribution authority moves to the hypothesis engine), BFS/movement, F59 executor,
F55 progress clock (cycles targets when nothing converts).

## 5. LLM interface (reserved, DISABLED in v1)

Schema-validated proposals only: {"effect": <known id>, "form": <closed set>, "params": ...}
and candidate targets as signature deltas. Any valid proposal enters as one LIVE hypothesis
at standard prior; the evidence engine alone updates/promotes/demotes. Free text, new
predicates, overrides: rejected by schema. The F57-F60 failure (narrative confidence
outrunning evidence) is structurally impossible: the LLM has no write access to weights or
status.

## 6. Provenance audit (repo-verified)

Scan artifacts (goal2_scan/clickG_scan/nav_transfer2) exist for EVERY public game - nothing
is evaluation-virgin. Tiers relative to design influence:
- development (excluded): tu93 re86 r11l tn36 cn04 wa30
- quasi-adapted (excluded): F53 audit 7 + F61 five + m0r0/ar25/sp80 (prediction-line design)
- screened/scanned, non-design (cleanest remaining): s5i5, su15, tr87, sk48, bp35, ls20 -
  evaluated in early scans/lanes/F49 screen, but no finding traces any mechanism to their
  failures. FROZEN SET := these six. This is the best provenance still available and is
  labelled honestly as weak-clean, not held-out.

## 7. Decisive experiment

Arms: CID-v1 vs frozen F55 manager (HEAD, flags off). Frozen six games, seed 0, 1000
actions/game, traces+recordings on. One implementation; bugfix-only rerun; no game-specific
patches; no post-result grammar additions; no submission. Dev-suite regression NOT required
(CID is a replacement architecture, not a GoalAgent change) but the frozen 625b485 artifact
stays untouched.

## 8. Pre-registered gates

GO: zero AUDIT-SPURIOUS validated operators across the set AND on >=2 games the CID planner
reaches >=1 signature absent from the baseline's entire 1000-action trace (or level progress
the baseline lacks) AND the advantage is attributable to discrimination (CID discriminating-
trial count >=3x the baseline's incidental discriminations at equal budget).
PROMISING: zero AUDIT-SPURIOUS AND median actions-to-first-VALIDATED operator <= 0.5x the
baseline's actions-to-first-repeatable-effect, but no new controlled states.
NO-GO: >=2 AUDIT-SPURIOUS across the set, OR no efficiency advantage, OR the bridge never
executes a multi-operator plan.

## 9. Adversarial dependency table

| dependency | class |
|---|---|
| persistent object identity | acceptable: Refs + VOID-on-ambiguity (uncertainty -> abstention); churn-heavy games degrade to fewer trials (removable) |
| real no-op | not required: matched control = known-inert action / effect-orthogonal key; early bootstrap gap acceptable |
| stationarity | assumed within a level; operators re-validated cheaply after level-up (acceptable) |
| resets | used as phase-reset instrument, cost-modelled; games always allow RESET (acceptable) |
| determinism | not required (STOCHASTIC template) but raises validation power; ARC public games deterministic per F49 (acceptable) |
| threshold tuning | constants fixed above; touching them mid-phase = stop-rule trigger (binding) |
| exhaustive enumeration | closed 4-form template; state-CONDITIONED mechanisms fall to STOCHASTIC-LOW-POWER and go unused - coverage limitation, not correctness (removable in a future phase, not v1) |
| knowing what matters | not needed for identification; exploitation uses the stated empowerment prior - the experiment's explicit bet |
None fatal.

## 10. Rabbit-hole stop (binding)

Terminate the phase if ANY: game-specific hypothesis predicate added; a dev-game failure
motivates a new template; two successive changes are threshold/confidence tuning; the learner
validates operators but the bridge produces no purposeful behaviour after the single
experiment; the validation protocol cannot separate spurious from reliable operators.
No second architecture iteration unless the experiment returns PROMISING or GO.

## 11. Recommendation: IMPLEMENT SINGLE CAUSAL-ID EXPERIMENT
The previously flagged research gap (cheap EIG approximation) dissolved under design: with
<=6 hypotheses per family and binary outcomes, EXACT myopic EIG is trivially computable.
No external research remains that would change v1.
