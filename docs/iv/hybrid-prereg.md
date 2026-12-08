# Proactive-hybrid preregistration (2026-09-04)

Committed BEFORE any hybrid run. Mandate: smallest proactive-hybrid
controller — deterministic scientist (CONS) → packet → sparse gpt-oss:120b
judgement → deterministic execution. Central hypothesis: at genuine decision
bottlenecks, an automatically assembled packet given to gpt-oss chooses
useful next experiments/subgoals often enough to convert CONS's local
mechanism discovery into deeper progress.

## Architecture (frozen)

- Substrate: frozen `cons.py` canonical config, unmodified mechanisms. Thin
  layer: `scripts/scientific_packet.py` (packet + candidate generation over
  a ConsAgent), `scripts/hybrid_controller.py` (HybridAgent subclass +
  model call + directive execution + ledger), `scripts/hybrid_eval.py`.
- TRIGGERS (2, the smallest useful set): T1 STUCK — the voluntary-reset
  decision point (stall reached, holds exhausted); T2 UNRESOLVED — a ledger
  candidate hits its trial target without resolution. Cooldown ≥60 env
  actions between calls; hard cap 10 calls/run. No calls for navigation,
  certification, or routine cycling.
- PACKET (deterministic, proactive; ≤ ~450 words): STATE, EVENT, CONTRAST
  (success vs stored-null contexts for the top candidates), COUNTEREXAMPLES
  (screen/resolved rejections), REMOTE (top actuator attributions), CONTROL
  (producers + actuated), REACHABILITY (entry conditions), PROGRESS
  (persistent vars off start; unexplored-region notes), OPTIONS (certified/
  accepted + rough costs), CANDIDATES (2–5, deterministically generated and
  ordered), OPEN QUESTION (one decision).
- CANDIDATES generated deterministically from: top ledger hypotheses (incl.
  parked), adopted conditional gates × standing persistent progress,
  all-null "unexplained unique object" interactions with their untested
  contexts, composition targets to unvisited abstract states, reset-replay.
  Model may answer OTHER only with a motivating observation.
- MODEL OUTPUT (strict): DECISION / GOAL / WHY (≤3 sentences) / REJECT /
  STOP CONDITION. No chain-of-thought requested (native thinking allowed).
- AUTHORITY: the model chooses where to look. DECISION maps to a bounded
  DIRECTIVE (wake+pin a ledger candidate; cross a named gate and explore
  beyond; targeted interaction under a named context; reset) that expires on
  its stop condition or 80 actions. REJECT maps to sleep/deprioritisation
  ONLY — never to resolved/false; all evidence, screening, certification and
  falsification remain deterministic and authoritative. Malformed or
  ungrounded OTHER answers are logged and ignored (CONS default proceeds).

## Diagnostics (frozen) — with an honest fairness note

The mandated list (CondPassage, RemoteToggle, dc22, V8/V9-style) is not
discriminating for CONS-vs-hybrid: frozen CONS already SOLVES CondPassage
(~163), RemoteToggle (~204) and the V9-style ChainLevel (~1,124), and dc22
requires click actions outside CONS's actuator space (adding clicks is a
substrate extension, out of scope for a thin bridge; recorded as a gap, not
shoehorned). The discriminating set therefore is:

- D1 `ChainLevel2` (ChainLevel WIN_LEVELS=2): CONS's recorded OPEN FAILURE
  (0 levels @8,000 — deliberate cross-level reassembly under parity lock).
- D2 `DecoyForest` (new mock, generic mechanics, authored now): four
  rare-write decoy tiles with no downstream references + one persistent
  latch that opens a never-yet-entered gate to the target; deterministic
  scoring cannot cheaply distinguish the five before spending trial budget
  on each — a pure progress-judgement stress.
- D3/D4 no-regression: CondPassage and RemoteToggle — the hybrid must not
  be materially worse than CONS (and should fire ≤1 call there, ideally 0).
Budgets: 8,000 (D1), 2,000 (D2), 400 (D3/D4); identical for both arms.
Ground truth used only for post-run grading.

## Comparison and bars (frozen)

CONS vs CONS+gpt-oss on all four (CONS cells reused from committed gate runs
where identical). Optional cheap tier: CONS+qwen packets only if trivially
runnable afterwards. Early stop: if the hybrid shows no action-relevant
improvement on BOTH D1 and D2, stop and reject. Success requires one of:
BREAKTHROUGH A — hybrid solves ≥2 diagnostics CONS does not (only D1+D2
qualify); BREAKTHROUGH B — across ≥3: substantially deeper progress, correct
high-value selections, ≥2× fewer wasted actions, no unsupported model claim
affecting execution. AND: ≤10 calls/diagnostic; deterministic authority
intact; zero new mechanism types. Model-value ledger: every call records
trigger, packet, choice, CONS-counterfactual (what the deterministic policy
would have done), outcome class (HIGH VALUE / NEUTRAL / HARMFUL). Packet
ablation (one run, F60-style briefing) only if the hybrid succeeds.

## Bans (frozen)

No workbench recreation (no model tools/scratchpad/memory/navigation), no
new deterministic mechanism types, no steering, no blind games this phase.
