# IV-1 pre-registration — gates, budgets, verdicts

*2026-09-02. DRAFT — numbers below freeze at user approval, before any real-game action.
Companion to `docs/iv/design-spec.md`. Applied verbatim; no reinterpretation after results.*

## Frozen constants

| constant | value |
|---|---|
| preflight script | 60 fixed actions, replayed 2×, byte-compare all frames |
| twin horizon h | 3 default; 10 escalated (only if h=3 diff empty) |
| scope adoption bar n_min | ≥8 tested states per condition side, 0 counterexamples |
| permutation control | ≥200 label permutations; adopt only if p < 0.05 |
| validation | ≥4 withheld sequential predictions, all correct (F62 discipline) |
| per-game budget (all phases) | 4,000 total actions — resets, replays, padding all count |
| dev games (adaptation allowed) | dc22, re86, tu93 |
| frozen comparison games | sb26, lf52, ft09, sp80 (F53 taxonomy games; no adaptation) |
| comparison arms | v0-capped; frozen F55 manager (625b485, flags off) @ same 4,000 |

## Order of operations (hard sequence)

1. Mocks: all four (`MockOneWay`, F60-dilemma, conditional-toggle, nondeterministic)
   pass deterministically. **No real-game action before this.**
2. Preflight on dev + frozen games; table committed. NONDET games excluded.
3. IV-1a: single dev game (dc22), one run + bugfix-only rerun.
4. Gate A evaluated. If A-GO: IV-1b on remaining dev games, then the frozen four.
5. Gates B and C evaluated. Verdict declared. Report; no follow-on without approval.

## Gates

**Gate A — mechanism gate (dc22, 4k actions):**
≥5 VALIDATED operators, of which ≥1 is a *scoped* (conditional) operator that passed the
permutation control. dc22's colour-8 lever (F56: state-dependent toggle) is the known
target; discovering *it specifically* is not required, but zero validated conditional
operators on the game where v1 proved one exists = **A-NO-GO**.

**Gate B — breadth gate (frozen four, 4k each):**
VALIDATED operators > 0 on ≥3 of 4 games, and ≥1 conditional operator passing permutation
control on ≥2 games. (CID-v1 baseline: zero CAUSED operators anywhere.)

**Gate C — play gate (frozen four, matched 4k, level counts):**
IV-1 levels ≥ frozen-F55-arm levels in aggregate, and ≥ v0-capped in aggregate.

## Verdicts (exactly one)

- **IV1-GO**: A, B and C all pass → next mandate discussion (scaling / submission needs
  fresh explicit approval).
- **IV1-PARTIAL**: A and B pass, C fails → interventional identification works but does
  not convert to play at this budget; line pauses for a written judgement pass before any
  continuation.
- **IV1-NO-GO**: A fails, or B fails after A passes → close the line; findings F64+;
  return to consolidation (paper).

## Stop rules (binding, as v1)

- One implementation + one bugfix-only rerun per phase; defective runs killed at first
  confirmed defect (by PID), fixed, re-run; partial logs kept as `_defective`.
- No gate reinterpretation, no post-result threshold moves, no added features mid-phase.
- Design failures count as evidence (BUG vs DESIGN FAILURE distinction maintained).
- If experiment cost (§11 risk 1) exhausts the 4k budget before ≥10 twin families
  complete on dc22, stop and report "interventional learning unaffordable at this
  budget" against Gate A rather than raising the budget.

## Accounting invariants

- Every environment action (RESET included) increments the one budget counter.
- All twin data, operator stores, preflight tables and permutation traces are persisted
  under `results/iv/` (save-artefacts rule).
- Non-oracle boundary unchanged: no game source, no game-ID branches, no source-derived
  constants.
