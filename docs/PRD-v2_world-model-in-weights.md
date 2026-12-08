# PRD v2 — Learning the game into the weights

> **SUPERSEDED 2026-08-21** by [`PRD-v3_object-level-dynamics.md`](PRD-v3_object-level-dynamics.md) — see `review-2026-08-21.md`. Boundary: tag `v2-raw-delta-retired`.

**Status:** superseded · **Created:** 2026-08-19 · **Supersedes:** `ARC-2026_PRD.md`
**Boundary:** everything before git tag `v1-disagreement-retired` belongs to the old plan.

---

## 1. What we are doing, in plain words

ARC-AGI-3 drops a program into a little video game nobody has seen before. No rules, no
instructions, no stated goal. It has to work out how the game behaves by pressing buttons and
watching what happens, then win — in as few moves as a human would take.

Everyone who has cracked it does the same thing: point a very large paid AI model at the game
over the internet, and have it **write a small computer program** describing the game's rules.
That program is the "world model" — it can be run forward to ask "if I press left, what
happens?"

Two things make that route unavailable to us:

1. **The competition's judging computer has no internet.** Every leading system calls a paid
   model over the network, so none of them can actually be entered into the Kaggle contest at
   all. They appear on a different scoreboard. Any real entry must run entirely offline on one
   machine.
2. **We have one machine and a free model.** Which is the same constraint, arrived at from the
   other direction.

**Our idea:** instead of the model *writing down* the rules, let the model **learn** them —
actually adjust the model itself, while it plays, from what it just saw happen. The rules end
up inside the model rather than in a text file it has to keep re-reading.

Nobody has tried this on this benchmark. And it happens to be how this family of competitions
has actually been won twice before, both times by small models.

---

## 2. Why this is worth doing now

Checked on 2026-08-19, not assumed:

- **The public games are already solved.** Best systems score 99–100%. Building a better
  conventional agent is pointless.
- **The winners cost real money.** The leading one used 660 million words of model output and
  $654 for a single pass at 25 games.
- **They are all ineligible for Kaggle** (no internet at judging time). This is the key
  strategic fact: an offline free model is not our budget compromise, it is the only kind of
  entry the contest can run.
- **The one paper doing something similar** (adjusting a model's weights mid-task, July 2026)
  works on household-chore and software-bug benchmarks, not this one — and says outright that
  it adapts *behaviour*, not *how the environment works*. The gap is real.
- **Adjusting weights at test time is allowed.** Verified in the rules: the restriction is on
  internet access, not on training.

---

## 3. The claim we intend to test

> A program facing a game it has never seen can learn how that game behaves **into the model's
> own weights**, from its own play, rather than into a written program or a growing block of
> text it must re-read every move.

Success is not "we win the competition." Success is a clean, honest answer to whether this
works, with the controls to prove it.

---

## 4. Scope

**In scope**
- Predicting what changes on the board after an action (the core measurement).
- Three-way comparison: untrained model / model shown examples as text / model with rules
  trained into it.
- A model-size ladder, to find where this starts working.
- A Kaggle entry that runs offline (required for the paper track; need not score well).

**Not in scope (for now)**
- Beating anyone on a leaderboard.
- Actually playing well. Playing is a *second* phase, attempted only if prediction works.
- Anything requiring a paid model at judging time.

**Explicit non-goal:** rescuing the old research question. It is closed.

---

## 5. Clean break from the retired work

The old idea asked whether a model's *disagreement with itself* signals when to stop exploring.
It does not. That line is closed, but its code is still in the repository and must not be
mistaken for current work.

**R5.1** — Retired modules move to `legacy/` untouched, not deleted: `selector.py`,
`paired_probe.py`, `experiment.py`, `baseline_agent.py`, and the scripts that drive them
(`run_probe_replay.py`, `run_paired_probe.py`, `run_cell.py`, `analyze_cells.py`,
`calibration_battery.py`, `run_selector_test.py`, `ladder_*.sh`, `oracle_check.py`,
`screen_games.py`, `confirm_games.py`).

**R5.2** — Kept and actively used: `encoding.py` (new), `probe_record.py::record_episode` (the
model-free game recorder), `metrics.py`, `rendering.py`, `preflight.py`, and the `submission/`
packaging that already produced a scored entry.

**R5.3** — Old result files move to `results/legacy/`. They were produced with a different
question, a different output format and a different border policy. **No new analysis may read
them.**

**R5.4** — `docs/findings.md` is history and stays as it is, retractions included. New findings
continue the same numbering. `LOOP_GOAL.md` and the old PRD get a header marking them
superseded.

**R5.5** — `legacy/` is excluded from linting and imports. Nothing in the new pipeline may
import from it.

---

## 6. Requirements

Numbered so each one can be checked off. "Testable" means there is a command that passes or
fails.

### R1 — Board encoding
- **R1.1** A board must convert to compact text and back **exactly**, with no loss.
- **R1.2** A change between two boards must convert to text and back exactly, and re-applying
  it must reproduce the next board bit-for-bit.
- **R1.3** The status display around the board edge is excluded, in exactly one place in the
  code, so no two parts of the system can disagree about what counts as a change.
- **R1.4** The encoding carries a version string recorded in every result.
- *Status:* **met** — verified across 11,856 boards and 11,746 changes.

### R2 — Choosing which games to use
- **R2.1** A game qualifies only if something actually changes often enough to measure.
- **R2.2** A game is rejected if a dumb baseline already solves it — specifically "replay
  whatever this button did last time." If that works, the game is a lookup table with nothing
  to learn.
- **R2.3** Certification requires **three separate playthroughs, and the worst one must pass.**
  Averages hide games that only sometimes work.
- **R2.4** No GPU time may be spent on a game that has not passed. This screening is free.
- *Status:* **met** — three-playthrough certification done, worst playthrough deciding: 17 of 25.
  Verdicts disagreed across playthroughs on r11l, sb26, tn36; all fall outside the certified set.

### R3 — Learning the rules into the model
- **R3.1** Training data is the program's own play — no human labelling, no answer key.
- **R3.2** Training uses only what happened *earlier* in the game than what it is tested on.
- **R3.3** Every training run records model, settings, data size and duration alongside results.
- **R3.4** Runs on our machine and inside the competition's judging container.

### R4 — The comparison (the heart of the paper)
Three arms, same data, same games, same measurements:

| arm | where the rules live |
|---|---|
| **A** | nowhere — the model is asked cold |
| **B** | in the text prompt, as worked examples |
| **C** | in the model's weights |

- **R4.1** Arm B is mandatory. It is what the entire field currently does, and without it "we
  trained the model" proves nothing.
- **R4.2** Scoring counts individual changed cells, not a single yes/no. A yes/no target is what
  made the previous attempt unmeasurable.
- **R4.3** Every number is reported with its spread across at least three playthroughs.
- **R4.4** Cost per prediction is reported alongside accuracy — efficiency is the axis the field
  now competes on.

### R5 — Result hygiene
- **R5.6** Every result row records the model, arm, playthrough, encoding version and training
  settings. Two false findings came from a setting quietly changing what a number meant.
- **R5.7** Before any long run, a short timing check measures the real cost — **using the same
  settings the run will use.**
  - *Status:* **unimplemented.** `preflight.py` measured the retired vLLM pipeline and moved to
    `legacy/`. Needs replacing for the training pipeline before the next sweep.
- **R5.8** Any claim that survives fewer than three playthroughs is labelled provisional.

### R6 — Competition entry
- **R6.1** Runs offline with the model bundled alongside it.
- **R6.2** Finishes inside the judging time limit — measured in week 1, not discovered in week 5.
  - *Status:* **measured, not met.** 9 h / 110 games = 295 s per game; one pass over the training
    data costs 380 s and the configuration that works costs 3803 s. See `runtime-budget.md`.
- **R6.3** Degrades gracefully: if training fails, it still plays and still returns a score.
- **R6.4** **Every training run reports its wall-clock cost** — seconds per training example and
  the projected seconds per game — beside its score. A score quoted without its cost is not a
  result, because the clock is now the binding constraint, not accuracy. *(Extends R4.4, which
  covered prediction cost only.)*
  - *Status:* not implemented.
- **R6.5** **Align with the GB10 reference configuration before any further experiments.**
  Measured: we run at **1,270 tokens/sec**; NVIDIA publish **53,658 tokens/sec** for LoRA on an
  8B model on this same box — 42x, on a model twice the size. The reference config for a GB10 is
  batch 4 + gradient accumulation 8 + **gradient checkpointing on**; we run batch 1 with
  checkpointing off and OOM at batch 4, which is precisely what checkpointing fixes. The machine
  is bandwidth-bound at 273 GB/s, and batch 1 re-reads every weight for every example.
  See `runtime-budget.md`.
- **R6.5b** **Batched training must be implemented and measured before any model-size work.**
  Today every example is processed alone, on hardware built for parallelism, with short
  sequences (~278 tokens) — the largest unexploited lever by a distance. Until it is measured,
  a ladder result cannot distinguish "this model is too slow" from "we never used the hardware
  properly".
  - *Status:* not started. **Blocks the model-size ladder.**
- **R6.6** **A rung that misses the per-game budget is a negative result, not a win.** The ladder
  reports score *and* projected per-game time; the recommended configuration must satisfy both.
  Otherwise the paper recommends something that cannot be entered.

---

## 7. Go / no-go gates

Each gate is a decision point where we continue or stop. Stopping is a real option.

| gate | test | status |
|---|---|---|
| **G1** | Encoding is exactly reversible on every recorded board | **passed** |
| **G2** | At least 6 games certified across three playthroughs | **passed** — 17 of 25 (`certify_games.py`, seeds 1-3) |
| **G3** | **Proof of life:** on one game, training the rules in beats the untrained model by more than the spread between playthroughs | not started |
| **G4** | **The real test:** trained-in beats shown-as-text, on accuracy or on cost | not started |
| **G5** | Entry runs offline inside the time limit | **not met, measured** — 12.9x over the 295 s/game budget (`runtime-budget.md`) |

**G3 is the kill switch.** If training the rules in does not beat leaving them out, on one
game, the idea is wrong and we stop in week 1 rather than week 5.

---

## 8. Milestones

| week | deliverable |
|---|---|
| 1 | legacy split ✔; three-playthrough certification ✔ (**G2**); training environment ✔; **G3 attempted** ✔; runtime budget measured ✔ (**G5 quantified**) |
| 2 | **batched training (R6.5)** + replacement cost check (R5.7); three-arm comparison, 3 games, 3 playthroughs (**G4**) |
| 3 | full certified game set; spread reported on everything; time reported beside every score (R6.4) |
| 4 | model-size ladder — **scored on accuracy AND per-game time** (R6.6); blocked until R6.5 lands |
| 5 | Kaggle entry (**G5**) |
| 6+ | paper |

**Re-ordered 2026-08-20 after F17.** Batching moved ahead of the ladder: at 12.9× over the
per-game budget, a ladder run today would measure our failure to use the hardware rather than
any property of model size. R5.7 lost its implementation in the legacy split and must be
rebuilt in the same week, since it is what stops a sweep being costed against settings it never
used (F13, F14).

Paper track deadline ≈ 9 Nov. The 30 Sept competition milestone is explicitly **not** a target.

---

## 9. Risks

| # | risk | handling |
|---|---|---|
| 1 | Predicting well does not translate into playing well | Prediction is reported as its own result and stands alone |
| 2 | Training data comes from clumsy random play, so it may not resemble skilled play | Testing on *later* parts of the game measures this instead of hiding it |
| 3 | The judging computer's time limit may not fit training | Measured in week 1 |
| 4 | Our hardware is new; training libraries may not support it | Use the plainest possible training method, nothing exotic |
| 5 | Someone publishes this first | Field went from "unsolved" to "solved" in five months. Re-check monthly and before writing |
| 6 | We fool ourselves again | Every gate has a stated failure condition agreed *before* the run |

---

## 10. Glossary

- **Finding / "F12"** — numbered entries in `docs/findings.md`, our running log of what we
  learned, including things we got wrong and retracted.
- **Delta** — the list of board cells that changed, and what they changed to.
- **Arm** — one condition in an experiment, so conditions can be compared fairly.
- **Playthrough / seed** — one run of a game from a fixed starting point, repeatable exactly.
- **Trained into the weights** — adjusting the model itself, as opposed to putting information
  in its prompt.
- **Baseline** — a deliberately dumb method. If it matches our method, our method is worthless.
- **Headroom** — the gap between the dumb baseline and perfect. No headroom means nothing to
  learn.
