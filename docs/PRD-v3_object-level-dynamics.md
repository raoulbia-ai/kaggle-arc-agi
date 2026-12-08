# PRD v3 — Object-level dynamics, learned into the weights

**Status:** approved for execution · **Created:** 2026-08-21 · **Supersedes:** `PRD-v2_world-model-in-weights.md`
**Boundary:** everything before git tag `v2-raw-delta-retired` belongs to the v2 formulation.
**Why it exists:** `review-2026-08-21.md`.

---

## 1. In plain words

ARC-AGI-3 drops a program into an unseen video game with no rules and no instructions. We want to
know **where the rules should live** once the program has worked them out: written as code (what
every leading system does, and what needs a frontier model over the internet), held in the prompt,
or **learned into the model's own weights**. Only the last two can run on the offline machine the
competition judges on, and nobody has tested the third.

v2 tested it by showing a small model the whole board as compressed text and asking for every
changed cell. Twelve fair attempts never reliably beat a five-line baseline. The audit showed why:
we were asking one small model to **see** the board, **reason** about the rule, and **draw** the
result, all at once, from 359 examples. Only the middle job needs learning.

**v3 splits the job.** Finding objects on the board and drawing them back are done by ordinary
code — deterministic, instant, no learning. The model is asked only the small question in the
middle: *this object is here, this button was pressed — where is it now?* That is the rule. That
is what gets learned into the weights, and that is what gets compared against holding it in the
prompt.

And before any ARC game: **a toy game we wrote ourselves**, so we know the rules and can tell
"the method failed" from "the game is hard".

---

## 2. The claim

> Given object-level observations, a small open-weight model can learn a novel environment's
> dynamics **into its weights** from its own interaction data, and this beats keeping the same
> observations **in the prompt** — on accuracy, on cost, or both — inside the competition's
> offline, per-game time budget.

Falsifiable at every gate below. Novelty re-verified 2026-08-21 (F21): AVO and all leaders keep
the world model in code or context with frozen weights, on API models that cannot enter Kaggle.

---

## 3. Scope

**In:** prediction of dynamics. Three arms, certified games, seed discipline, cost beside score.
**Out until G3 passes:** playing the game. The Kaggle entry exists for eligibility; it need not score.
**Out entirely:** the v2 pipeline. No further tuning of it.

---

## 4. The decomposition

```
board (64x64)  --perception-->  objects  --[A|B|C]-->  objects'  --render-->  changed cells
                 model-free                 the only                 model-free
                                            learned step
```

| stage | what it does | who does it | tested how |
|---|---|---|---|
| **Perception** | connected components of non-background colour → list of objects with colour, bounding box, pixel mask, an id stable across frames | code | round-trip: render(perceive(board)) == board, every recorded frame (extends G1) |
| **Dynamics** | `(objects, action) → objects'` as a short text transaction | **the model** | the three arms |
| **Rendering** | `objects' − objects → changed cells` in the v2 delta format | code | same round-trip; `cell_metrics` unchanged |

**Object transaction format** (R1): one line per object that changed, e.g.
`A: (34,21)->(37,21)` or `B: gone` or `C: new colour 9 at (10,4) 3x3`. Small vocabulary, exact
scoring, and the rendering stage turns it back into the v2 cell format so every v2 metric and
floor still applies. Final format fixed by measurement in week 1, recorded in every result row.

---

## 5. The three arms (unchanged in spirit, smaller in size)

| arm | where the rule lives | prompt |
|---|---|---|
| **A** cold | nowhere | objects + action |
| **B** in-context | the prompt | K past transactions + objects + action |
| **C** trained | **the weights** | objects + action, after LoRA on the same transactions |

**Arm B remains mandatory** (v2 R4.1). Repeats: A once + determinism check; B with varied shots;
C with varied training seeds — the policy from `poc_arms.py`, kept.

**Floors, re-derived for object level:** *no-change*; *replay-last-effect* (same action, same
object → same move); and **one new one that v2 lacked: *per-action mean move*** (the average
displacement this button produced in training). If a model cannot beat all three, it has learned
nothing worth having.

---

## 6. Requirements

### R1 — Object representation
- **R1.1** `perceive(board)` and `render(objects)` are exact inverses on every recorded frame (all 17 certified games, three playthroughs).
- **R1.2** Object ids are stable across consecutive frames when an object merely moves; verified on recordings.
- **R1.3** A transaction line is parseable by a grammar; unparseable output is scored 0 and its rate reported.
- **R1.4** The format is versioned (`objfmt1`) and recorded in every result row.

### R2 — Synthetic gate (new; the gate v2 skipped)
- **R2.1** Three toy games with **written-down rules**, generated by us: (a) move-by-3 with walls; (b) move with one pushable block; (c) move with a colour-toggling switch. Each recorded with the existing model-free recorder pattern.
- **R2.2** Per-action mean-move floor, replay floor and no-change floor computed for each.
- **R2.3** **Gate G2s:** arm C beats every floor **and** arm B on all three toy games, worst-of-3 repeats, inside a 5-minute-per-game training budget. **If it cannot learn rules we wrote, stop.**

### R3 — Learning
- **R3.1** Training data is the program's own play; temporal split; no shuffling across the split.
- **R3.2** Every run records model, LoRA config (`lora.py`), steps, tokens seen, seconds, and projected seconds per game (v2 R6.4).
- **R3.3** Prompts are short by construction (target ≤ 150 tokens); measured and recorded.

### R4 — Comparison and hygiene (carried from v2, unchanged)
- R4.1 arm B mandatory · R4.2 cell-level scoring via rendering · R4.3 spread across ≥3 repeats · R4.4 cost beside score · R5.6–R5.8 result hygiene and seed roles (`experiment-protocol.md`).

### R5 — Clean break
- **R5.1** v2 scripts that are superseded move to `legacy/v2-raw-delta/` untouched; `poc_arms.py` is **kept** and generalised (it is the harness).
- **R5.2** Kept and used: `encoding.py`, `batching.py`, `lora.py`, `poc_data.py` (split + floors), `probe_record.py`, `certify_games.py`, `gate_model.py`, `verify_*`.
- **R5.3** Nothing imports from `legacy/` (`verify_no_legacy_imports.sh`).

### R6 — Competition entry
- **R6.1** offline, model bundled · **R6.2** ≤ 295 s per game, *measured in week 1 on the v3 pipeline* · **R6.3** degrades gracefully.

---

## 7. Gates

| gate | test | status |
|---|---|---|
| **G1** | perception/rendering exactly invertible on every recorded frame | **passed** — 27 recordings, 10,800 frames, `verify_objects.py` |
| **G2s** | **synthetic kill switch:** arm C beats all floors and arm B on three toy games, worst repeat, ≤ 5 min/game | **passed** 2026-08-22 — worst 0.950 / 0.925 / 0.750 vs floors 0.700 / 0.633 / 0.467, 266–309 s/game (F23) |
| **G3** | same on **one certified ARC game**, worst repeat | **not passed** on any of ar25 / m0r0 / sp80 / re86 (F25, `decision-2026-08-23.md`) |
| **G4** | three certified games, three playthroughs, spread reported | not started |
| **G5** | entry runs offline inside 295 s/game | not started |

**G2s is the kill switch.** A negative there is a clean, publishable negative result: "a small model
cannot learn even simple object dynamics into its weights from a few hundred interactions" — and we
stop spending on the weights branch.

---

## 8. Milestones

| week (from 2026-08-21) | deliverable |
|---|---|
| **1** | perception + rendering + round-trip (G1); toy games; object-level `poc_arms`; **G2s decided** |
| 2 | G3 on re86; R6.2 measured on v3 |
| 3 | G4 on three games; cost tuned only if G3 passed |
| 4 | full certified set or negative-result write-up |
| 5 | Kaggle entry (G5) |
| 6+ | paper (deadline ≈ 9 Nov) |

---

## 9. Risks

1. **Perception is harder than "connected components"** on some games (overlapping sprites, patterns). Mitigation: G1 is exact round-trip per game; games that fail it are dropped from v3 scope and listed.
2. **Object ids drift** between frames. Mitigation: R1.2 measured; fall back to position-keyed transactions.
3. **The toy games are too easy** and G2s passes trivially. Mitigation: game (c) has hidden state (the switch); floors are reported so an easy pass is visible as such.
4. **Even object-level is too much for a 3B model from ~300 examples.** That is what G2s is for.
5. **Time:** 11 weeks to the paper. Week-1 decision is binding.

---

## 10. Glossary

| term | meaning |
|---|---|
| object / blob | a connected region of one non-background colour |
| transaction | one line describing how one object changed |
| perception / rendering | board → objects, objects → board; both model-free |
| arm A/B/C | cold / rules in the prompt / rules in the weights |
| floor | the score of a rule that involves no model |
| G2s | the synthetic-game kill switch |
