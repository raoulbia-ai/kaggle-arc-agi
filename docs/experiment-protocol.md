# Experiment protocol — splits, leakage and the traps we already fell into

**Read this before designing any new train/test split.** Every rule below exists because
something went wrong first. Companion to `PRD-v2_world-model-in-weights.md`.

---

## 1. The one advantage we must not waste

Our evaluation data is **renewable**. Recording a fresh 400-step playthrough is model-free and
takes under a second — 18 of them were generated in the time it takes to read a paragraph.

```
OPERATION_MODE=OFFLINE  record_episode(arc, game, steps=400, seed=N)
```

This is unusual and valuable. Fixed benchmarks wear out because everyone tunes against the same
test set forever. **We can mint a clean one on demand.** If there is ever doubt about whether a
test set has been over-used, the correct response is to generate new seeds, not to argue about
it. This is worth stating in the paper.

---

## 2. Two different things are called "leakage". Keep them apart.

### 2a. Model-level leakage — the model saw the answers
Prevented structurally:
- **Split by time, never shuffle.** Train on the early game, test on the later game. Shuffling
  would put near-identical neighbouring frames on both sides and inflate everything.
- **Swapping models is NOT leakage.** Each model trains from scratch on the same early portion
  and is tested on the same unseen later portion. Comparing 2B/4B/9B/27B on identical questions
  is exactly right — same questions is what makes it a fair comparison.

### 2b. Researcher-level contamination — *we* saw the answers, repeatedly
This is the dangerous one because nobody cheats and nothing looks wrong. Each time we score
against the same held-out questions, adjust something (epochs, learning rate, prompt shape,
model size, game choice) and score again, the winning configuration fits the quirks of those
particular questions a little more. The final number reads better than the truth.

**Rule — seed roles:**

| seed | role | usage |
|---|---|---|
| **1** | workbench | tune, compare, iterate freely. **Its numbers never get reported.** |
| **2, 3** | frozen | run **once**, at the end, config already locked. This is the reported number. |
| 4+ | reserve | mint fresh if a set is suspected of being worn out |

A number is contaminated by *what it was used for*, not by who looked at it. Using seed 1 to
choose between two options is fine. Using seed 1 to choose and then quoting that same number as
the result is not.

**Precedent:** F10 was written up as a finding from a single 40-point fit and had to be
corrected the same day when more data flipped its sign (+0.345 → −0.180). F12 then showed
single-seed results swinging by ±0.4 on the same game. **Certification requires the worst seed
to pass, not the average.**

---

## 3. Traps already hit — check for each one before trusting a number

### 3a. Majority-class collapse (hit 2026-08-19, PoC run 2)
Where most correct answers are "nothing happened", a model minimises its error by *always*
saying that. It then scores **exactly** the do-nothing baseline while having learned nothing —
and against a weaker arm it looks like a huge win.

Observed: trained model predicted empty for **40/40** questions, scored 0.6000, the
predict-nothing floor was 0.6000, and on the 16 questions where something really changed it
scored **0.0000**. The apparent "+0.525 over in-context" was pure artefact.

- **Score only on cases where something actually changed**, and score the floors the same way.
- **Print the share of empty predictions** and warn when it exceeds 95%.
- **Prefer games where nothing is silent** (re86 is 0% silent) — collapse becomes impossible.

### 3b. Base rates (F7)
A model looks accurate by always guessing the common answer. Every metric must be quoted
against a model-free floor computed on the same cases.

**Two floors, always:**
- *predict-nothing* — say nothing ever changes
- *replay-last-effect* — repeat whatever this action did last time

If the model cannot beat both, it has learned nothing worth having. A game where
*replay-last-effect* already wins is a lookup table and must be dropped.

### 3c. Output format masquerading as knowledge (hit 2026-08-19, PoC run 1)
The untrained model scored 0.0000 with **0% parseable output** — it was not wrong, it was
babbling in the wrong shape. Training then taught it the format, and the resulting "improvement"
was mostly formatting, not understanding.

- **The in-context arm (B) is mandatory.** Compare trained-in against the same examples placed
  in the prompt, so both sides know the format and only knowledge differs.
- Always report the parse rate next to the score.

### 3d. Instrument settings leaking into metrics (F13, F14)
A response-format switch changed measured "disagreement" by 3× (1.062 vs 0.327 on identical
data). A pre-flight measured a configuration that never ran.

- **Every result row records** model, arm, seed, encoding version, border, LoRA settings, epochs.
- Any setting that affects a metric is applied in **exactly one place** in the code.
- Cost checks must run with the **same settings as the real run**.

### 3e. Non-game content in the target (F15)
Rings 0–1 of every frame carry a status display that ticks independently of the board. On some
games **98% of transitions changed only border cells**. Left in, a model learns a counter and
scores well for it.

- Border policy lives in one function (`transition_delta`), so no two parts of the system can
  disagree about what counts as a change.

---

## 4. Pre-run checklist

Before any run that will be quoted:

- [ ] Split is by time, not shuffled
- [ ] Seed role is correct — is this the workbench or a frozen seed?
- [ ] Both model-free floors computed, on the same restricted cases as the model
- [ ] Scoring restricted to cases where something actually changed
- [ ] Empty-prediction rate reported; collapse warning armed
- [ ] Parse rate reported alongside the score
- [ ] In-context control arm included, not just cold vs trained
- [ ] Every setting recorded in the result file
- [ ] Games certified on this exact target (not a previous one)
- [ ] Claim labelled provisional until the frozen seeds agree

---

## 5. Current state (2026-08-19)

- Data: 400-step recordings, seeds 1–3, for re86 / s5i5 / ls20 / tr87 / cn04 / wa30.
- Split in use: first 359 transitions train, **last 40** test, never shuffled.
- Seed 1 is the workbench and has been iterated on. **Seeds 2 and 3 are untouched.**
- Best result so far (re86, Qwen3.5-2B, seed 1): trained-in 0.1302 vs in-context 0.0521 vs
  floor 0.1233. Beats the in-context control 2.5×; only ties the trivial floor. Provisional.
