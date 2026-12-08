# Positioning — what we claim, and why anyone else should care

Companion to `PRD-v2_world-model-in-weights.md`. This is the "why", in plain words, for the
paper's framing and for explaining the project to someone who has not been following it.

---

## The claim, in one sentence

> You do not need a giant paid AI over the internet to work out how a new game behaves. A small
> model on one desktop machine can learn the rules by playing — and it works better to put what
> it learns **inside the model** than to keep re-reading it in the prompt.

---

## Why this is interesting beyond the competition

**1. Everyone is doing it the other way, and nobody has checked the alternative.**
Every system that has cracked these games has the AI *write out* the rules as a small program,
then re-read that program before every move. We test the opposite branch — let the model absorb
the rules instead. A genuine fork in the road that nobody has taken.

**1b. Update 2026-08-21 — the public games are now perfectly solved.** NVIDIA AVO reached
100.00 on the public set using Claude Opus 5 inside an agent architecture. It uses **no weight
updates at all**, so it does not test our question — but it does mean we must be plain in the
paper that we are not competing for a leaderboard position. Note also that the same model scores
**~30% without the scaffolding**: on this benchmark the agent loop closes more of the gap than
the model does. Our contribution is about *where the knowledge lives* and *what can run
offline*, not about topping a table. See F21.

**2. The current approach has a cost problem that worsens the longer you play.**
The leading system used 660 million words of model output and $654 for a single pass at 25
games, because the history is re-read on every move. Something learned into the model is not
re-read — it is simply there. If that works, the shape of the cost curve changes.

**3. It is the only kind of entry the contest can actually run.**
The judging computer has no internet, so every system at the top of the public tables is
ineligible for the Kaggle competition. Anyone who genuinely wants to enter needs the offline
approach, and nobody has published whether it is viable.

**4. The underlying question is much bigger than a puzzle game.**
When any agent meets an unfamiliar environment — a website, a robot's workspace, a new tool —
should what it learns go into its short-term memory or into itself? Live question in robotics
and web agents. This benchmark is an unusually clean place to answer it.

**5. Anyone can reproduce it.** Free open-weight model, one machine, no API bill, against
systems costing hundreds of dollars per run.

**6. A negative result is still worth publishing.** Nobody currently knows whether this branch
works. "We tried it, here is exactly where it breaks, and here is the measurement setup so you
can check" is a real contribution — and given results so far only tie a trivial baseline, that
outcome is entirely live.

---

## How model size gets chosen (and a caution)

**The 2B is a stopwatch decision, not a scientific one.** It is the smallest thing that can show
whether the idea works at all, so an experiment takes 40 minutes instead of half a day. Nothing
more is implied by it.

**"4B because NVIDIA used 4B" would be copying without the reason.** NVIDIA won ARC Prize 2025
with test-time training on a 4B model — but on a *different* benchmark: static puzzles, not
interactive games. What that result actually tells us is more useful than the number:
**test-time training let a small model beat far larger ones on ARC-style problems.** That is
evidence the *approach* does not need scale. It is not a prescription that 4B is the right size.

**So the measurement chooses.** Run 2B / 4B / 9B / 27B on the same task and find where it starts
working. That ladder is itself one of the paper's results — "how much model does this need?" —
and it is PRD week 4.

**Subject to a hard practical constraint:** the competition's computer must *train and play*
within a time limit. A bigger model may predict better and still lose overall by being too slow
to finish. Expect 4B loosely; commit to nothing until measured.

---

## How this maps to the prize's judging criteria

The paper prize scores six things. Where we intend to earn marks:

| criterion | our angle |
|---|---|
| **Novelty** | The branch nobody took. Verified open as of 2026-08-19. |
| **Progress** ("does this help anyone reach 85%?") | If the offline branch works, it changes who can do this research at all. If it fails, it saves everyone else the attempt. |
| **Theory** ("*why* it works, not how") | The three-arm design isolates knowledge from formatting and from context length. |
| **Universality** | Context-vs-weights is a general agent question, not an ARC one. |
| **Completeness** | Everything runs offline on one box and is reproducible. |
| **Accuracy** (leaderboard) | Our weakest column, and knowingly so. Scope is prediction first; playing well is upside. |
