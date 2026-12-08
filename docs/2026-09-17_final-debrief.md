# Final debrief: trying to beat our best score with our own idea

Date: 2026-09-17
Project: ARC Prize 2026 (ARC-AGI-3) on Kaggle
Written in plain language on purpose. The technical log lives in `docs/journal.md`.

---

## 1. The short version

We set out to at least double our best score (1.00) **and** to do it with something of our own, not just by copying
other people's work.

- We doubled the score on paper: our entries scored 2.60, 2.93 and 2.89.
- But that gain came from a player we borrowed. The borrowed player, left completely untouched, scores **3.37**.
- Every change of our own made the score **lower**, not higher.
- We found out exactly why our main idea hurt, and we proved it.
- On the last day we found one promising lead with a large, measured effect. It was not tested on Kaggle before we stopped.

So: the number moved, our contribution did not move it, and the most valuable thing we produced is understanding.

---

## 2. The challenge, and the rules we gave ourselves

**The competition.** An AI has to play 110 small puzzle video games it has never seen before. Nobody tells it the
rules of each game. It has a fixed amount of time per game. The score reflects how many levels it clears.

**How we are allowed to test.** There are 25 practice games anyone can run. The real score comes from 110 hidden
games, and we get **one real attempt per day**. Each real attempt takes 9 to 12 hours to come back.

**The rules we set ourselves.**
1. Copying someone else's work and calling it ours is not allowed. Credit everything borrowed.
2. A change only counts if we can explain *why* it works. A lucky number without a reason is just a guess.
3. Write down what we expect **before** each test, and what result would count as a pass. Never adjust that afterwards.

Rule 3 cost us two submissions that we could have sneaked in. It was still the right rule. See section 7.

---

## 3. Where we started

Our best real score before this push was 1.00. That itself came from a faithful, credited copy of Tufa Labs' player
running an older AI model. Our own earlier home-grown players had scored lower.

Two pieces of other people's work were much better than anything we had:
- **Tufa Labs' player** (they call it Duck). This is the program that looks at the game, thinks, and chooses moves.
- **keithtyser's setup** for running a newer, stronger AI model (Qwen3.8-Flash-Next) inside Kaggle's limits.

Put together, the public leaderboard showed these scoring above 4. We decided to build on top of them, with credit,
and add our own improvement.

---

## 4. What we tried, in order, and what happened

### 4.1 Idea one: let the AI keep its notebook when it dies

**What we noticed.** While it plays, the AI keeps a notebook: how the game seems to work, what the goal might be,
what its current plan is. The borrowed player **throws the whole notebook away every time the AI dies**. That looked
wasteful. We measured it: in one test, 11 out of 11 deaths wiped perfectly good notes.

**What we built.** Two things together: stop wiping the notebook on death, and add a small "logbook" kept by the
program itself (where it died, what move killed it, what worked before).

**What happened on the real test.** 2.60, then 2.93 on an identical second try.

**What that told us at the time.** Nothing yet, because we had no honest comparison. Which leads to the next step.

### 4.2 The honest comparison: run the borrowed player untouched

We submitted the borrowed player with no changes, clearly labelled as not our work and never to be used as a final
entry. It scored **3.37**.

Two lessons in one number:
- Our version (about 2.8) was **worse** than doing nothing.
- The leaderboard numbers above 4 were not what one run gives you. Those teams had submitted dozens of times and the
  board shows their best. One ordinary run gives about 3.4.

### 4.3 Which half of our idea did the damage?

We submitted a version with **only** "stop wiping the notebook" and no logbook. Before the score came back we wrote
down a prediction: 2.9 or lower. It scored **2.89**.

So the logbook was harmless. Keeping the notebook was the problem.

### 4.4 Why keeping the notebook hurt (the part we are proudest of)

We got the exact same AI running on our own machine (see 4.6) and watched closely.

The notebook holds two different things: **what the AI learned about the game**, and **the plan it was following
when it died**. By keeping everything, we kept the fatal plan too. The AI woke up, read its own plan, and walked
straight back into the same death.

| same games, same AI, our machine | deaths per game | deaths that were exact repeats |
|---|---|---|
| borrowed player (wipes everything) | 0.9 | about a third |
| our "keep everything" version | 4.3 | four out of five |

That is a complete explanation: keep everything → repeat the fatal plan → die far more often → lower score. We
predicted the Kaggle score from it in advance and the prediction held.

### 4.5 The fix: keep the knowledge, tear out the plan

**The idea.** On death, keep the pages about how the game works, remove the plan page, and add a line saying
"that plan got you killed, try something different".

**On our machine** it looked excellent: repeat deaths almost vanished and the notes survived every time.

**On Kaggle's practice games** it did not hold up. Two trials:
- Trial one: died rarely, kept its notes, but cleared too few levels to pass the bar we had set.
- Trial two: cleared the most levels of any trial we ever ran (40), but died far more often than allowed. One game
  alone killed it 18 times, 14 of them the same mistake.

Both trials failed the pass mark we had written down beforehand, so the fix was **never submitted** to the real
test. Honest status: it reliably keeps the notes; whether that helps the score is unproven.

### 4.6 Building our own test bench

One attempt a day on Kaggle is far too slow to learn from. We wanted to run the same AI at home.

- At first we believed our machine could not hold the model (the files are bigger than its memory).
- A fresh search found a trick other people had published days earlier: a huge part of the model is just a lookup
  table that can stay on the disk. With that, the model fits.
- We checked that it can also *see* the game picture, not only read text. It can.
- Our machine is several times slower than Kaggle's, so tests there take about 5 hours each.

**First attempts at home were useless**, and it is worth remembering why:
- Try one: almost no moves were made. The player gives up waiting for the AI after 2 minutes, and at home the AI
  needs longer than that to think. Fixed by lengthening the wait.
- Try two: 25 games at once spread the machine too thin. The games never got far enough to reach the dangerous
  parts, so there were only 6 deaths to study. No conclusion possible.
- Try three, the one that worked: only the 10 games where deaths actually happen, with enough time each. That
  produced the clear table in 4.4.

### 4.7 The last-day lead: most games are standing in a queue

Looking at Kaggle's own records of a run, we saw this:
- 25 games run at the same time, but the machine only has room to actively think about **3** of them.
- The other **22 wait in a queue, and their clocks keep running**.
- For every word the AI writes, the machine re-reads about 14 words of old conversation, every single turn.

We recreated that cramped situation on our own machine and compared:

| same player, same games, same 5 hours | turns taken | levels cleared |
|---|---|---|
| roomy memory | 1078 | 18 |
| cramped like Kaggle | 610 | 11 |

The queue throws away more than 40% of the AI's turns and 7 of 18 levels. This is the first thing we found with a
clear cause **and** a big measured effect.

What we tried about it before stopping:
- "Move the big lookup table off the graphics card to make room." Dead on arrival: the borrowed setup already does that.
- "Make each game carry a shorter conversation so more games fit." Early signs said it barely helps, because this AI
  reserves memory per game in big fixed chunks. The test was stopped after one hour of five, so this is not settled.
- "Give the games a bit more of the graphics card's spare room." Planned, never run.

### 4.8 Ideas we tested earlier and dropped

| idea | result |
|---|---|
| Block a move that killed the AI before | Useless: the same move is deadly one moment and fine the next |
| Restart a game when the AI seems stuck | No gain in a replay of 125 past games; first levels often arrive late |
| Train the AI on its own past wins | Made it clearly worse; abandoned |
| Swap in other AI models | All weaker than the one keithtyser's setup uses |

---

## 5. The scoreboard

| what was submitted to the real test | whose work | score |
|---|---|---|
| Tufa's player with an older AI model, faithful copy (our best before this push) | copy, credited | 1.00 |
| Tufa's player + keithtyser's setup, untouched | copy, declared as such | **3.37** |
| Same + our logbook + keep notebook, first try | ours on top | 2.60 |
| Same, identical second try | ours on top | 2.93 |
| Same + keep notebook only | ours on top | 2.89 |
| Our notebook fix | ours | not submitted (failed its own pass mark twice) |

Two identical submissions differed by 0.33. So any single real score is only accurate to about plus or minus 0.3.

---

## 6. What we learned

### About measuring
1. **A leaderboard shows people's best day, not their normal day.** Compare yourself to one ordinary run, not to a
   number somebody reached after 80 tries.
2. **Always run the untouched version yourself.** Without our 3.37 we would still believe our idea was a success,
   because 2.9 looked great next to our old 1.00.
3. **The practice games cannot rank small changes.** The very same player cleared anywhere between 26 and 40 levels
   from one run to the next. A difference of 5 levels means nothing.
4. **Pick the measurement that isolates what you care about.** We cared about deaths, so we eventually tested only on
   the games where deaths happen. Before that we wasted two nights.
5. **A test that is too short or too thin tells you nothing, however carefully it is run.** Check early whether
   enough of the interesting events are happening, and stop if they are not.

### About the AI player
6. **Memory cuts both ways.** Remembering what you learned is good. Remembering the plan that just killed you is
   poison. Any memory feature must decide *what* to forget, not only what to keep.
7. **Time is the currency.** More turns per game was the one thing that reliably turned into more levels.
8. **The biggest waste was not in the AI's thinking at all.** It was in the plumbing: games waiting in a queue while
   their clock ran. Look at where the time goes before trying to make the thinking smarter.

### About how we work
9. **Write the prediction down first.** Our best moment was predicting 2.89 before it arrived. Our most honest
   moments were two submissions we did *not* make because the fix missed the bar we had set.
10. **A good result on a small home test is a reason to test more, not a result.** The fix looked cured at home and
    failed on Kaggle.
11. **Check whether someone already did it.** The lookup-table idea took ten minutes to disprove by reading the
    borrowed setup. Reading first is cheaper than building.
12. **Search again.** "Our machine can't run this model" was true for a few weeks and then stopped being true.

---

## 7. Mistakes we made, and how they were caught

- **We celebrated too early.** "We doubled our score" was true and misleading. The honest baseline fixed that.
- **I overstated the home result for the fix** in the morning and had to take part of it back the same evening.
- **I told you a big table could be moved off the graphics card.** Wrong: it already was. Caught before any work was built on it.
- **Two wasted nights of home tests** from a design that could never produce enough deaths to study.
- **A first home test that did almost nothing** because of a 2-minute waiting limit nobody had noticed.
- **Clock slips in the log.** Several times I wrote times from memory that were ahead of the machine's real clock.
  Corrected each time; the fix is to always read the clock.
- **A stop command that stopped itself.** I tried to halt a run by name and the command matched its own name. After
  that, runs were only ever stopped by their process number.

None of these changed a conclusion, because each claim was tied to a written expectation and checked.

---

## 8. If this work is picked up again

In order of promise:

1. **Relieve the queue on Kaggle.** Measured effect at home: 11 levels versus 18. Things to try: give the games more
   of the graphics card's spare room (the setup has a simple dial for this); make each turn cheaper so less is
   re-read; finish the half-length conversation test that was stopped. Try at home first, then one Kaggle practice
   run to check it does not crash, then a real submission.
2. **Only then revisit memory.** A player that gets more turns can afford smarter note-keeping. Use a gentler death
   measure next time: deaths per move made, not deaths per game, since a player that gets further has more chances to die.
3. **Do not repeat:** keeping the whole notebook on death, blocking past fatal moves, restarting stuck games,
   training the AI on its own wins.

One game (internally called sp80) was deliberately left out of home tests because it needs your go-ahead first.

---

## 9. Where things are, and housekeeping

- **Day-by-day technical log:** `docs/journal.md`
- **One-page overview of every trial:** `docs/STATUS.md`
- **Written-in-advance expectations:** `ledger/PREREG.md`, `nowipe/PREREG.md`, `selwipe/PREREG.md`,
  `selwipe/PREREG2.md`, and the three files starting `local/flashnext/PREREG_`
- **Our changes to the player:** `ledger/`, `nowipe/`, `selwipe/` (each a small script that edits one file of Tufa's player)
- **Home test bench, including how to remove it:** `local/flashnext/MANIFEST.md`
- **What our machine can run and why:** `/home/raoulbia/docs/guides/20260909_local-ai-hardware-for-agentic-llm-dev.md`

**State when we stopped (2026-09-17, late afternoon):**
- Nothing is running on our machine. The AI model server is shut down; the player's code is back to its original state.
- Still on disk: the downloaded AI model (126 GB) and its server software (21 GB). The manifest lists the exact
  commands to delete them.
- On Kaggle nothing is running. One timer remains for Friday's submission of the fix; it will not fire because the
  fix failed its pass mark. About 5.8 hours of this week's Kaggle graphics-card allowance remain.
- Recent work is saved in the project folder but has not been committed to version control.

**Credit.** Tufa Labs for the player. keithtyser for the setup that runs Qwen3.8-Flash-Next on Kaggle. blazux and
others for showing how to run that model on a machine like ours.
