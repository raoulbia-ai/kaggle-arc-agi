# The paper, in plain language

*(companion to `writeup-outline.md`; useful for the writeup's framing sections and for explaining the project to non-specialists)*

## The setting

There's a competition where AI agents are dropped into simple video-game-like puzzles with zero instructions — no "press X to jump," no stated goal, nothing. The agent has to poke at the game to figure out what the buttons do, what it's supposed to achieve, and then achieve it. The catch: you're scored on how *few* moves you use compared to a human playing the same game. Wasted moves destroy your score — like being charged $100 per button press.

## The debate we're settling

People who build these agents disagree about what matters most. One camp says: just use a smarter AI brain — a smart enough model figures the game out quickly on its own, and fancy strategies on top add nothing. The other camp says: the brain matters less than *how you choose what to try* — a deliberate experimenter beats a smart wanderer. Both camps have wins to point to.

## Our answer: both are right, at different brain sizes — and we measure where the switch happens

Think of a tourist in a foreign city with no map. A clueless tourist benefits enormously from a systematic plan: check the metro map, ask a local, test one street at a time. A seasoned traveler who has seen a hundred cities just walks, and mostly guesses right — the systematic plan would slow them down.

We take a ladder of AI models, from small-and-dim to large-and-capable, give each the same puzzles twice — once with a careful "scientist" strategy for choosing experiments, once just winging it — and measure exactly where on the ladder the scientist strategy stops earning its keep.

## The clever bit: predicting the switch point, not just finding it

Before each move, we ask the AI to predict what will happen — **several times over**. If its predictions all agree, it basically understands the game. If they scatter, it's confused. Our core claim: this *self-disagreement* is what decides whether careful experimenting pays — experiments are only valuable when there's confusion left to resolve. If that holds, you can measure a model's self-disagreement and know in advance which camp wins for that model, without running the whole comparison.

## "The model disagrees with itself" — a real example from our data

This is an actual decision from our harness (game `ls20`, first move of an episode, a 12B model asked 3 times per candidate action: *"will the board change, and where?"*):

| candidate action | the 3 answers | disagreement |
|---|---|---|
| press **up** | "nothing changes" · "nothing changes" · "nothing changes" | **0.00** — unanimous |
| press **left** | "nothing changes" · "nothing changes" · "nothing changes" | **0.00** — unanimous |
| press **right** | "changes **here** ▤" · "changes **there** ▥" · "changes **elsewhere** ▦" | **0.50** — agrees *that*, disagrees *where* |
| press **down** | "the board changes" · "the board changes" · "**nothing changes**" | **0.89** — split on *whether* |

The agent chose **down** — the action it understands least. That's the whole strategy in one row: *the most informative experiment is the one whose outcome you can't predict.* Pressing `up` teaches nothing (the model already "knows" the answer, right or wrong); pressing `down` must teach something, because at least one of its own three predictions is guaranteed wrong.

Note the two flavors of confusion, both measured:
- **"whether" disagreement** (`down`): the model can't decide if the action does anything at all;
- **"where" disagreement** (`right`): the model agrees something happens but points at different parts of the board each time.

The same trick works outside games. Ask a model three times "what will this SQL migration break?" — three identical answers means checking is probably redundant scaffolding; three different answers means a verification layer is still earning its keep. That's the transferable heuristic: **self-consistency as a dial for how much scaffolding a model still needs.**

### "Asked three times" — the same model, not three models

The three answers come from the **same model asked the same question three times**, not from different models. It gives different answers because language models don't answer deterministically: each response is sampled from the model's internal probability distribution over possible answers, and we deliberately run these prediction calls at a high "temperature" (sample freely, rather than always take the single most likely answer).

That's exactly why repetition is informative. When the model is genuinely confident — probability concentrated on one answer — even free sampling returns the same answer three times (`up` above). When it's genuinely uncertain — probability spread across possibilities — the samples scatter (`down` above). Asking K times is a cheap way of *reading out the model's internal uncertainty* without access to its internals: the scatter across samples is a fingerprint of the spread of the distribution inside.

Analogy: ask one person the same question on three mornings, forbidding them from remembering. Someone who *knows* answers identically every time. Someone who's *guessing* gives a different guess each morning. Same person — the inconsistency reveals the guessing.

Two design notes in the same spirit:
- Sampling one model K times is the budget version of the classical technique — training an *ensemble* of genuinely different models and acting where members disagree (Plan2Explore; Redpill's dual predictors in this competition). K samples approximate that at a fraction of the cost, with a known blind spot documented in the research brief: a model can be **confidently wrong** — three identical wrong answers look just like knowledge. The prediction probe catches that case separately, because it also scores predictions against what actually happened.
- Different models never disagree with *each other* anywhere in this design. Across the capability ladder we compare how much each model disagrees with *itself* — the hypothesis being that bigger models self-disagree less, which is precisely why sophisticated exploration stops paying for them.

## A second measurement nobody has done

We split each game's cost into two bills — moves spent *figuring out the rules* vs moves spent *executing once you know them* — and compare each bill to what humans spend. Early evidence: AIs lose to humans almost entirely on the first bill. They're not clumsy; they're slow learners.

## Why anyone outside the competition should care

The AI industry constantly builds "training wheels" around models — retrieval systems, double-checking layers, elaborate control logic — and every model generation quietly turns some of it into dead weight that someone paid to build and still pays to run. Nobody can tell in advance which parts. Our result, if it holds, gives the first practical test: measure the model's self-disagreement on *your* task, and it tells you whether the scaffolding still pays. Plus one immediately deployable trick: when your AI must gather information, send it where its own predictions scatter most — that's where it learns fastest.

## The honesty clause

The *idea* that experiments matter more when you're confused is old — nearly the definition of an experiment. What's new is the measurement: how strong the effect is on real models, where the switch point sits, and whether self-disagreement actually predicts it. And the switch *point* we find on grid puzzles won't transfer to your chatbot or coding agent — the *method for finding it* is what should carry over.
