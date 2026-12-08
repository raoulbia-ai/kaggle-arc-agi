# Runtime budget — does the entry physically fit?

PRD v2 **R6.2 / gate G5**. Measured 2026-08-20, week 1, deliberately before tuning
anything — the PRD says find this out now rather than in week 5.

**Verdict: it does not fit today, by a wide margin.** Not fatal, but it changes what we
optimise for.

---

## The envelope

| | |
|---|---|
| Total runtime | **9 hours** |
| Private evaluation set | **110 games** |
| **Per game** | **295 seconds** |
| Judging hardware | NVIDIA RTX PRO 6000 Blackwell, 96 GB — ARC-AGI-3 only |
| Internet | disabled |

Every game is unseen, so the world model has to be learned *inside* those 295 seconds,
and the game still has to be played afterwards.

## What we actually cost

Measured on our own machine, 2B model, 359 training examples, batch size 1, uncontended:

```
380 s per pass over the data      = 1.06 s per training example
 12.3 s per prediction            (was 30.0 s before the stop-token fix)
```

Against a 295-second budget:

| | time | vs budget |
|---|---|---|
| 1 pass over the data | 380 s | **1.3×** |
| 3 passes | 1141 s | **3.9×** |
| 10 passes — where it first beat the baseline | 3803 s | **12.9×** |

**A single pass over the training data already exceeds the entire per-game budget**, with
nothing left for playing the game. The configuration that produced our only good result
costs thirteen times what we have.

## Why this is not yet fatal

Four things are unexploited, and none of them is exotic:

1. **We have never batched.** Every training example is processed alone, on hardware built
   for parallelism. Sequences here are short (state ~278 tokens), so batching plus packing
   is the single largest lever available and we have measured exactly none of it.
2. **The judging GPU is not our GPU.** An RTX PRO 6000 Blackwell is a substantially larger
   machine than a GB10. **Unmeasured** — quoting a speedup here would be exactly the kind of
   estimate this project has been burned by three times.
3. **Training set size is a free parameter.** 359 examples came from a 400-step recording
   chosen for convenience, not from any measurement of how many are needed.
4. **Not every game must be attempted.** Scoring is per game; spending the budget on fewer
   games is a legitimate strategy, not a failure.

Against that, one uncomfortable fact: **3 passes was not enough** for the idea to work
(it tied or lost to a five-line baseline), and 10 passes is where it first cleared it. So
the gap that must be closed is the 12.9× one, not the 1.3× one.

## What this changes

- **Model size is now bounded by the clock, not by accuracy.** The 2B is already 13× over.
  The planned 2B/4B/9B/27B ladder should report *time* beside score, and a rung that
  predicts better while missing the budget is a negative result, not a win.
- **Batching moves from an optimisation to a requirement**, and needs measuring before any
  more model-size work.
- **R5.7 has no implementation.** The old timing check moved to `legacy/` with the retired
  pipeline, so there is currently no cost check for the training pipeline. F13 and F14 were
  both caused by a cost check that measured a configuration which never ran, so this needs
  replacing before the next long sweep, not after.

> **Correction 2026-08-22.** The NVIDIA figure below (53,658 tok/s for LoRA on an 8B model) is
> **not** a comparable bf16 dense-training number — it would imply ~2.6 PFLOPS on a GB10. At batch
> 1 a training step here is *weight-streaming bound* (~6 GB of bf16 weights read ~3× per step at
> 273 GB/s ≈ 66 ms floor regardless of sequence length), and the compute ceiling for a 3B model
> is roughly 3–5k tok/s. So the realistic headroom is **~4–6× over today's ~1,300 tok/s, not
> 40×**. The "42× slower" framing below is retracted; the reference configuration (batch 4–8,
> no checkpointing needed at our sequence lengths) still stands. Deferred until the evidence
> sprint (`plan: evidence sprint, 2026-08-22`) answers whether the endeavour continues.

## NEXT ACTION — align with the GB10 reference configuration

**Do this before running any further experiments.** Everything below is measured on this
machine or published for this machine; no datacenter-GPU benchmarks are used, because the
bottleneck here is different in kind.

### The gap, measured
| | tokens/sec |
|---|---|
| **ours today** — Qwen2.5-3B, batch 1, no checkpointing, no packing | **1,270** |
| NVIDIA published, same box, LoRA, Llama 3.1 **8B** | **53,658** |

**~42x slower on a model less than half the size.** We need ~9x to fit the 295 s/game budget,
so the headroom on this hardware is not the constraint — our configuration is.

### Why our setup is close to worst-case for a GB10
The GB10 has **128 GB unified LPDDR5X at 273 GB/s** — roughly 7x less bandwidth than a
datacenter HBM part, and it is shared with the CPU. The machine is **memory-bandwidth-bound**,
so what matters is bytes moved per token, not arithmetic performed.

**At batch 1 we re-read the entire model's weights for every single training example.** That is
the most bandwidth-hostile pattern available on this hardware. Batching and packing fix exactly
that, by amortising one weight read across many more tokens.

### The reference configuration for this box, versus ours
| setting | GB10 reference | ours | action |
|---|---|---|---|
| per-device batch | **4** | **1** | raise |
| gradient accumulation | **8** | none | add, to keep the effective batch sane |
| gradient checkpointing | **on** | **off** | turn on — this is what makes batch 4 fit; we OOM at 4 without it |
| max sequence length | 1024 | up to 1858 | consider capping, or pack |
| sequence packing | — | none | add once batched; short answers currently waste a whole step |

Note what this reorders: **gradient checkpointing is not a speed optimisation**, it costs
compute. It is the thing that makes the reference batch size fit in memory, and the batch size
is where the bandwidth win comes from. Applying it alone and measuring a slowdown would be the
wrong conclusion drawn from the right change.

### How it gets verified
`scripts/preflight_train.py` with the batch ramp, on the real configuration — and the preflight
must be fixed first: it currently reports 0.368 s/example where the live run measures 0.715,
because it excludes the tokenisation the real loop performs every pass. A cost check that
understates by 2x is the F13/F14 failure again, in the tool built to prevent it.

---

## What must actually be done

Tracked in the PRD so this does not stay as prose. In order:

| # | work | why it is first | requirement |
|---|---|---|---|
| 1 | **Batched + packed training**, measured against the current 1.06 s/example | Largest unexploited lever; until it lands, a ladder measures our misuse of the hardware, not model size | **R6.5** — *blocks the ladder* |
| 2 | **Replacement cost check** for the training pipeline | `preflight.py` went to `legacy/`, so R5.7 has no implementation. F13/F14 were both a cost check measuring settings the run never used | **R5.7** |
| 3 | **Report time beside every score** — seconds per example and projected seconds per game | A score without its cost is not a result when the clock is the binding constraint | **R6.4** |
| 4 | **Ladder scored on accuracy *and* time**; a rung that misses the budget is a negative result | Otherwise the paper recommends a configuration that cannot be entered | **R6.6** |
| 5 | Measure the judging GPU's actual speed rather than assuming it rescues us | Currently an unmeasured hope; this project has been burned three times by estimates standing in for measurements | R6.2 |

Milestones re-ordered the same day: batching moved ahead of the model-size ladder, which is
now explicitly blocked on it.

## Honest status of gate G5

**Not met, and now quantified rather than assumed.** The paper can report this either way:
if the gap closes, that is a result; if it does not, "learning dynamics into the weights is
sound but does not fit a 295-second-per-game budget on one GPU" is a genuine and publishable
finding about the offline branch — and more useful to the field than silence.
