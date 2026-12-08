# Which kind of model does this experiment need?

**Who this is for:** anyone picking a model for this project, including us in three weeks.
It explains the choice in plain words first, then gives the numbers.

**Why it exists:** we spent a week concluding that our idea "only ties a trivial baseline" —
using a model whose design makes it bad at the one thing our task requires. The check that
would have caught it takes about ten seconds. This is that check, written down, with the
reasoning behind it.

---

## 1. What our task actually asks a model to do

We show the model a game board written out as text, tell it which button was pressed, and ask
it which squares change and to what colour. The answer looks like:

```
34,21,9  37,21,4  34,22,9  37,22,4  ...
```

Read that carefully, because the whole document follows from it. The model must:

- **look up exact positions** in a long piece of text (the board is ~600 words of encoding), and
- **copy numbers back out precisely** — `34` must not become `31`.

There is barely any reasoning involved. It is **precise lookup and copying**. That distinction
turns out to matter more than model size, training method, or anything else we tried.

---

## 2. The one idea you need: how a model remembers what it just read

Every model has to carry information forward as it reads. There are two ways to do it, and the
difference is the whole story.

**Keep everything (full attention).**
The model keeps a separate note for every word it has read, and can look any of them up
individually later. Like keeping every receipt in a shoebox: bulky, but you can always find the
exact one you want.

**Keep a summary (linear attention).**
The model keeps one running summary and updates it as it reads. Like keeping a running total
instead of the receipts: compact and fast, but you can no longer recover any individual amount.

Neither is "better" in general. A summary is far cheaper and works well when you need the gist
of something very long. Keeping everything costs more but lets you retrieve any specific detail
exactly.

**For our task, the summary approach loses precisely what we need.** We are asking "what was in
square 34,21?" — a receipt question, not a running-total question.

This is well established rather than our own theory. Research on this compares the two directly:
full attention scores essentially perfectly (99.9%+) on tasks that require recalling specific
items, while the summary approach does not, because separate facts *"collide"* inside the shared
summary. Sources: [associative recall in recurrent models](https://arxiv.org/abs/2508.19029),
[mechanistic evaluation of transformers and state-space models](https://arxiv.org/html/2505.15105v2).

---

## 3. The families

| family | how it remembers | strong at | weak at | examples |
|---|---|---|---|---|
| **Full attention** | every word kept separately | exact lookup, copying, precision | cost grows with text length | Qwen2.5 (all sizes), Llama 3.x, Gemma 3, Phi-4-mini, gpt-oss |
| **Linear attention / state-space** | one running summary | very long documents, speed, low memory | **recalling exact details** | Mamba 2, RWKV, DeltaNet, Gated DeltaNet |
| **Hybrid** | mostly summary, with occasional full-attention layers | long documents at good quality — the common production choice | inherits the recall weakness in proportion to how much summary it uses | Qwen3.5, Qwen3.8, Jamba, Nemotron 3 |
| **Mixture-of-experts (MoE)** | *not a memory choice* — it routes each word to a few specialist sub-networks | more capability per unit of compute | needs memory for all the specialists | Qwen3.5-35B-A3B, gpt-oss-120b, gemma-4-26B-A4B |
| **Tiny recursive / purpose-built** | a small network applied over and over | astonishing efficiency on the exact task it was built for | not general-purpose; needs its own training from scratch | Tiny Recursive Models (ARC puzzles, ~7M parameters) |

**A note on mixture-of-experts**, because it is easy to confuse with the others: it answers a
different question. Full-versus-summary is about *how the model remembers*; mixture-of-experts
is about *how work is divided up*. A model can be either memory type and also be MoE. It is not
relevant to our problem.

---

## 4. What is on this machine, measured

Read from each model's `config.layer_types`, which is the authoritative source.

| model | layers | full | summary | share full |
|---|---|---|---|---|
| **Qwen/Qwen2.5-3B** | 36 | **36** | 0 | **100%** |
| Qwen/Qwen2.5-7B-Instruct | 28 | 28 | 0 | 100% |
| Qwen/Qwen2.5-Coder-14B-Instruct | 32 | 32 | 0 | 100% |
| openai/gpt-oss-20b | 24 | 24 | 0 | 100% |
| Qwen/Qwen3.5-2B | 24 | 6 | 18 | 25% |
| empero-ai/Qwen3.8-2B-Distill | 24 | 6 | 18 | 25% |
| Qwen/Qwen3.5-4B | 32 | 8 | 24 | 25% |
| Qwen/Qwen3.5-9B | 32 | 8 | 24 | 25% |
| Qwen/Qwen3.5-27B | 64 | 16 | 48 | 25% |
| Qwen/Qwen3.5-35B-A3B | 40 | 10 | 30 | 25% |

Two things worth noticing:

**The whole Qwen3.5 / Qwen3.8 line is exactly 25% full attention** — three summary layers for
every one full-attention layer, held constant from 2B to 35B by design. So climbing that ladder
never fixes a recall problem; every rung has the same weakness. That is the argument for
changing *family* rather than size.

**The model named "Qwen3.8-2B-Distill" is not built on Qwen3.8.** Its config says `qwen3_5` —
it is the Qwen3.5-2B body with Qwen3.8's knowledge taught into it. The name refers to its
teacher, not its architecture, so it inherits exactly the same 25%.

*(An earlier version of this table said Qwen3.5-27B was 74% full attention. That was wrong — it
came from counting layers in weight files, and the scan read only the first few files of each
model, biasing the large ones. Recorded and retracted as F20.)*

---

## 5. So: is full attention the family we need?

**Yes — that is the working conclusion, and here is exactly how confident it deserves to be.**

**Two independent reasons to believe it:**

1. **The task is a lookup-and-copy task**, and the published comparisons are unambiguous that
   full attention is near-perfect at that while the summary approach is not.
2. **Our own failure matches the prediction.** From the very first experiment the model got the
   *shape* right and the *addresses* wrong: correct stripes, correct colours, correct number of
   changed squares (39.9 predicted against 41.1 actual) — but positions shifted, predicting
   columns 31 and 34 where the truth was 34 and 37. **A consistent offset, not random error.**
   That is what imprecise recall looks like. "Hasn't learned the rules" would look like wrong
   shapes and wrong colours, and we never saw that.

**What would make this a fact rather than a strong hypothesis:** the experiment now running.
Same task, same data, same everything — a full-attention model of similar size. If the score
jumps, the diagnosis is confirmed. If it does not, the diagnosis is wrong and the problem lies
elsewhere, and that gets written up too.

**Being honest about the limits:** we have not yet run the controlled comparison. Everything
above is a well-supported prediction. This project has already retracted findings that felt
this convincing — so it stays labelled a hypothesis until the number arrives.

**One pleasant side effect if it holds:** the specialist speed-up code for the summary-style
layers is not installed on this machine, so those layers run a slow fallback. Our texts are
short (~900 words), which is where full attention is cheap anyway. So the better choice may
also be the faster one — unusually, not a trade-off.

---

## 6. The Qwen2.5 family (what we are pivoting to)

Full attention throughout, 128K context, base and instruction-tuned variants of each.

| line | sizes |
|---|---|
| **Qwen2.5** | 0.5B, 1.5B, **3B**, 7B, 14B, 32B, 72B |
| Qwen2.5-Coder | 0.5B, 1.5B, 3B, 7B, 14B, 32B |
| Qwen2.5-Math | 1.5B, 7B, 72B |

**Why 3B first:** it is deliberately the boring choice. Same family, same tokenizer lineage,
same design philosophy as the model we have been using — but from before Qwen adopted the hybrid
design. It changes the memory mechanism and as little else as possible, so if the result moves,
we know what moved it.

It also gives us a size ladder later (0.5B → 14B) where every rung has the same architecture.

---

## 7. If Qwen2.5-3B disappoints

| model | size | licence | note |
|---|---|---|---|
| Phi-4-mini | 3.8B | MIT | full attention, strong for its size |
| Gemma 3 4B | 4B | Gemma | full attention, 128K context |
| Llama 3.2 3B | 3B | Llama | full attention, very widely used |
| Qwen2.5-7B-Instruct | 7B | Apache-2.0 | already on disk, but changes size *and* architecture at once |

---

## 8. How to check a model before spending GPU time on it

```bash
/home/raoulbia/.python-vllm-custom/bin/python -u scripts/gate_model.py <model-id>
```

It reports:

- **the full-versus-summary split**, with a warning if the model is mostly summary
- whether it loads with our normal loader at all
- whether it starts its answers with hidden "thinking" text, which would wreck our parsing
- whether the adapter we attach would land on layers narrower than the adapter itself
- whether it falls into repetition loops

Every one of those has cost us real time at least once.

**Rule of thumb:** if a candidate is mostly summary-style, expect right shapes with wrong
positions, and do not spend hours rediscovering it.

---

## Glossary

| term | plain meaning |
|---|---|
| **attention** | how a model decides which earlier words matter when producing the next one |
| **full attention** | keeps every word individually retrievable |
| **linear attention / state-space** | keeps a running summary instead |
| **Gated DeltaNet** | the particular summary method Qwen3.5 and Qwen3.8 use |
| **hybrid** | mixes both, usually a few full-attention layers among many summary ones |
| **mixture-of-experts (MoE)** | splits the network into specialists and uses a few per word |
| **layer** | one processing step; models stack dozens of them |
| **associative recall** | retrieving a specific fact you were shown earlier — what our task needs |
