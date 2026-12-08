# Inference engineering — what applies to us (2026-08-30)

*Assessment of the user-provided "Inference Engineering — Working Guide" (a Base10 podcast
digest, single-source practitioner claims) against our situation: Qwen2.5-3B + LoRA trained
inside a 295 s per-game budget, one GPU, transformers+peft, ~5 model-guided decisions per game,
and the F31 diagnosis that the binding gap is game mechanics, not inference speed.*

## Directly applicable (cheap, worth doing)

1. **Prefix KV reuse for lookahead** (their "cache-aware routing / KV caching", §1, §4).
   Our lookahead builds one prompt per candidate action; all share the long `O:` object line
   (200–2400 tokens) and differ only in the `A:`/`H:` lines. Today each candidate re-prefills the
   whole prompt. Computing the `O:` prefix KV once per decision and reusing it across the 5–8
   candidates cuts prefill by roughly that factor; decode is short (≤64 tokens). Expected: the
   8–10 s lookahead → ~3–4 s, i.e. 2–3× more model-guided decisions per game. Lossless.
2. **Constrained decoding on the residual grammar** (§2). Our target format is a grammar
   (per-object verdict `ok | stop | ->(x,y)` + optional run-length masks). Unconstrained
   generation is where the sweep's `parse_ok < 1`, `cap_rate` and the 32k-token runaways (sk48,
   g50t arm B) come from. A small state machine as a logits processor guarantees parseable output
   and bounds length. Improves prediction scores where parsing fails and removes the time risk.
   Lossless by construction (it forbids only malformed tokens).
3. **Repetition guard** (§3, the "4 identical tokens → cut" mitigation). Trivial to add to
   `generate_batched`; a cheaper safety net than the max-new cap alone.
4. **KL-divergence fidelity metric** (§4). Better instrument for F32 than "the phrasing changed":
   KL between base and base+adapter next-token distributions on a fixed prompt set quantifies how
   much the adapter perturbs the model. One number per adapter; report in the paper.

## Relevant to the paper's framing, not the agent

5. **The continual-learning debate** (§10): "push knowledge into weights" vs "keep it in the KV
   cache and compact". Our sweep is a data point on exactly this question, and it points the other
   way from the podcast's conceded position: for *procedural* dynamics knowledge in a 3B model,
   weights beat context on every game and in-context often fails outright (F27–F30, game atlas).
   Their objection — weight edits fail on second-order reasoning — is worth stating as the
   limitation we do not test. Position the paper against this framing explicitly.
6. **Adapter isolation = "encoder skipped when there is no image"** (§3 grafting): the same
   zero-regression design principle we adopted after F32 (adapter only for dynamics; hypotheses
   from the base). One sentence of prior-art framing.
7. **Temperature-0 non-determinism** (§3): supports our ≥3-repeats rule; note it.

## Not applicable (and why)

- Speculative decoding: our decode is ≤64 short tokens on a 3B model; draft overhead ≈ gain.
- FP8/NVFP4 quantization: the model fits and is fine-tuned in-episode; quantization risks the
  adapter's fidelity for a speed we do not need.
- Prefill/decode disaggregation, TP/EP/PP, Dynamo, mega kernels, NIC bandwidth, video/diffusion,
  local-vs-datacenter tricks: multi-GPU / trillion-parameter serving concerns. We serve one 3B
  model on one GPU.
- Speculator training, quantization-aware training: no.

## Bottom line

Inference engineering can give us **2–3× more model-guided decisions per game** (items 1–2, about a
day of work) and cleaner numbers (items 3–4). It cannot close the level-completion gap, which F31
locates in mechanics discovery (keys / pointer / trigger), not in tokens per second. Do items 1–2
when the agent's lookahead is again the thing on the critical path; do item 4 before the paper.
