"""Prove batching changed the speed and NOTHING else.

A padding mistake is silent: right-padding a generation batch, or forgetting the
attention mask, degrades output without raising anything. So correctness here is
established by equivalence -- batched must produce what one-at-a-time produced --
not by "it ran without crashing".

  1. LOSS      token-weighted batched loss vs the per-example loop, same weights
  2. GENERATE  batched greedy text vs unbatched greedy text, string for string
  3. SPEED     seconds per example against the measured 1.06 s baseline (F17)

Usage: /home/raoulbia/.python-vllm-custom/bin/python -u scripts/verify_batching.py [model] [batch]
"""

import sys
import time

import torch

sys.path.insert(0, "src")

from arc_action_economy.batching import (
    IGNORE,
    collate_train,
    encode_pair,
    generate_batched,
)
from arc_action_economy.poc_data import load_pairs, split

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-2B"
BATCH = int(sys.argv[2]) if len(sys.argv) > 2 else 8
N_LOSS, N_GEN, MAX_NEW = 32, 8, 256
BASELINE_S_PER_EX = 1.06          # measured, batch size 1 (docs/runtime-budget.md)

from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
STOP_TOKEN = "<|endoftext|>" if "<|endoftext|>" in tok.get_vocab() else tok.eos_token
STOP_ID = tok.convert_tokens_to_ids(STOP_TOKEN)

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
model.eval()
model.config.use_cache = False
print(f"{MODEL} | batch {BATCH} | stop {STOP_TOKEN!r} id={STOP_ID}\n")

pairs, _ = load_pairs("re86", 1)
train, test = split(pairs)
sample = train[:N_LOSS]
fails = []

# --- 1. loss equivalence ------------------------------------------------
rows = [encode_pair(p, t, tok, STOP_TOKEN) for p, t in sample]

with torch.no_grad():
    tot, ntok = 0.0, 0
    for r in rows:                                   # one at a time
        ids, mask, lab = collate_train([r], tok.pad_token_id)
        out = model(input_ids=ids, attention_mask=mask, labels=lab)
        n = int((lab != IGNORE).sum())
        tot += float(out.loss) * n
        ntok += n
    single = tot / ntok

    tot, ntok = 0.0, 0
    for i in range(0, len(rows), BATCH):             # batched
        ids, mask, lab = collate_train(rows[i:i + BATCH], tok.pad_token_id)
        out = model(input_ids=ids, attention_mask=mask, labels=lab)
        n = int((lab != IGNORE).sum())
        tot += float(out.loss) * n
        ntok += n
    batched = tot / ntok

rel = abs(batched - single) / max(abs(single), 1e-9)
ok = rel < 1e-3
print(f"1. LOSS      one-at-a-time {single:.6f} | batched {batched:.6f} | "
      f"rel diff {rel:.2e}  {'OK' if ok else 'FAIL'}")
if not ok:
    fails.append("loss equivalence")

# --- 2. generation equivalence -----------------------------------------
# deliberately mixed lengths: this is what exposes a padding-side mistake
prompts = [p for p, _ in sorted(test[:N_GEN], key=lambda x: len(x[0]))]
model.config.use_cache = True

t0 = time.monotonic()
one = []
with torch.no_grad():
    for p in prompts:
        ids = tok(p, return_tensors="pt").to("cuda")
        out = model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=False,
                             eos_token_id=STOP_ID, pad_token_id=tok.pad_token_id)
        new = out[0][ids["input_ids"].shape[1]:].tolist()
        if STOP_ID in new:
            new = new[: new.index(STOP_ID)]
        # same first-line rule the batched path applies, so the comparison is
        # of the generation, not of two different post-processing conventions
        one.append(tok.decode(new, skip_special_tokens=True).split("\n")[0].strip())
t_single = time.monotonic() - t0

t0 = time.monotonic()
many = [r["text"] for r in generate_batched(model, tok, prompts, MAX_NEW, STOP_ID, BATCH)]
t_batch = time.monotonic() - t0

same = sum(a == b for a, b in zip(one, many))
ok = same == len(prompts)
print(f"2. GENERATE  identical {same}/{len(prompts)} | "
      f"{t_single:.0f}s one-at-a-time vs {t_batch:.0f}s batched  {'OK' if ok else 'FAIL'}")
if not ok:
    fails.append("generation equivalence")
    for i, (a, b) in enumerate(zip(one, many)):
        if a != b:
            print(f"     row {i} differs:\n       single : {a[:90]!r}\n       batched: {b[:90]!r}")
            break

# --- 2b. NEGATIVE CONTROL ----------------------------------------------
# A test that can only pass tells you nothing about whether it can see the bug
# it exists to catch. A wrong padding side is silent by construction, so the
# only proof this suite is sensitive to it is watching it fail on purpose:
# generate the same prompts RIGHT-padded and require the output to differ.
import torch.nn.functional as F  # noqa: E402


def _right_padded_generate(prompts_):
    seqs = [tok(x, return_tensors=None).input_ids for x in prompts_]
    width = max(len(x) for x in seqs)
    ids = torch.tensor([x + [tok.pad_token_id] * (width - len(x)) for x in seqs], device="cuda")
    mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in seqs], device="cuda")
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAX_NEW,
                             do_sample=False, eos_token_id=STOP_ID,
                             pad_token_id=tok.pad_token_id)
    res = []
    for r in range(len(prompts_)):
        new = out[r][width:].tolist()
        if STOP_ID in new:
            new = new[: new.index(STOP_ID)]
        res.append(tok.decode(new, skip_special_tokens=True).split("\n")[0].strip())
    return res


wrong = _right_padded_generate(prompts)
n_diff = sum(a != b for a, b in zip(one, wrong))
sensitive = n_diff > 0
print(f"2b NEG CTRL  right-padding changes {n_diff}/{len(prompts)} outputs  "
      f"{'OK (test is sensitive)' if sensitive else 'FAIL - test cannot detect a padding bug'}")
if not sensitive:
    fails.append("negative control: padding-side bug would go undetected")

# --- 3. speed -----------------------------------------------------------
# LoRA is attached FIRST. Without it every one of the 1.88B parameters requires
# grad, so the backward pass is ~56x the real one and the timing describes a
# configuration that will never run -- which is precisely the mistake behind
# F13 and F14. The authoritative cost measurement lives in preflight_train.py;
# this is a sanity check that the batched path is not pathologically slow.
from peft import LoraConfig, get_peft_model  # noqa: E402

model = get_peft_model(model, LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
    task_type="CAUSAL_LM", target_modules="all-linear"))
model.train()
model.config.use_cache = False
n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"   (speed measured with LoRA attached: {n_train_p/1e6:.1f}M trainable)")
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0)
t0 = time.monotonic()
for i in range(0, len(rows), BATCH):
    ids, mask, lab = collate_train(rows[i:i + BATCH], tok.pad_token_id)
    model(input_ids=ids, attention_mask=mask, labels=lab).loss.backward()
    model.zero_grad(set_to_none=True)
per_ex = (time.monotonic() - t0) / len(rows)
print(f"3. SPEED     {per_ex:.3f} s/example vs {BASELINE_S_PER_EX} baseline = "
      f"{BASELINE_S_PER_EX / per_ex:.1f}x faster")
print(f"             one pass over 359 examples: {per_ex * 359:.0f}s "
      f"(budget is 295s per game, and the game still has to be played)")

print(f"\n{'ALL CHECKS PASSED' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
