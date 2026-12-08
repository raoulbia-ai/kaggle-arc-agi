"""PRD v2 gate G3: can a model learn a game's rules into its own weights?

Three arms, same questions, same game — the design from PRD v2 R4:

  A  cold        model asked with no help at all
  B  in-context  the same worked examples, in the prompt
  C  trained     the same worked examples, trained into the weights

**Arm B is the one that matters.** The first run of this PoC compared only A
against C and the "improvement" was mostly arm A failing to produce the expected
output shape at all (0% parseable). Comparing C against B compares knowledge
against knowledge, because both have seen worked examples.

Two model-free floors are printed first. Anything that cannot beat "replay
whatever this action did last time" has learned nothing worth having.

SEED DISCIPLINE (guards against exhausting the test set): seed 1 is the
workbench — iterate on it freely. Seeds 2 and 3 are frozen and must be run once,
at the end, to confirm. Every tweak scored against the same 40 questions
gradually tunes to them.

Usage: /home/raoulbia/.python-vllm-custom/bin/python -u scripts/poc_ttt.py [game] [model] [epochs] [seed]
"""

import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "src")

from arc_action_economy.encoding import BORDER, ENCODING_VERSION, cell_metrics
from arc_action_economy.poc_data import floors, load_pairs, split

GAME = sys.argv[1] if len(sys.argv) > 1 else "s5i5"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3.5-2B"
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 1
N_TEST = 40
N_SHOT = 3

if SEED != 1:
    print(f"!! seed {SEED} is a FROZEN confirmation seed — run once, do not iterate on it\n")

# split and floors live in poc_data so this script and poc_epochs.py cannot drift
pairs, src = load_pairs(GAME, SEED)
train, test = split(pairs, N_TEST)
shots = train[-N_SHOT:]                      # nearest in time to the test window
shot_text = "".join(p + t + "\n\n" for p, t in shots)

# --- model-free floors ----------------------------------------------------
empty_f1, repeat_f1, live_idx, truths = floors(pairs, N_TEST)
floor = max(empty_f1, repeat_f1)

# generous but bounded: never generate more than the longest real answer + 50%
max_new = int(max(len(t.split()) for t in truths) * 9 * 1.5) + 16

print(f"game {GAME} seed {SEED} | encoding {ENCODING_VERSION} border={BORDER} | {src.name}")
print(f"train {len(train)} (early game)  test {len(test)} (latest, unseen)  "
      f"max_new_tokens {max_new}\n")
print(f"{len(live_idx)}/{len(truths)} test cases have a real change; scoring on those.")
print(f"floor: predict-nothing {empty_f1:.4f} | replay-last-effect {repeat_f1:.4f}"
      f"  -> beat {floor:.4f}\n")

from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
print(f"loaded {MODEL}: {sum(p.numel() for p in model.parameters())/1e9:.2f}B params\n")

samples: dict[str, list] = {}


@torch.no_grad()
def evaluate(tag, prefix=""):
    """prefix carries arm B's worked examples; empty for arms A and C."""
    model.eval()
    model.config.use_cache = True
    rows, t0 = [], time.monotonic()
    for prompt, truth in test:
        ids = tok(prefix + prompt, return_tensors="pt").to("cuda")
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        raw = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = raw.strip().split("\n")[0].strip()
        m = cell_metrics(pred, truth.strip())
        rows.append({"pred": pred[:400], "truth": truth.strip()[:400], **m})
    samples[tag] = rows
    dt = time.monotonic() - t0
    f1 = float(np.mean([r["f1"] for r in rows]))

    # A model trained where most answers are "nothing happened" collapses to
    # always saying that: it scores 1.0 on every silent case and 0.0 on every
    # real one, landing exactly on the predict-nothing floor while having
    # learned nothing. That happened on the first run of this PoC (40/40 empty
    # predictions, F1 0.600 = the floor exactly). So the headline number is the
    # one restricted to transitions where something ACTUALLY changed, and the
    # share of empty predictions is printed to make a collapse unmissable.
    live = [r for r in rows if r["truth"] != ""]
    f1_live = float(np.mean([r["f1"] for r in live])) if live else float("nan")
    empty_rate = float(np.mean([r["pred"] == "" for r in rows]))
    collapsed = " <-- COLLAPSED to always-empty" if empty_rate > 0.95 else ""
    print(f"  {tag:12} F1(changed) {f1_live:.4f} | F1(all) {f1:.4f} | "
          f"exact {np.mean([r['exact'] for r in rows]):.3f} | parsed "
          f"{np.mean([r['parse_ok'] for r in rows]):.2f} | empty-pred {empty_rate:.2f}"
          f" | {dt/len(test):.1f}s/q{collapsed}")
    return f1_live


a_cold = evaluate("A cold")
b_incontext = evaluate("B in-context", prefix=shot_text)

# --- arm C: train the rules into the weights ------------------------------
from peft import LoraConfig, get_peft_model

model = get_peft_model(model, LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
    task_type="CAUSAL_LM", target_modules="all-linear"))
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\npatch: {trainable/1e6:.1f}M trainable "
      f"({100*trainable/sum(p.numel() for p in model.parameters()):.2f}%)")

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
model.train()
model.config.use_cache = False
t0 = time.monotonic()
for ep in range(EPOCHS):
    losses = []
    for prompt, target in train:
        p_ids = tok(prompt, return_tensors="pt").input_ids
        t_ids = tok(target + tok.eos_token, return_tensors="pt",
                    add_special_tokens=False).input_ids
        ids = torch.cat([p_ids, t_ids], dim=1).to("cuda")
        labels = ids.clone()
        labels[:, : p_ids.shape[1]] = -100      # learn the answer, not the question
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        opt.step(); opt.zero_grad()
        losses.append(loss.item())
    print(f"  epoch {ep+1}/{EPOCHS} loss {np.mean(losses):.4f} ({time.monotonic()-t0:.0f}s)")
print(f"  trained in {time.monotonic()-t0:.0f}s\n")

c_trained = evaluate("C trained")

out = pathlib.Path(f"results/poc/g3_{GAME}_s{SEED}_{MODEL.split('/')[-1]}.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({
    "game": GAME, "model": MODEL, "seed": SEED, "epochs": EPOCHS,
    "encoding": ENCODING_VERSION, "border": BORDER, "n_train": len(train),
    "n_test": len(test), "floor_empty": empty_f1, "floor_repeat": repeat_f1,
    "A_cold": a_cold, "B_incontext": b_incontext, "C_trained": c_trained,
    "samples": samples}, indent=1))

print(f"\n=== G3: {GAME} seed {SEED} / {MODEL} ===")
print(f"  floor (no model)     {floor:.4f}")
print(f"  A cold               {a_cold:.4f}")
print(f"  B in-context         {b_incontext:.4f}")
print(f"  C trained-in         {c_trained:.4f}")
print(f"\n  C vs B (the real test) {c_trained - b_incontext:+.4f}")
print(f"  C vs floor             {c_trained - floor:+.4f}")
print(f"\nsamples written to {out}")
print("One seed. Provisional until the frozen seeds agree (PRD R5.8).")
