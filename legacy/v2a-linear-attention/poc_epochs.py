"""PRD v2 gate G3, second attempt: is 3 passes over the data simply not enough?

The first G3 run trained for 3 passes and landed at 0.1302 against a five-line
baseline's 0.1233 — a tie. But the training loss was still falling when it
stopped (0.258 -> 0.170 -> 0.151), so "3" was a guess, not a measured stopping
point. This script trains for longer and scores at several points along the way,
so we see the SHAPE of the curve rather than one number: still climbing, flat, or
turning over.

Arms A (cold) and B (in-context) are deliberately not re-run. Neither changes
with more training, and each costs ~17 minutes. Their values are carried over
from results/poc/g3_re86_s1_Qwen3.5-2B.json for the summary table.

Seed 1 is the workbench (protocol section 2b) — these numbers are for choosing a
configuration and are never reported as the result.

Usage:
  /home/raoulbia/.python-vllm-custom/bin/python -u scripts/poc_epochs.py \
      [game] [model] [max_epochs] [seed] [eval_at_csv]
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

GAME = sys.argv[1] if len(sys.argv) > 1 else "re86"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3.5-2B"
MAX_EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 1
EVAL_AT = ([int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5
           else [3, 6, 10])
# distinguishes runs of the same game/seed/model that differ only in when they
# score — without it the diagnostic run would overwrite the sweep it is checking
TAG = f"_{sys.argv[6]}" if len(sys.argv) > 6 else ""

if SEED != 1:
    print(f"!! seed {SEED} is a FROZEN confirmation seed - run once, do not iterate on it\n")

torch.manual_seed(SEED)

pairs, src = load_pairs(GAME, SEED)
train, test = split(pairs)
empty_f1, repeat_f1, live_idx, truths = floors(pairs)
floor = max(empty_f1, repeat_f1)
# Derived from the TRAINING answers, not the test truths. Sizing a generation
# budget from held-out data is using the test set to set a hyperparameter --
# minor here, but it is the same species of mistake the protocol exists to stop.
max_new = int(max(len(t.split()) for _, t in train) * 9 * 1.5) + 16

print(f"game {GAME} seed {SEED} | encoding {ENCODING_VERSION} border={BORDER} | {src.name}")
print(f"train {len(train)} (early game)  test {len(test)} (latest, unseen)  "
      f"max_new_tokens {max_new}")
print(f"{len(live_idx)}/{len(truths)} test cases have a real change; scoring on those.")
print(f"floor: predict-nothing {empty_f1:.4f} | replay-last-effect {repeat_f1:.4f}"
      f"  -> beat {floor:.4f}")
print(f"training up to {MAX_EPOCHS} epochs, scoring at {EVAL_AT}\n")

from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# The stop token needs care on a Qwen base model, for two reasons that compound:
#
#   1. config.eos_token_id is None and the repo ships no generation_config.json,
#      so generate() has NO stop condition and can only end by hitting the length
#      cap (huggingface/transformers#27880, #26959).
#   2. tokenizer.eos_token is <|im_end|>, but PEFT's "all-linear" deliberately
#      excludes the output head, so the row that would let the model emit
#      <|im_end|> is frozen. Training against it teaches a token the model
#      cannot produce (QwenLM/Qwen3#1064).
#
# <|endoftext|> is the base model's own document terminator: its output-layer row
# is already well trained, so a frozen head is not a problem. Train against it
# AND pass it to generate() -- either alone leaves the model unable to stop.
STOP_TOKEN = "<|endoftext|>" if "<|endoftext|>" in tok.get_vocab() else tok.eos_token
STOP_ID = tok.convert_tokens_to_ids(STOP_TOKEN)
print(f"stop token: {STOP_TOKEN!r} id={STOP_ID}  "
      f"(tokenizer.eos was {tok.eos_token!r} id={tok.eos_token_id})")
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
print(f"loaded {MODEL}: {sum(p.numel() for p in model.parameters())/1e9:.2f}B params")

from peft import LoraConfig, get_peft_model

model = get_peft_model(model, LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
    task_type="CAUSAL_LM", target_modules="all-linear"))
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"patch: {trainable/1e6:.1f}M trainable "
      f"({100*trainable/sum(p.numel() for p in model.parameters()):.2f}%)\n")

out = pathlib.Path(
    f"results/poc/g3epochs_{GAME}_s{SEED}_{MODEL.split('/')[-1]}{TAG}.json")
out.parent.mkdir(parents=True, exist_ok=True)
history: list[dict] = []


@torch.no_grad()
def score(epoch: int, loss: float | None = None) -> dict:
    """Score the held-out window. Restricted to cases where something changed."""
    was_training = model.training
    model.eval()
    model.config.use_cache = True
    rows, t0 = [], time.monotonic()
    for prompt, truth in test:
        ids = tok(prompt, return_tensors="pt").to("cuda")
        gen = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             eos_token_id=STOP_ID, pad_token_id=tok.pad_token_id)
        raw = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = raw.strip().split("\n")[0].strip()
        # store enough of the answer to diagnose it later: the old 400-char cap
        # made our own storage indistinguishable from the model running out of
        # token budget, which is exactly the question we needed to answer
        rows.append({"pred": pred[:4000], "truth": truth.strip()[:4000],
                     "pred_chars": len(pred), "hit_token_cap":
                     gen.shape[1] - ids["input_ids"].shape[1] >= max_new,
                     **cell_metrics(pred, truth.strip())})
    dt = time.monotonic() - t0

    live = [r for r in rows if r["truth"] != ""]
    rec = {
        "epoch": epoch,
        "loss": loss,
        "f1_live": float(np.mean([r["f1"] for r in live])) if live else float("nan"),
        "f1_all": float(np.mean([r["f1"] for r in rows])),
        "exact": float(np.mean([r["exact"] for r in rows])),
        "parse_ok": float(np.mean([r["parse_ok"] for r in rows])),
        "empty_rate": float(np.mean([r["pred"] == "" for r in rows])),
        # diagnostics, not the headline: how much of a low score is the model
        # running out of budget mid-answer rather than answering badly
        "f1_salvaged": float(np.mean([r["f1_salvaged"] for r in live])) if live else float("nan"),
        "truncated_rate": float(np.mean([r["truncated"] for r in rows])),
        "cap_rate": float(np.mean([r["hit_token_cap"] for r in rows])),
        "sec_per_q": dt / len(test),
    }
    collapsed = " <-- COLLAPSED to always-empty" if rec["empty_rate"] > 0.95 else ""
    print(f"  >> epoch {epoch:2d}  F1(changed) {rec['f1_live']:.4f}  "
          f"vs floor {rec['f1_live'] - floor:+.4f}  | exact {rec['exact']:.3f} | "
          f"parsed {rec['parse_ok']:.2f} | empty-pred {rec['empty_rate']:.2f} | "
          f"{rec['sec_per_q']:.1f}s/q{collapsed}", flush=True)
    print(f"     diagnostics: F1 if truncation forgiven {rec['f1_salvaged']:.4f} | "
          f"cut-off answers {rec['truncated_rate']:.2f} | "
          f"hit token cap {rec['cap_rate']:.2f}", flush=True)

    history.append(rec)
    # written after every checkpoint so a crash keeps everything scored so far
    out.write_text(json.dumps({
        "game": GAME, "model": MODEL, "seed": SEED, "max_epochs": MAX_EPOCHS,
        "eval_at": EVAL_AT, "encoding": ENCODING_VERSION, "border": BORDER,
        "lora": {"r": 32, "alpha": 64, "dropout": 0.05, "target": "all-linear"},
        "lr": 1e-4, "n_train": len(train), "n_test": len(test),
        "stop_token": STOP_TOKEN, "stop_id": STOP_ID,
        "floor_empty": empty_f1, "floor_repeat": repeat_f1,
        "history": history, "samples_last": rows}, indent=1))

    if was_training:
        model.train()
        model.config.use_cache = False
    return rec


opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
model.train()
model.config.use_cache = False
t0 = time.monotonic()

for ep in range(1, MAX_EPOCHS + 1):
    losses = []
    for prompt, target in train:
        p_ids = tok(prompt, return_tensors="pt").input_ids
        t_ids = tok(target + STOP_TOKEN, return_tensors="pt",
                    add_special_tokens=False).input_ids
        ids = torch.cat([p_ids, t_ids], dim=1).to("cuda")
        labels = ids.clone()
        labels[:, : p_ids.shape[1]] = -100      # learn the answer, not the question
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
    mean_loss = float(np.mean(losses))
    print(f"  epoch {ep}/{MAX_EPOCHS} loss {mean_loss:.4f} "
          f"({time.monotonic()-t0:.0f}s)", flush=True)
    if ep in EVAL_AT:
        score(ep, mean_loss)
    else:
        # keep the loss curve even for epochs we do not score
        history.append({"epoch": ep, "loss": mean_loss})

print(f"\n=== G3 epoch sweep: {GAME} seed {SEED} / {MODEL} ===")
print(f"  floor (replay-last-effect) {floor:.4f}")
print(f"  A cold / B in-context carried over: 0.0000 / 0.0521 (3-epoch run)\n")
print("  epoch |   loss | F1(changed) | vs floor | parsed")
for h in sorted(history, key=lambda r: r["epoch"]):
    loss_txt = f"{h['loss']:.4f}" if h.get("loss") is not None else "     -"
    if "f1_live" in h:
        print(f"  {h['epoch']:5d} | {loss_txt} | {h['f1_live']:11.4f} | "
              f"{h['f1_live']-floor:+8.4f} | {h['parse_ok']:6.2f}")
    else:
        print(f"  {h['epoch']:5d} | {loss_txt} |           - |        - |      -")
print(f"\nwritten to {out}")
print("Seed 1 = workbench. Provisional until the frozen seeds agree.")
