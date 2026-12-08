"""The three-arm experiment, batched, with a working decoder.

  A  cold        the model asked with no help
  B  in-context  the same worked examples, in the prompt
  C  trained     the same worked examples, trained into the weights

Arm B is the one that matters: it is what the whole field does today, and it is
what stops "we trained it" being confused with "it learned the format" (F16).

Supersedes poc_ttt.py (no batching, and still carries the F18 decoder bug) and
poc_epochs.py (arm C only). One trainer and one scorer, because two scripts with
drifting decoders is how F18 happened.

Every number is reported with its COST (R6.4): the competition allows 295 s per
game and we were last measured 12.9x over it (F17), so a score without a cost is
not a result.

Repeats measure different things per arm, deliberately:
  A  once, plus a determinism check at a different batch size
  B  varied SHOTS -- repeating identical shots would measure nothing
  C  varied TRAINING seed -- the recipe's own spread (0.2211/0.0150/0.1207)

Usage:
  python -u scripts/poc_arms.py --model M --game re86 --seed 1 \
      --arms A,B,C --repeats 3 --epochs 10 --eval-at 3,6,10 --batch 8
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

# unified memory: an over-large batch swaps the whole box rather than
# raising a catchable CUDA error, and ollama shares this GPU
torch.cuda.set_per_process_memory_fraction(0.45)

sys.path.insert(0, "src")

from arc_action_economy.batching import generate_batched, train_epoch
from arc_action_economy.encoding import BORDER, ENCODING_VERSION, cell_metrics
from arc_action_economy.poc_data import floors, load_pairs, split

BUDGET_S_PER_GAME = 9 * 3600 / 110          # 295 s: 9 hours, 110 private games

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
ap.add_argument("--game", default="re86")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--arms", default="A,B,C")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--eval-at", default="3,6,10")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--gen-batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--n-shot", type=int, default=3)
ap.add_argument("--tag", default="")
# "all-linear" puts a rank-32 adapter on the [16, 2048] linear-attention gates,
# where the adapter is 2x the layer and the rank exceeds the output width --
# see src/arc_action_economy/lora.py. Kept switchable so the broken setting can
# be reproduced deliberately for the before/after comparison.
ap.add_argument("--lora-targets", default=None,
                help="comma-separated module names, or 'all-linear' to reproduce the old setting")
a = ap.parse_args()

ARMS = a.arms.split(",")
if a.lora_targets and a.lora_targets != "all-linear":
    a.lora_targets = a.lora_targets.split(",")
EVAL_AT = [int(x) for x in a.eval_at.split(",") if x]
if a.seed != 1:
    print(f"!! seed {a.seed} is FROZEN - run once, do not iterate on it\n")

pairs, src = load_pairs(a.game, a.seed)
train, test = split(pairs)
empty_f1, repeat_f1, live_idx, truths = floors(pairs)
floor = max(empty_f1, repeat_f1)
# from TRAIN answers: sizing a generation budget from held-out data would be
# using the test set to set a hyperparameter
max_new = int(max(len(t.split()) for _, t in train) * 9 * 1.5) + 16
test_prompts = [p for p, _ in test]

print(f"game {a.game} seed {a.seed} | {src.name} | encoding {ENCODING_VERSION} border={BORDER}")
print(f"train {len(train)}  test {len(test)}  max_new {max_new}  "
      f"batch {a.batch}/gen {a.gen_batch}  lr {a.lr}")
print(f"floor: predict-nothing {empty_f1:.4f} | replay-last-effect {repeat_f1:.4f} "
      f"-> beat {floor:.4f}")
print(f"budget {BUDGET_S_PER_GAME:.0f}s per game\n")

from arc_action_economy.lora import attach_lora
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
STOP_TOKEN = "<|endoftext|>" if "<|endoftext|>" in tok.get_vocab() else tok.eos_token
STOP_ID = tok.convert_tokens_to_ids(STOP_TOKEN)
print(f"stop token {STOP_TOKEN!r} id={STOP_ID} (tokenizer.eos {tok.eos_token!r} "
      f"id={tok.eos_token_id})")

results: list[dict] = []
out = pathlib.Path(f"results/poc/arms_{a.game}_s{a.seed}_"
                   f"{a.model.split('/')[-1]}{'_' + a.tag if a.tag else ''}.json")
out.parent.mkdir(parents=True, exist_ok=True)


def save():
    out.write_text(json.dumps({
        "game": a.game, "seed": a.seed, "model": a.model, "encoding": ENCODING_VERSION,
        "border": BORDER, "n_train": len(train), "n_test": len(test),
        "batch": a.batch, "gen_batch": a.gen_batch, "lr": a.lr, "epochs": a.epochs,
        "eval_at": EVAL_AT, "n_shot": a.n_shot, "max_new": max_new,
        "stop_token": STOP_TOKEN, "stop_id": STOP_ID,
        "budget_s_per_game": BUDGET_S_PER_GAME,
        "floor_empty": empty_f1, "floor_repeat": repeat_f1,
        "lora_targets": a.lora_targets or "default (7 standard projections)",
        "rows": results}, indent=1))


def evaluate(model, tag: str, prefix: str = "", gen_batch: int | None = None,
             extra: dict | None = None) -> dict:
    """Score the held-out window. Restricted to cases where something changed."""
    t0 = time.monotonic()
    gens = generate_batched(model, tok, [prefix + p for p in test_prompts],
                            max_new, STOP_ID, gen_batch or a.gen_batch,
                            stop_strings=["\n"])
    dt = time.monotonic() - t0

    rows = []
    for g, (_, truth) in zip(gens, test):
        rows.append({"pred": g["text"][:4000], "truth": truth.strip()[:4000],
                     "n_new": g["n_new"], "hit_cap": g["hit_cap"],
                     **cell_metrics(g["text"], truth.strip())})
    live = [r for r in rows if r["truth"] != ""]
    rec = {
        "arm": tag,
        "f1_live": float(np.mean([r["f1"] for r in live])) if live else float("nan"),
        "vs_floor": (float(np.mean([r["f1"] for r in live])) - floor) if live else float("nan"),
        "exact": float(np.mean([r["exact"] for r in rows])),
        "parse_ok": float(np.mean([r["parse_ok"] for r in rows])),
        "empty_rate": float(np.mean([r["pred"] == "" for r in rows])),
        "f1_salvaged": float(np.mean([r["f1_salvaged"] for r in live])) if live else float("nan"),
        "cap_rate": float(np.mean([r["hit_cap"] for r in rows])),
        "mean_new_tokens": float(np.mean([r["n_new"] for r in rows])),
        "sec_per_q": dt / len(test),
        "eval_seconds": dt,
        **(extra or {}),
    }
    results.append(rec | {"samples": rows[:8]})
    save()
    collapsed = "  <-- COLLAPSED to always-empty" if rec["empty_rate"] > 0.95 else ""
    print(f"  {tag:22} F1 {rec['f1_live']:.4f}  vs floor {rec['vs_floor']:+.4f} | "
          f"parsed {rec['parse_ok']:.2f} | empty {rec['empty_rate']:.2f} | "
          f"cap {rec['cap_rate']:.2f} | {rec['mean_new_tokens']:.0f} tok | "
          f"{rec['sec_per_q']:.1f}s/q{collapsed}", flush=True)
    return rec


def fresh_model():
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    m.config.use_cache = True
    return m


# ---------------- arm A: cold ----------------
if "A" in ARMS:
    print("\n--- arm A: cold ---")
    model = fresh_model()
    evaluate(model, "A cold", extra={"repeat": 0})
    # Determinism check instead of blind repeats: greedy has no sampling noise,
    # but batch composition changes reduction order and can flip an argmax. If
    # this is 0, one run of A is enough and the saved GPU goes to arm C.
    r2 = evaluate(model, "A cold (gen-batch 1)", gen_batch=1, extra={"repeat": 1})
    del model
    torch.cuda.empty_cache()

# ---------------- arm B: examples in the prompt ----------------
if "B" in ARMS:
    print("\n--- arm B: in-context (shots varied per repeat) ---")
    model = fresh_model()
    for rep in range(a.repeats):
        lo = len(train) - a.n_shot * (rep + 1)
        shots = train[lo: lo + a.n_shot]
        prefix = "".join(p + t + "\n\n" for p, t in shots)
        # arm B prompts are ~4x longer, so it gets a smaller generation batch
        evaluate(model, f"B in-context r{rep}", prefix=prefix,
                 gen_batch=max(1, a.gen_batch // 4),
                 extra={"repeat": rep, "shot_start": lo,
                        "prefix_tokens": len(tok(prefix).input_ids)})
    del model
    torch.cuda.empty_cache()

# ---------------- arm C: trained into the weights ----------------
if "C" in ARMS:
    print("\n--- arm C: trained (training seed varied per repeat) ---")
    for rep in range(a.repeats):
        torch.manual_seed(1000 + rep)
        print(f"  repeat {rep}")
        model = attach_lora(fresh_model(), a.lora_targets)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
        steps_done, train_s = 0, 0.0
        for ep in range(1, a.epochs + 1):
            model.config.use_cache = False
            t0 = time.monotonic()
            loss, steps = train_epoch(model, opt, train, tok, STOP_TOKEN, a.batch,
                                      shuffle_seed=1000 + rep + ep)
            train_s += time.monotonic() - t0
            steps_done += steps
            print(f"    epoch {ep}/{a.epochs} loss {loss:.4f} | {steps_done} steps | "
                  f"{train_s:.0f}s ({train_s/len(train)/ep:.3f}s/example)", flush=True)
            if ep in EVAL_AT:
                model.config.use_cache = True
                rec = evaluate(model, f"C trained r{rep} e{ep}", extra={
                    "repeat": rep, "epoch": ep, "loss": loss,
                    "optimizer_steps": steps_done,
                    "train_seconds": train_s,
                    "sec_per_train_example": train_s / (len(train) * ep)})
                # R6.4/R6.6: the clock is the binding constraint, so the cost of
                # this recipe is printed beside its score, not in a footnote
                per_game = train_s + len(test) * rec["sec_per_q"]
                print(f"     cost: train {train_s:.0f}s + eval "
                      f"{len(test) * rec['sec_per_q']:.0f}s = {per_game:.0f}s per game "
                      f"= {per_game / BUDGET_S_PER_GAME:.1f}x budget", flush=True)
                results[-1]["projected_sec_per_game"] = per_game
                results[-1]["budget_ratio"] = per_game / BUDGET_S_PER_GAME
                save()
        del model, opt
        torch.cuda.empty_cache()

# ---------------- summary ----------------
print(f"\n=== {a.game} seed {a.seed} / {a.model} ===")
print(f"  floor (model-free)  {floor:.4f}")
print(f"  {'arm':24} {'F1':>8} {'vs floor':>9} {'parsed':>7} {'budget':>8}")
for r in results:
    br = f"{r['budget_ratio']:.1f}x" if "budget_ratio" in r else "-"
    print(f"  {r['arm']:24} {r['f1_live']:8.4f} {r['vs_floor']:+9.4f} "
          f"{r['parse_ok']:7.2f} {br:>8}")

by_arm = {}
for r in results:
    by_arm.setdefault(r["arm"].split(" r")[0], []).append(r["f1_live"])
print("\n  spread across repeats (worst must pass, per R2.3):")
for k, v in by_arm.items():
    print(f"    {k:24} worst {min(v):.4f}  best {max(v):.4f}  n={len(v)}")

print(f"\nwritten to {out}")
print("Seed 1 is the workbench: this selects a configuration, it is not a reportable result.")
