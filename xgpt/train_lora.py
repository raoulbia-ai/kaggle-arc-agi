"""xgpt LoRA SFT on verified Duck level completions from one fold (frozen config; resumable).

usage: train_lora.py --train-fold A|B --out DIR [--max-len N] [--dry-steps K]
Trains on examples whose game is in --train-fold. Loss only on assistant messages that carry a
tool call, per-example weight (clip(level_score,0.1,1)), per-game cap 20% of fold weight.
Checkpoints every CKPT_EVERY optimizer steps (adapter + optimizer + scheduler + progress) and
resumes from the latest checkpoint automatically.
"""
import argparse, json, math, os, random, time
from pathlib import Path

import torch

DATA = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/xgpt/data")
BASE = os.environ.get("XGPT_BASE", "")
# tokenizer + chat template of the DEPLOYED model (identical template verified); falls back to BASE
TOKENIZER = os.environ.get("XGPT_TOKENIZER", "") or BASE
CFG = dict(rank=16, alpha=32, dropout=0.05, lr=1e-4, warmup=10, epochs=1, grad_accum=8, seed=0,
           per_game_cap=0.20, ckpt_every=20,
           target_regex=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")


def log(out, **kw):
    kw["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(out / "train_log.jsonl", "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw), flush=True)


def build_examples(tok, fold, max_len):
    SYS = (DATA / "system_prompt.txt").read_text()
    TOOLS = json.loads((DATA / "tools.json").read_text())
    exs = []
    for line in open(DATA / "examples.jsonl"):
        ex = json.loads(line)
        if fold != "ALL" and ex["fold"] != fold:
            continue
        msgs = [{"role": "system", "content": SYS}] + [{k: v for k, v in m.items() if k != "train"} for m in ex["messages"]]
        train_flags = [False] + [bool(m.get("train")) for m in ex["messages"]]
        full = tok.apply_chat_template(msgs, tools=TOOLS, tokenize=False, preserve_thinking=True)
        spans = []
        for i, fl in enumerate(train_flags):
            if not fl:
                continue
            before = tok.apply_chat_template(msgs[:i], tools=TOOLS, tokenize=False, add_generation_prompt=True, preserve_thinking=True)
            upto = tok.apply_chat_template(msgs[:i + 1], tools=TOOLS, tokenize=False, preserve_thinking=True)
            if not full.startswith(upto) or not upto.startswith(before):
                continue  # template not prefix-stable for this message; skip its loss
            spans.append((len(before), len(upto)))
        enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        mask = [any(a <= s and e <= b for a, b in spans) and e > s for s, e in offs]
        ids, mask = ids[:max_len], mask[:max_len]
        if sum(mask) == 0:
            continue
        exs.append({"id": ex["id"], "game": ex["game"], "weight": ex["weight"], "ids": ids, "mask": mask})
    tot = sum(e["weight"] for e in exs)
    by_game = {}
    for e in exs:
        by_game[e["game"]] = by_game.get(e["game"], 0.0) + e["weight"]
    for e in exs:
        cap = CFG["per_game_cap"] * tot
        if by_game[e["game"]] > cap:
            e["weight"] *= cap / by_game[e["game"]]
    return exs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-fold", required=True, choices=["A", "B", "ALL"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--dry-steps", type=int, default=0, help="measure speed on K examples, no checkpoint")
    ap.add_argument("--data-only", action="store_true", help="build/log the fold data (token counts) and exit")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer, AutoModelForImageTextToText, get_cosine_schedule_with_warmup
    from peft import LoraConfig, get_peft_model, PeftModel, set_peft_model_state_dict
    from safetensors.torch import load_file
    random.seed(CFG["seed"]); torch.manual_seed(CFG["seed"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    exs = build_examples(tok, a.train_fold, a.max_len)
    assert exs, f"no training examples built for fold {a.train_fold} (tokenizer {TOKENIZER})"
    n_tok = sum(len(e["ids"]) for e in exs); n_loss = sum(sum(e["mask"]) for e in exs)
    log(out, event="data", train_fold=a.train_fold, examples=len(exs), tokens=n_tok, loss_tokens=n_loss,
        games=sorted({e["game"] for e in exs}), cfg=CFG, max_len=a.max_len, base=BASE, tokenizer=TOKENIZER)
    if a.data_only:
        return
    model = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=CFG["rank"], lora_alpha=CFG["alpha"], lora_dropout=CFG["dropout"],
                      target_modules=CFG["target_regex"], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(out, event="model", trainable_params=trainable)
    base = model.get_base_model()
    body, head = base.model, base.lm_head
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CFG["lr"], weight_decay=0.0)
    steps_per_epoch = math.ceil(len(exs) / CFG["grad_accum"])
    total_steps = steps_per_epoch * CFG["epochs"]
    sched = get_cosine_schedule_with_warmup(opt, CFG["warmup"], total_steps)
    ck = out / "ckpt"
    state = {"epoch": 0, "pos": 0, "step": 0}
    if (ck / "progress.json").exists() and not a.dry_steps:
        state = json.loads((ck / "progress.json").read_text())
        set_peft_model_state_dict(model, load_file(str(ck / "adapter_model.safetensors")))
        opt.load_state_dict(torch.load(ck / "optimizer.pt", map_location="cuda"))
        sched.load_state_dict(torch.load(ck / "scheduler.pt"))
        log(out, event="resumed", **state)
    model.train()

    def save_ckpt():
        tmp = out / "ckpt.tmp"
        tmp.mkdir(exist_ok=True)
        model.save_pretrained(tmp)
        torch.save(opt.state_dict(), tmp / "optimizer.pt"); torch.save(sched.state_dict(), tmp / "scheduler.pt")
        (tmp / "progress.json").write_text(json.dumps(state))
        if ck.exists():
            import shutil; shutil.rmtree(ck)
        tmp.rename(ck)

    t0 = time.time(); seen_tok = 0
    for epoch in range(state["epoch"], CFG["epochs"]):
        order = list(range(len(exs))); random.Random(CFG["seed"] + epoch).shuffle(order)
        pos = state["pos"] if epoch == state["epoch"] else 0
        acc_loss, acc_n = 0.0, 0
        while pos < len(order):
            batch = order[pos:pos + CFG["grad_accum"]]
            for j in batch:
                e = exs[j]
                ids = torch.tensor([e["ids"]], device="cuda")
                m = torch.tensor(e["mask"], device="cuda")
                hs = body(input_ids=ids).last_hidden_state[0]
                sel = m[1:].nonzero().squeeze(-1)          # predict token t+1 from position t
                logits = head(hs[:-1][sel]).float()
                loss = torch.nn.functional.cross_entropy(logits, ids[0, 1:][sel])
                (loss * e["weight"] / len(batch)).backward()
                acc_loss += loss.item(); acc_n += 1; seen_tok += len(e["ids"])
                if a.dry_steps and acc_n >= a.dry_steps:
                    dt = time.time() - t0
                    log(out, event="dry", examples=acc_n, tokens=seen_tok, sec=round(dt, 1), tok_per_s=round(seen_tok / dt, 1),
                        mean_loss=round(acc_loss / acc_n, 4), peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
                    return
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            pos += len(batch); state.update(epoch=epoch, pos=pos, step=state["step"] + 1)
            if state["step"] % 5 == 0:
                dt = time.time() - t0
                log(out, event="step", **state, loss=round(acc_loss / max(1, acc_n), 4), lr=sched.get_last_lr()[0],
                    tok_per_s=round(seen_tok / dt, 1), elapsed_s=round(dt))
                acc_loss, acc_n = 0.0, 0
            if state["step"] % CFG["ckpt_every"] == 0:
                save_ckpt()
        state.update(epoch=epoch + 1, pos=0); save_ckpt()
        log(out, event="epoch_done", epoch=epoch + 1)
    final = out / "final"
    model.save_pretrained(final)
    (final / "xgpt_train_meta.json").write_text(json.dumps({"train_fold": a.train_fold, "cfg": CFG, "examples": len(exs),
                                                            "tokens": n_tok, "base": BASE, "max_len": a.max_len}))
    log(out, event="done", final=str(final))


if __name__ == "__main__":
    main()
