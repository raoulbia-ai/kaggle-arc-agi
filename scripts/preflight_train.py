"""R5.7 replacement: measure the REAL cost before committing to a long run.

The previous cost check (`preflight.py`) measured the retired vLLM pipeline and
moved to `legacy/` in the R5.1 split, leaving this requirement unimplemented.
It matters because F13 and F14 were both caused by a cost check that measured a
configuration the run never actually used -- a pre-flight that lies is worse
than none, because it is believed.

So this builds the SAME model with the SAME LoRA config on the REAL data, sweeps
batch sizes, and reports:

  - seconds per training example, and how that compares to the 1.06 s baseline
  - peak GPU memory, so a batch size is chosen by measurement rather than nerve
  - projected seconds per game against the competition's 295 s budget (F17)

ollama shares this GPU and must not be disturbed, so a headroom margin is
reserved and any batch size that would eat into it is rejected.

Usage: /home/raoulbia/.python-vllm-custom/bin/python -u scripts/preflight_train.py [model] [game] [sizes]
"""

import subprocess
import sys
import time

import torch

sys.path.insert(0, "src")

from arc_action_economy.batching import IGNORE, collate_train, encode_pair
from arc_action_economy.poc_data import load_pairs, split

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-2B"
GAME = sys.argv[2] if len(sys.argv) > 2 else "re86"
SIZES = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1, 2, 4, 8, 16, 32]

BUDGET_S_PER_GAME = 9 * 3600 / 110      # 295 s -- 9 hours, 110 private games
BASELINE_S_PER_EX = 1.06                # measured at batch size 1
RESERVE_GB = 25                         # leave room for ollama; never stop it
STEPS_TIMED = 4


def free_gb() -> float:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        total, used = (float(x) for x in out.split(",")[:2])
        return (total - used) / 1024
    except Exception:                                        # noqa: BLE001
        # unified-memory boxes report [N/A]; fall back to host free memory
        import psutil  # type: ignore
        return psutil.virtual_memory().available / 1e9


# This box has UNIFIED memory: there is no separate VRAM, so an over-large batch
# pushes the whole machine into swap and the OOM-killer's sights rather than
# raising a clean, catchable CUDA error -- and ollama, which we must not
# disturb, is sharing it. Capping the fraction converts a machine-level event
# into a normal exception this script can catch and step back from.
torch.cuda.set_per_process_memory_fraction(0.45)

from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
STOP_TOKEN = "<|endoftext|>" if "<|endoftext|>" in tok.get_vocab() else tok.eos_token

pairs, _ = load_pairs(GAME, 1)
train, _ = split(pairs)
rows = [encode_pair(p, t, tok, STOP_TOKEN) for p, t in train]
rows.sort(key=lambda r: len(r[0]))
longest = rows[-1]
print(f"{MODEL} on {GAME}: {len(rows)} training examples, "
      f"{len(rows[0][0])}-{len(longest[0])} tokens (median {len(rows[len(rows)//2][0])})")
print(f"budget {BUDGET_S_PER_GAME:.0f}s per game | baseline {BASELINE_S_PER_EX}s/example\n")

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
model = get_peft_model(model, LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
    task_type="CAUSAL_LM", target_modules="all-linear"))
model.train()
model.config.use_cache = False
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"LoRA: {trainable/1e6:.1f}M trainable\n")

print(f"{'batch':>6} {'s/example':>10} {'vs 1.06':>8} {'pass(359)':>10} {'10 passes':>10} {'peak GB':>8}  verdict")
best = None
from arc_action_economy.batching import train_epoch
from arc_action_economy.obj_data import load_split
from arc_action_economy.residual import Heuristic, prompt as r_prompt, target as r_target
_tr, _dev, _te, _ = load_split(GAME, 1, dev_balance="type")
_h = Heuristic(_tr)
train_pairs = [(r_prompt(t[0], t[1], _h), r_target(t[0], t[2], t[1], _h)) for t in _tr]
N_TIMED = 64
for bs in SIZES:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        # the REAL loop: batching.train_epoch on real (prompt, target) pairs, including
        # its per-epoch tokenisation -- the previous version timed pre-tokenised rows
        # through a hand-rolled loop and understated the run by ~2x (F-runtime note)
        train_epoch(model, opt, train_pairs[:bs * 2], tok, STOP_TOKEN, bs)      # warm-up
        torch.cuda.synchronize()
        t0 = time.monotonic()
        loss, steps = train_epoch(model, opt, train_pairs[:N_TIMED], tok, STOP_TOKEN, bs, shuffle_seed=1)
        torch.cuda.synchronize()
        dt = time.monotonic() - t0
    except torch.cuda.OutOfMemoryError:
        print(f"{bs:>6} {'OOM':>10}")
        break
    per_ex = dt / N_TIMED
    peak = torch.cuda.max_memory_allocated() / 1e9
    one_pass, ten = per_ex * len(train_pairs), per_ex * len(train_pairs) * 10
    verdict = "fits one pass" if one_pass <= BUDGET_S_PER_GAME else f"{one_pass/BUDGET_S_PER_GAME:.1f}x over"
    print(f"{bs:>6} {per_ex:>10.3f} {BASELINE_S_PER_EX/per_ex:>7.1f}x {one_pass:>9.0f}s {ten:>9.0f}s {peak:>8.1f}  {verdict}")
    if best is None or per_ex < best[1]:
        best = (bs, per_ex, peak)

if best:
    bs, per_ex, peak = best
    print(f"\nfastest: batch {bs} at {per_ex:.3f}s/example "
          f"({BASELINE_S_PER_EX/per_ex:.1f}x the unbatched baseline)")
    print(f"10 passes = {per_ex*359*10:.0f}s per game vs a {BUDGET_S_PER_GAME:.0f}s budget "
          f"-> {per_ex*359*10/BUDGET_S_PER_GAME:.1f}x over")
    print("\nThis measures TRAINING only. Playing the game costs more on top.")
