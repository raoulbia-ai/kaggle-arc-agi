"""Phase 0 gate: is a candidate model usable for this task at all?

Cheap checks before committing GPU hours. Four risks, all from the model card
and config.json rather than guessed:

  1. "every answer opens with a <think> block", no documented off switch. Our
     prompts are RAW COMPLETIONS, not chat templates, so thinking may not fire
     at all -- but if it does, arm B (the control the whole claim rests on)
     cannot produce a parseable answer, and arm C would look like a win it did
     not earn. That is the exact artefact arm B exists to prevent.
  2. architectures = ["Qwen3_5ForConditionalGeneration"] with a vision
     sub-config -- NOT a plain causal LM. Does AutoModelForCausalLM even load
     it?
  3. LoRA target_modules="all-linear" would attach adapters to the vision tower
     as well: wasted parameters and time.
  4. "Greedy decoding on long generations is a known repetition-loop failure
     mode" -- and we decode greedily with answers up to 1356 tokens.

Usage: /home/raoulbia/.python-vllm-custom/bin/python -u scripts/gate_model.py [model]
"""

import re
import sys
import time

import torch

sys.path.insert(0, "src")

from arc_action_economy.poc_data import load_pairs, split

MODEL = sys.argv[1] if len(sys.argv) > 1 else "empero-ai/Qwen3.8-2B-Distill"
GAME, SEED, N_SHOT = "re86", 1, 3

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text: str) -> tuple[str, bool]:
    """Remove a reasoning block. Returns (clean_text, had_think)."""
    had = "<think>" in text
    out = THINK_RE.sub("", text)
    if had and "</think>" not in text:      # unterminated: the whole thing is thinking
        out = ""
    return out.strip(), had


def repetition_score(text: str, n: int = 8) -> float:
    """Share of repeated n-grams -- high means a repetition loop."""
    toks = text.split()
    if len(toks) < 2 * n:
        return 0.0
    grams = [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


print(f"=== Phase 0 gate: {MODEL} ===\n")

from transformers import AutoConfig, AutoTokenizer

cfg = AutoConfig.from_pretrained(MODEL)
print(f"architectures : {getattr(cfg, 'architectures', None)}")
print(f"model_type    : {getattr(cfg, 'model_type', None)}")
print(f"has vision_config: {hasattr(cfg, 'vision_config')}")
print(f"config.eos_token_id: {getattr(cfg, 'eos_token_id', None)}")

tok = AutoTokenizer.from_pretrained(MODEL)
print(f"tokenizer.eos : {tok.eos_token!r} id={tok.eos_token_id}")
print(f"tokenizer.pad : {tok.pad_token!r} id={tok.pad_token_id}")
print(f"padding_side  : {tok.padding_side}  (generation needs 'left')")

# --- risk 2: does our loader work at all? -------------------------------
from transformers import AutoModelForCausalLM

t0 = time.monotonic()
loaded_with = "AutoModelForCausalLM"
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
except Exception as e:                                     # noqa: BLE001
    print(f"\n!! AutoModelForCausalLM FAILED: {type(e).__name__}: {e}")
    import transformers

    cls_name = cfg.architectures[0]
    loaded_with = cls_name
    print(f"   retrying with the class the config names: {cls_name}")
    model = getattr(transformers, cls_name).from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda")
print(f"\nloaded via {loaded_with} in {time.monotonic()-t0:.0f}s: "
      f"{sum(p.numel() for p in model.parameters())/1e9:.2f}B params")

gen_cfg = getattr(model, "generation_config", None)
print(f"generation_config.eos_token_id: {getattr(gen_cfg, 'eos_token_id', None)}")

# --- risk 5 (F19): how much of this model is linear attention? ---------
# This is the check that would have saved a week. Our task is near-pure exact
# recall -- read a grid, emit precise coordinates -- and linear attention
# compresses associations into a fixed-size state, losing exactly that. The
# previous model was 18 of 24 layers linear, and its errors were coordinates
# offset by a constant rather than random: the signature of degraded recall.
# Read config.layer_types, which is authoritative. Counting from module or
# weight names looks equivalent and is not: an earlier version of this check
# sampled only the first few weight shards and reported 74% full attention for
# a model that is 25%, which produced a confident wrong finding (F20, retracted).
_t = getattr(cfg, "text_config", cfg)
_types = list(getattr(_t, "layer_types", []) or [])
if _types:
    n_full = sum(1 for x in _types if x == "full_attention")
    n_lin = sum(1 for x in _types if x == "linear_attention")
else:
    n_full = getattr(_t, "num_hidden_layers", 0) or 0
    n_lin = 0
print(f"\nattention: {n_full} full, {n_lin} linear = "
      f"{100*n_full/max(n_full+n_lin,1):.1f}% full attention")
if n_lin > n_full:
    print("  !! mostly LINEAR attention -- weak at exact recall/copying (F19).")
    print("     This task is mostly exact recall. Expect coordinate drift.")
elif n_lin == 0:
    print("  full attention throughout -- suited to the exact-recall shape of this task")

# --- risk 3: what would all-linear actually target? --------------------
lin = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
vis = [n for n in lin if "vis" in n.lower() or "image" in n.lower() or "video" in n.lower()]
print(f"\nlinear layers total {len(lin)} | looking like vision {len(vis)}")
if vis:
    print(f"  e.g. {vis[:3]}")
    print("  -> 'all-linear' would attach LoRA to these; restrict to the language model")

# --- risks 1 and 4: what does it actually emit on OUR prompt format? ---
pairs, _ = load_pairs(GAME, SEED)
train, test = split(pairs)
shots = train[-N_SHOT:]
shot_text = "".join(p + t + "\n\n" for p, t in shots)

model.eval()
for arm, prefix, cap in [("A cold", "", 1200), ("B in-context", shot_text, 1200)]:
    print(f"\n--- {arm}: 3 questions, cap {cap} tokens ---")
    for prompt, truth in test[:3]:
        ids = tok(prefix + prompt, return_tensors="pt").to("cuda")
        t0 = time.monotonic()
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=cap, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        new = out[0][ids["input_ids"].shape[1]:]
        raw = tok.decode(new, skip_special_tokens=True)
        clean, had_think = strip_think(raw)
        first = clean.split("\n")[0].strip()
        print(f"  in {len(ids['input_ids'][0]):5d} tok -> out {len(new):4d} tok "
              f"in {time.monotonic()-t0:5.1f}s | <think> {had_think} | "
              f"repetition {repetition_score(raw):.2f} | hit cap {len(new) >= cap}")
        print(f"    truth: {truth.strip()[:70]}")
        print(f"    pred : {first[:70] if first else '(nothing after stripping)'}")

print("\n=== gate summary ===")
print("Usable if: model loads, <think> is absent or strippable, answers are not")
print("repetition loops, and arm B produces something parseable.")
