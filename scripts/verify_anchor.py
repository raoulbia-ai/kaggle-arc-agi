"""Is the new loss number a redefinition, or a broken refactor?

The old per-example loop reported first-pass loss 0.2663 on re86/Qwen3.5-2B.
The batched code reports 0.107. Either the refactor changed what the model is
trained on -- which would invalidate every number after it -- or the two are
measuring different statistics of the same thing.

The batched code weights each example by its number of supervised tokens; the
old code averaged per-example losses equally. If long answers are easier per
token, token-weighting pulls the mean down with nothing being wrong.

This computes BOTH statistics from the SAME forward passes on the same
untrained weights, so the only thing that can differ is the weighting.

Usage: /home/raoulbia/.python-vllm-custom/bin/python -u scripts/verify_anchor.py [model] [n]
"""

import sys

import numpy as np
import torch

sys.path.insert(0, "src")

from arc_action_economy.batching import IGNORE, collate_train, encode_pair
from arc_action_economy.poc_data import load_pairs, split

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-2B"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 64

from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
STOP_TOKEN = "<|endoftext|>" if "<|endoftext|>" in tok.get_vocab() else tok.eos_token

pairs, _ = load_pairs("re86", 1)
train, _ = split(pairs)
sample = train[:N]

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
model.eval()
model.config.use_cache = False

per_example, n_tokens = [], []
with torch.no_grad():
    for p, t in sample:
        row = encode_pair(p, t, tok, STOP_TOKEN)
        ids, mask, lab = collate_train([row], tok.pad_token_id)
        per_example.append(float(model(input_ids=ids, attention_mask=mask, labels=lab).loss))
        n_tokens.append(int((lab != IGNORE).sum()))

unweighted = float(np.mean(per_example))
weighted = float(np.average(per_example, weights=n_tokens))

print(f"\n{MODEL}, {N} training examples, UNTRAINED weights\n")
print(f"  mean of per-example losses (old code's statistic)  {unweighted:.4f}")
print(f"  token-weighted mean        (new code's statistic)  {weighted:.4f}")
print(f"  ratio {weighted/unweighted:.3f}")

# does answer length correlate with per-token difficulty? that is the mechanism
r = float(np.corrcoef(n_tokens, per_example)[0, 1])
print(f"\n  correlation between answer length and per-example loss: {r:+.3f}")
print(f"  short answers (<{int(np.median(n_tokens))} tok): mean loss "
      f"{np.mean([l for l, n in zip(per_example, n_tokens) if n < np.median(n_tokens)]):.4f}")
print(f"  long  answers: mean loss "
      f"{np.mean([l for l, n in zip(per_example, n_tokens) if n >= np.median(n_tokens)]):.4f}")

print("\nVERDICT")
if weighted < unweighted * 0.75:
    print("  The two statistics genuinely differ on identical forward passes.")
    print("  The drop from 0.2663 to ~0.10 is a REDEFINITION, not a broken refactor:")
    print("  long answers are easier per token and token-weighting favours them.")
else:
    print("  The weighting does NOT explain the gap. Something else changed in the")
    print("  refactor and every number produced by it is suspect until found.")
