"""Adapter fidelity (F32 follow-up, inference-engineering memo §4): how far does a game's trained
LoRA move the model's next-token distribution on prompts that have nothing to do with the game?

  python scripts/adapter_fidelity.py [--games ar25,cd82,...] [--epoch 6] [--rep 0]

Reports, per adapter, mean KL(base || base+adapter) in nats over a fixed set of general prompts
(next-token distribution at every position, teacher-forced), plus the same on the game's own
residual prompts for contrast. Small = the adapter is narrow; large = it perturbs the model.
"""
import argparse, glob, json, pathlib, sys
import torch
sys.path.insert(0, "src")
from peft import PeftModel
from arc_action_economy.agent_play import PlayAgent
from arc_action_economy.obj_data import load_transitions
from arc_action_economy.residual import Heuristic, prompt as r_prompt, target as r_target

GENERAL = [
    "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is",
    "Water boils at 100 degrees Celsius at sea level. Ice melts at",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\nprint(fibonacci(10))",
    "Once upon a time, in a small village by the sea, there lived an old fisherman who",
    "Q: What is 17 + 26?\nA: 43\nQ: What is 9 * 8?\nA:",
    "The three primary colours are red, blue and yellow. Mixing red and blue gives",
    "In chess, the knight moves in an L shape: two squares in one direction and one square",
    "To make a cup of tea, first boil the water, then",
]

ap = argparse.ArgumentParser()
ap.add_argument("--games", default="")
ap.add_argument("--epoch", type=int, default=6)
ap.add_argument("--rep", type=int, default=0)
a = ap.parse_args()
games = a.games.split(",") if a.games else sorted({p.split("/")[-1].split("_")[0] for p in glob.glob(f"results/adapters/*_s1_it3_r{a.rep}_e{a.epoch}")})
base, tok = PlayAgent.load_base()


@torch.no_grad()
def logprobs(m, texts):
    out = []
    for t in texts:
        ids = tok(t, return_tensors="pt").input_ids.to("cuda")
        out.append(torch.log_softmax(m(ids).logits[0].float(), dim=-1))
    return out


def kl(p_list, q_list):
    vals = []
    for lp, lq in zip(p_list, q_list):
        vals.append((lp.exp() * (lp - lq)).sum(-1).mean().item())
    return sum(vals) / len(vals)


base_general = logprobs(base, GENERAL)
rows = {}
for g in games:
    path = f"results/adapters/{g}_s1_it3_r{a.rep}_e{a.epoch}"
    if not pathlib.Path(path).exists():
        continue
    ts = load_transitions(g, 1, n=400)[0][:140]; heur = Heuristic(ts[:120])
    own = [r_prompt(t[0], t[1], heur) + r_target(t[0], t[2], t[1], heur) for t in ts[120:128]]
    base_own = logprobs(base, own)
    m = PeftModel.from_pretrained(base, path); m.eval()
    kg = kl(base_general, logprobs(m, GENERAL)); ko = kl(base_own, logprobs(m, own))
    rows[g] = {"kl_general": kg, "kl_own_prompts": ko}
    print(f"{g}: KL(base||adapter) general {kg:.4f} nats | own residual prompts {ko:.4f} nats", flush=True)
    base = m.unload()
if rows:
    out = pathlib.Path(f"results/poc/adapter_fidelity_r{a.rep}_e{a.epoch}.json"); out.write_text(json.dumps(rows, indent=1))
    mg = sum(r["kl_general"] for r in rows.values()) / len(rows); mo = sum(r["kl_own_prompts"] for r in rows.values()) / len(rows)
    print(f"\nmean over {len(rows)} adapters: general {mg:.4f} nats | own prompts {mo:.4f} nats -> {out}")
