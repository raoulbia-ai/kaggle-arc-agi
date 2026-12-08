"""Iteration 2b: re-select checkpoints with a dev set balanced by CORRECTION TYPE.
No retraining. Uses the adapters saved by iteration 2.

Why: iteration 2's dev window was balanced on residual-nonzero, and on m0r0 every
one of its 20 nonzero cases was a "stop" correction while the test windows are
mostly "override" cases. Dev then rewarded the epochs that corrected nothing.
The decisive axis was the TYPE of correction, not its presence.

What changes: dev = 40 transitions from the never-trained remainder pool, sampled
round-robin across correction types present there (zero / stop / vector /
override, ~half nonzero). Selection metric unchanged: F1(all) on dev, best epoch
per repeat. Test numbers are the per-epoch scores already stored by iteration 2
for the same adapters -- nothing downstream is re-run, so nothing can drift.

Usage: python scripts/reselect_dev.py [tag=it2]
"""

import json
import pathlib
import random
import sys

import numpy as np
import torch

torch.cuda.set_per_process_memory_fraction(0.45)
sys.path.insert(0, "src")

from arc_action_economy.batching import generate_batched
from arc_action_economy.obj_data import load_split, load_transitions, score, _stratified
from arc_action_economy.residual import Heuristic, all_ok_answer, apply_answer, prompt, target

TAG = sys.argv[1] if len(sys.argv) > 1 else "it2"
GAMES = ["ar25", "m0r0", "sp80", "re86"]
MODEL = "Qwen/Qwen2.5-3B"
SPECS = ["2", "3", "2r", "3r"]


def ctype(t, h):
    tg = target(t[0], t[2], t[1], h).strip()
    if tg == all_ok_answer(t[0], t[1], h).strip():
        return "zero"
    part, _, extra = tg.partition(" + ")
    k = set()
    if extra:
        k.add("override")
    for tok in (part.split(" | ") if part and part != "none" else []):
        v = tok.split(" ", 1)[1] if " " in tok else ""
        if v == "stop":
            k.add("stop")
        elif v.startswith("->("):
            k.add("vector")
    return "+".join(sorted(k)) or "other"


def type_balanced_dev(game, n_dev=40, sample_seed=0):
    """Same pool construction as load_split (train = 360 stratified by event kind
    from the first 90%), then dev drawn round-robin across correction types from
    what is left. Train is identical to iteration 2's, so the saved adapters apply."""
    items, _ = load_transitions(game, 1)
    rng = random.Random(sample_seed * 7919 + 1)
    cut = int(len(items) * 0.9)
    pool = items[:cut]
    train = _stratified(pool, 360, rng)
    used = {id(t) for t in train}
    rest = [t for t in pool if id(t) not in used]
    h = Heuristic(train)
    by = {}
    for t in rest:
        by.setdefault(ctype(t, h), []).append(t)
    for v in by.values():
        rng.shuffle(v)
    # half the budget to "zero", the other half round-robin over the nonzero types present
    nz_types = [k for k in sorted(by) if k != "zero"]
    dev = by.get("zero", [])[: n_dev // 2]
    i = 0
    while len(dev) < n_dev and any(by[k] for k in nz_types):
        k = nz_types[i % len(nz_types)]
        if by[k]:
            dev.append(by[k].pop())
        i += 1
    dev = [t for t in rest if id(t) in {id(x) for x in dev}]
    return train, dev, h


from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
STOP_TOKEN = "<|endoftext|>" if "<|endoftext|>" in tok.get_vocab() else tok.eos_token
STOP_ID = tok.convert_tokens_to_ids(STOP_TOKEN)
base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
base.config.use_cache = True

report = {}
for g in GAMES:
    f = pathlib.Path(f"results/poc/objarms_{g}_s1_t232r3r_res_{MODEL.split('/')[-1]}_{TAG}.json")
    if not f.exists():
        print(f"{g}: no {TAG} result file"); continue
    d = json.load(open(f))
    train, dev, h = type_balanced_dev(g)
    comp = {}
    for t in dev:
        comp[ctype(t, h)] = comp.get(ctype(t, h), 0) + 1
    dev_prompts = [prompt(t[0], t[1], h) for t in dev]
    max_new = d["max_new"]
    print(f"\n== {g}: dev (type-balanced) {len(dev)} = {comp}")
    sel = {}
    for rep in range(3):
        dev_by_ep = {}
        for ep in range(1, 7):
            path = pathlib.Path(f"results/adapters/{g}_s1_{TAG}_r{rep}_e{ep}")
            if not path.exists():
                continue
            m = PeftModel.from_pretrained(base, str(path))
            m.eval()
            gens = generate_batched(m, tok, dev_prompts, max_new, STOP_ID, 16, stop_strings=["\n"])
            f1s = []
            for gg, t in zip(gens, dev):
                try:
                    f1s.append(score(apply_answer(gg["text"], t[0], t[1], h), t)["f1"])
                except (ValueError, IndexError, KeyError):
                    f1s.append(0.0)
            dev_by_ep[ep] = float(np.mean(f1s))
            del m
            torch.cuda.empty_cache()
        if not dev_by_ep:
            continue
        best_ep = max(dev_by_ep, key=lambda e: (dev_by_ep[e], -e))
        tests = {}
        for ts in SPECS:
            r = next(x for x in d["rows"] if x["arm"].startswith(f"C trained r{rep} e{best_ep} ") and str(x.get("test_seed")) == ts)
            tests[ts] = r["f1_all"]
        sel[rep] = {"epoch": best_ep, "dev": dev_by_ep, "test": tests}
        print(f"   repeat {rep}: new dev F1 by epoch {[round(dev_by_ep[e],3) for e in sorted(dev_by_ep)]} -> e{best_ep} | "
              f"test " + " ".join(f"{ts}:{tests[ts]:.3f}" for ts in SPECS))
    floors = {ts: next(x for x in d["rows"] if str(x.get("test_seed")) == ts and x.get("heur_floor") is not None)["heur_floor"] for ts in SPECS}
    verdict = {ts: min(s["test"][ts] for s in sel.values()) > floors[ts] for ts in SPECS}
    print(f"   heuristic {' '.join(f'{ts}:{floors[ts]:.3f}' for ts in SPECS)} | worst-of-3 beats: {verdict}")
    report[g] = {"dev_composition": comp, "selected": sel, "floors": floors, "beats": verdict}

pathlib.Path(f"results/poc/reselect_{TAG}b.json").write_text(json.dumps(report, indent=1))
n_rule = sum(1 for g in report if report[g]["beats"]["2"] and report[g]["beats"]["3"])
n_rand = sum(1 for g in report if report[g]["beats"]["2r"] and report[g]["beats"]["3r"])
print(f"\nRE-SELECTED ({TAG}b): games beating the heuristic on both seeking windows {n_rule}/4 | on both random-play windows {n_rand}/4")
