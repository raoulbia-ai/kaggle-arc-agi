"""PRD v3: the three arms at OBJECT level, batched, cost beside every score.

Same design as poc_arms.py (kept as the v2 reference), different representation:

  prompt   O: A 9@(34,21) 3x8 | B 4@(37,21) 3x8   <- perception, by code
           A: right
           T:
  answer    A (34,21)->(37,21)                    <- the rule, by the model
  scoring  render the answer back to cells -> cell_metrics, v2 floors comparable

  A  cold        no help
  B  in-context  K past transactions in the prompt (shots varied per repeat)
  C  trained     the same transactions trained into the weights (seed varied)

Three model-free floors: no-change, replay-last-effect, and per-action mean
move. A model that cannot beat all three has learned nothing worth having.

Usage:
  python -u scripts/poc_arms_obj.py --model M --game toy_walls --seed 1 \
      --arms A,B,C --repeats 3 --epochs 6 --eval-at 2,4,6
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

torch.cuda.set_per_process_memory_fraction(0.45)   # unified memory; ollama shares it
sys.path.insert(0, "src")

from arc_action_economy.batching import generate_batched, train_epoch
from arc_action_economy.encoding import BORDER, ENCODING_VERSION, transition_delta
from arc_action_economy.lora import attach_lora
from arc_action_economy.obj_data import OBJFMT_VERSION, floors, load_transitions, score, split, to_pair

BUDGET_S_PER_GAME = 9 * 3600 / 110

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-3B")
ap.add_argument("--game", default="toy_walls")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--arms", default="A,B,C")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--eval-at", default="2,4,6")
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--gen-batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--n-shots", default="8", help="comma list of shot counts for arm B, e.g. 8,32")
ap.add_argument("--test-seed", type=int, default=None,
                help="evaluate on the held-out window of a DIFFERENT playthrough (train stays on --seed)")
ap.add_argument("--tag", default="")
ap.add_argument("--resume", action="store_true", help="reuse completed evals from an existing output JSON; redo only incomplete configs/repeats")
# Training-dynamics options. Defaults reproduce the first G2s runs exactly; the
# flags exist because toy_walls r0 went 0.175 -> 0.975 -> 0.475 across epochs
# 2/4/6 with the LOWEST loss at the collapsed end: a single end-of-training
# checkpoint at a constant LR is a coin toss on which side of the always-none
# collapse it lands.
ap.add_argument("--conn8", action="store_true", help="8-connectivity perception (objfmt2)")
ap.add_argument("--residual", action="store_true",
                help="formulation B: heuristic proposal in the prompt, model outputs only the correction")
ap.add_argument("--test-n", type=int, default=None, help="force the test recording length (400 = memo random-play windows)")
ap.add_argument("--save-adapters", action="store_true", help="save the LoRA adapter after every epoch (results/adapters/)")
ap.add_argument("--dev-balance", default=None, help="'residual' = dev ~50% heuristic-wrong (lock-1 amendment, it2)")
ap.add_argument("--test-seeds", default=None,
                help="comma list of playthroughs to evaluate on (locks 4/5); train/dev stay on --seed")
ap.add_argument("--lr-decay", action="store_true", help="linear decay of the LR to 0 over training")
ap.add_argument("--dev", type=int, default=0,
                help="hold out the LAST n TRAINING transitions as a dev set; report the test score of "
                     "the epoch that was best on dev, beside the last epoch. Dev comes from train, "
                     "never from the test window.")
a = ap.parse_args()
ARMS = a.arms.split(",")
EVAL_AT = [int(x) for x in a.eval_at.split(",") if x]
if a.seed != 1:
    print(f"!! seed {a.seed} is FROZEN - run once, do not iterate on it\n")

items, src = load_transitions(a.game, a.seed, a.conn8)
from arc_action_economy.objects import fmt_version
from arc_action_economy.obj_data import strongest_floor, load_split
from arc_action_economy.residual import RESIDUAL_VERSION, Heuristic, all_ok_answer, apply_answer
from arc_action_economy.residual import prompt as r_prompt, target as r_target
OBJFMT_VERSION = fmt_version(a.conn8) + (f"+{RESIDUAL_VERSION}" if a.residual else "")
N_SHOTS = [int(x) for x in a.n_shots.split(",")]
# a test set is "<seed>" (4,000-step seeking playthrough, stratified last-10% window) or
# "<seed>r" (the memo's 400-step random-play playthrough, its last-40 window)
TEST_SPECS = [x.strip() for x in a.test_seeds.split(",")] if a.test_seeds else ([str(a.test_seed)] if a.test_seed else [str(a.seed)])
TEST_SEEDS = TEST_SPECS
train, test = split(items)
if a.test_seeds:
    # bounded-iteration path: stratified train/dev from --seed (dev REMOVED from
    # training, lock 1); test sets from each playthrough in --test-seeds
    train, dev, _, src = load_split(a.game, a.seed, a.conn8, dev_balance=a.dev_balance)
    def _load_test(spec):
        seed_i, rnd = (int(spec[:-1]), True) if spec.endswith("r") else (int(spec), False)
        return load_split(a.game, a.seed, a.conn8, test_seed=seed_i, test_n=(400 if rnd else a.test_n),
                          dev_balance=a.dev_balance)[2]
    tests = {ts: _load_test(ts) for ts in TEST_SEEDS}
    test = tests[TEST_SEEDS[0]]
    a.dev = 0                      # dev is already carved out; do not cut train again
    # floors and the strongest-floor bar, taken as the MAX over the test playthroughs
    fl = floors(train + test, n_test=len(test))
    from arc_action_economy.obj_data import strongest_floor_split
    _sfs = [strongest_floor_split(a.game, a.seed, int(ts.rstrip("r")), test_n=(400 if ts.endswith("r") else a.test_n),
                                  dev_balance=a.dev_balance) for ts in TEST_SEEDS]
    sf = {"changed": max(x["changed"] for x in _sfs), "all": max(x["all"] for x in _sfs),
          "by_conn": {ts: x["by_conn"] for ts, x in zip(TEST_SEEDS, _sfs)}}
    from arc_action_economy.residual import Heuristic as _H, all_ok_answer as _ok, target as _tg
    _h = _H(train); _nz = sum(1 for t in dev if _tg(t[0], t[2], t[1], _h).strip() != _ok(t[0], t[1], _h).strip())
    print(f"[lock 1 amended] dev residual-nonzero {_nz}/{len(dev)}")
    print(f"[locks 1/5] train {len(train)} (dev {len(dev)} removed) | test per playthrough "
          f"{ {k: len(v) for k, v in tests.items()} }")
elif a.test_seed is not None:
    # cross-playthrough: the held-out window comes from another recording of the
    # same game. Train/dev stay on --seed. Floors are computed on the test
    # playthrough's own history so replay/mean-move have the same information.
    items_t, _ = load_transitions(a.game, a.test_seed, a.conn8)
    test = split(items_t)[1]
    fl = floors(items_t)
    sf = strongest_floor(a.game, a.test_seed)
else:
    fl = floors(items)
    sf = strongest_floor(a.game, a.seed)
# THE BAR is the strongest floor across connectivities on the same cells (F24)
floor = sf["changed"]
floor_all = sf["all"]
if not a.test_seeds:
    dev = train[-a.dev:] if a.dev else []
    if a.dev:
        train = train[:-a.dev]
HEUR = Heuristic(train) if a.residual else None
def pair_of(t):
    if a.residual:
        return r_prompt(t[0], t[1], HEUR), r_target(t[0], t[2], t[1], HEUR)
    return to_pair(t)
train_pairs = [pair_of(t) for t in train]
dev_pairs = [pair_of(t) for t in dev]
test_pairs = [pair_of(t) for t in test]
if a.residual:
    # lock 3: the bar is the heuristic the model is given -- all-"ok" -- or the
    # strongest floor across connectivities, whichever is higher; per test playthrough
    def heur_floor(ts_items):
        return float(np.mean([score(apply_answer(all_ok_answer(t[0], t[1], HEUR), t[0], t[1], HEUR), t)["f1"]
                              for t in ts_items]))
    HEUR_FLOORS = {ts: heur_floor(v) for ts, v in (tests.items() if a.test_seeds else {a.seed: test}.items())}
    floor_all = max(floor_all, max(HEUR_FLOORS.values()))
    floor = max(floor, max(HEUR_FLOORS.values()))
    print(f"[lock 3] heuristic (all-ok) floor per test playthrough {HEUR_FLOORS} -> BAR ALL {floor_all:.4f}")
live_idx = [i for i, t in enumerate(test) if transition_delta(t[3], t[4]) != ""]
max_new = int(max(len(t.split()) for _, t in train_pairs) * 6 * 1.5) + 16

print(f"game {a.game} seed {a.seed} | {src.name} | {ENCODING_VERSION} border={BORDER} | {OBJFMT_VERSION}")
print(f"train {len(train)}  test {len(test)} ({len(live_idx)} with a real change)  max_new {max_new}")
print(f"floors (changed only): no-change {fl['no_change']:.4f} | replay {fl['replay']:.4f} | "
      f"mean-move {fl['mean_move']:.4f}  -> beat {floor:.4f}")
print(f"floors (ALL test)     : no-change {fl['no_change_all']:.4f} | replay {fl['replay_all']:.4f} | "
      f"mean-move {fl['mean_move_all']:.4f}   (mean shift {fl['mean_shift']})")
print(f"BAR = strongest floor across connectivities (F24): changed {floor:.4f} | ALL {floor_all:.4f}  "
      f"{sf['by_conn']}" + (f"   [cross-playthrough: test on seed {a.test_seed}]" if a.test_seed else ""))
print(f"budget {BUDGET_S_PER_GAME:.0f}s per game\n")

from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
STOP_TOKEN = "<|endoftext|>" if "<|endoftext|>" in tok.get_vocab() else tok.eos_token
STOP_ID = tok.convert_tokens_to_ids(STOP_TOKEN)
ptoks = [len(tok(p).input_ids) for p, _ in train_pairs]
atoks = [len(tok(t).input_ids) for _, t in train_pairs]
print(f"prompt tokens: mean {np.mean(ptoks):.0f} max {max(ptoks)} | answer tokens: mean {np.mean(atoks):.0f} max {max(atoks)}"
      f"   (v2 was ~586 / ~323)\n")

results: list[dict] = []
out = pathlib.Path(f"results/poc/objarms_{a.game}_s{a.seed}{'_t' + str(a.test_seed) if a.test_seed else ''}"
                   f"{'_t' + a.test_seeds.replace(',', '') if a.test_seeds else ''}{'_res' if a.residual else ''}"
                   f"_{a.model.split('/')[-1]}{'_' + a.tag if a.tag else ''}.json")
out.parent.mkdir(parents=True, exist_ok=True)

# --resume (2026-08-29): the JSON is written incrementally, so a killed run leaves every
# completed evaluation behind. Reuse those rows; redo only configs/repeats that are incomplete.
if a.resume and out.exists():
    try:
        results = [r for r in json.loads(out.read_text()).get("rows", []) if "arm" in r]
    except (ValueError, KeyError):
        results = []
    print(f"[resume] {out.name}: {len(results)} rows reused", flush=True)


def _tags(tag):
    return [f"{tag} t{ts}" for ts in TEST_SEEDS] if a.test_seeds else [tag]


def _complete(tag):
    have = {r["arm"] for r in results}
    return all(t in have for t in _tags(tag))


def _drop(prefix):
    n = len(results)
    results[:] = [r for r in results if not r["arm"].startswith(prefix)]
    if n - len(results):
        print(f"[resume] dropped {n - len(results)} partial rows '{prefix}*'", flush=True)


def save():
    out.write_text(json.dumps({
        "game": a.game, "seed": a.seed, "model": a.model, "encoding": ENCODING_VERSION,
        "objfmt": OBJFMT_VERSION, "border": BORDER, "n_train": len(train), "n_test": len(test),
        "batch": a.batch, "gen_batch": a.gen_batch, "lr": a.lr, "epochs": a.epochs, "eval_at": EVAL_AT,
        "n_shots": N_SHOTS, "test_seed": a.test_seed, "max_new": max_new, "stop_token": STOP_TOKEN,
        "bar_changed": floor, "bar_all": floor_all, "floor_by_conn": sf["by_conn"],
        "prompt_tokens_mean": float(np.mean(ptoks)), "answer_tokens_mean": float(np.mean(atoks)),
        "floors": {k: v for k, v in fl.items() if k != "mean_shift"},
        "budget_s_per_game": BUDGET_S_PER_GAME, "rows": results}, indent=1))


def dev_score(model):
    """F1 on ALL dev transitions -- for checkpoint selection only, never reported as a result."""
    if not dev:
        return float("nan")
    gens = generate_batched(model, tok, [p for p, _ in dev_pairs], max_new, STOP_ID, a.gen_batch,
                            stop_strings=["\n"])
    def sc(g, t):
        if not a.residual:
            return score(g["text"], t)["f1"]
        try:
            return score(apply_answer(g["text"], t[0], t[1], HEUR), t)["f1"]
        except (ValueError, IndexError, KeyError):
            return 0.0
    return float(np.mean([sc(g, t) for g, t in zip(gens, dev)]))


def evaluate(model, tag, prefix="", gen_batch=None, extra=None):
    t0 = time.monotonic()
    gens = generate_batched(model, tok, [prefix + p for p, _ in test_pairs], max_new, STOP_ID,
                            gen_batch or a.gen_batch, stop_strings=["\n"])
    dt = time.monotonic() - t0
    rows = []
    for g, t, (_, truth) in zip(gens, test, test_pairs):
        if a.residual:
            try:
                tx_text = apply_answer(g["text"], t[0], t[1], HEUR)
                m = score(tx_text, t)
            except (ValueError, IndexError, KeyError):
                m = score("", t); m["parse_ok"] = False
        else:
            m = score(g["text"], t)
        rows.append({"pred": g["text"][:1000], "truth": truth.strip()[:1000], "n_new": g["n_new"],
                     "hit_cap": g["hit_cap"], "prompt_tail": (test_pairs[len(rows)][0].split("\n")[-2] if a.residual else ""), **m})
    live = [rows[i] for i in live_idx]
    rec = {"arm": tag,
           "f1_live": float(np.mean([r["f1"] for r in live])) if live else float("nan"),
           "vs_floor": (float(np.mean([r["f1"] for r in live])) - floor) if live else float("nan"),
           "exact": float(np.mean([r["exact"] for r in live])) if live else float("nan"),
           "f1_all": float(np.mean([r["f1"] for r in rows])),
           "vs_floor_all": float(np.mean([r["f1"] for r in rows])) - floor_all,
           "exact_all": float(np.mean([r["exact"] for r in rows])),
           "parse_ok": float(np.mean([r["parse_ok"] for r in rows])),
           "none_rate": float(np.mean([r["pred"].strip() == "none" for r in rows])),
           "allok_rate": float(np.mean([("stop" not in r["pred"] and "->(" not in r["pred"] and " + " not in r["pred"]) for r in rows])) if a.residual else None,
           "cap_rate": float(np.mean([r["hit_cap"] for r in rows])),
           "mean_new_tokens": float(np.mean([r["n_new"] for r in rows])),
           "sec_per_q": dt / len(test), "eval_seconds": dt, **(extra or {})}
    results.append(rec | {"samples": rows})      # all rows: subsets are scored post hoc
    save()
    coll = "  <-- COLLAPSED to always-none" if rec["none_rate"] > 0.95 else ""
    print(f"  {tag:22} F1(changed) {rec['f1_live']:.4f} {rec['vs_floor']:+.4f} | "
          f"F1(all) {rec['f1_all']:.4f} {rec['vs_floor_all']:+.4f} | exact(all) {rec['exact_all']:.2f} | "
          f"parsed {rec['parse_ok']:.2f} | none {rec['none_rate']:.2f} | {rec['mean_new_tokens']:.0f} tok | "
          f"{rec['sec_per_q']:.1f}s/q{coll}", flush=True)
    return rec


_evaluate_one = evaluate


def evaluate(model, tag, prefix="", gen_batch=None, extra=None):
    """Under --test-seeds, score every test playthrough; the tag carries the seed."""
    global test, test_pairs, live_idx
    if not a.test_seeds:
        return _evaluate_one(model, tag, prefix, gen_batch, extra)
    recs = []
    for ts in TEST_SEEDS:
        test = tests[ts]; test_pairs = [pair_of(t) for t in test]
        live_idx = [i for i, t in enumerate(test) if transition_delta(t[3], t[4]) != ""]
        recs.append(_evaluate_one(model, f"{tag} t{ts}", prefix, gen_batch,
                                  (extra or {}) | {"test_seed": ts, "heur_floor": HEUR_FLOORS.get(ts) if a.residual else None}))
    return recs[0]


def fresh():
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    m.config.use_cache = True
    return m


if "A" in ARMS and a.resume and _complete("A cold"):
    print("[resume] arm A complete, skipped", flush=True)
elif "A" in ARMS:
    _drop("A cold")
    print("--- arm A: cold ---")
    m = fresh(); evaluate(m, "A cold", extra={"repeat": 0}); del m; torch.cuda.empty_cache()

if "B" in ARMS:
    print("\n--- arm B: in-context (shots varied per repeat) ---")
    m = fresh()
    for K in N_SHOTS:
        for rep in range(a.repeats):
            if a.resume and _complete(f"B k{K} r{rep}"):
                print(f"[resume] B k{K} r{rep} complete, skipped", flush=True); continue
            _drop(f"B k{K} r{rep} ")
            lo = max(0, len(train_pairs) - K * (rep + 1))
            prefix = "".join(p + t + "\n\n" for p, t in train_pairs[lo: lo + K])
            evaluate(m, f"B k{K} r{rep}", prefix=prefix, gen_batch=max(1, a.gen_batch // (2 if K <= 8 else 8)),
                     extra={"repeat": rep, "k": K, "shot_start": lo, "prefix_tokens": len(tok(prefix).input_ids)})
    del m; torch.cuda.empty_cache()

if "C" in ARMS:
    print("\n--- arm C: trained (training seed varied per repeat) ---")
    for rep in range(a.repeats):
        if a.resume and all(_complete(f"C trained r{rep} e{ep}") for ep in EVAL_AT) \
                and (not a.dev or any(r["arm"].startswith(f"C trained r{rep} best-on-dev") for r in results)):
            print(f"[resume] C trained r{rep} complete, skipped", flush=True); continue
        _drop(f"C trained r{rep} ")
        torch.manual_seed(1000 + rep)
        print(f"  repeat {rep}")
        m = attach_lora(fresh())
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr)
        total_steps = a.epochs * -(-len(train_pairs) // a.batch)
        sched = (torch.optim.lr_scheduler.LambdaLR(opt, lambda st: max(0.0, 1 - st / total_steps))
                 if a.lr_decay else None)
        steps_done, train_s, best = 0, 0.0, (-1.0, None)
        for ep in range(1, a.epochs + 1):
            m.config.use_cache = False
            t0 = time.monotonic()
            loss, steps = train_epoch(m, opt, train_pairs, tok, STOP_TOKEN, a.batch, shuffle_seed=1000 + rep + ep,
                                      scheduler=sched)
            train_s += time.monotonic() - t0; steps_done += steps
            print(f"    epoch {ep}/{a.epochs} loss {loss:.4f} | {steps_done} steps | {train_s:.0f}s "
                  f"({train_s/len(train)/ep:.3f}s/example)", flush=True)
            if a.save_adapters:
                # the 12 it1 models could not be re-scored on a new window because
                # nothing was saved; never again
                m.save_pretrained(f"results/adapters/{a.game}_s{a.seed}_{a.tag}_r{rep}_e{ep}")
            if ep in EVAL_AT:
                m.config.use_cache = True
                ds = dev_score(m)
                rec = evaluate(m, f"C trained r{rep} e{ep}", extra={
                    "repeat": rep, "epoch": ep, "loss": loss, "optimizer_steps": steps_done,
                    "train_seconds": train_s, "sec_per_train_example": train_s / (len(train) * ep),
                    "dev_f1_all": ds})
                if a.dev and ds > best[0]:
                    best = (ds, rec)
                per_game = train_s + len(test) * rec["sec_per_q"]
                results[-1]["projected_sec_per_game"] = per_game
                results[-1]["budget_ratio"] = per_game / BUDGET_S_PER_GAME
                save()
                print(f"     cost: train {train_s:.0f}s + eval {len(test)*rec['sec_per_q']:.0f}s = "
                      f"{per_game:.0f}s per game = {per_game/BUDGET_S_PER_GAME:.1f}x budget", flush=True)
        if a.dev and best[1] is not None:
            sel = dict(best[1]); sel["arm"] = f"C trained r{rep} best-on-dev(e{best[1]['epoch']})"
            sel.pop("samples", None)
            results.append(sel); save()
            print(f"  -> best on dev: epoch {best[1]['epoch']} (dev F1 {best[0]:.3f}) "
                  f"test F1(all) {best[1]['f1_all']:.4f}", flush=True)
        del m, opt; torch.cuda.empty_cache()

print(f"\n=== {a.game} seed {a.seed} / {a.model} ({OBJFMT_VERSION}) ===")
print(f"  floor (changed only) {floor:.4f}   floor (ALL) {floor_all:.4f}   <- the bar is the ALL floor")
print(f"  {'arm':24} {'F1 chg':>8} {'F1 ALL':>8} {'vs ALL':>8} {'exact':>6} {'parsed':>7} {'budget':>8}")
for r in results:
    br = f"{r['budget_ratio']:.1f}x" if "budget_ratio" in r else "-"
    print(f"  {r['arm']:24} {r['f1_live']:8.4f} {r['f1_all']:8.4f} {r['vs_floor_all']:+8.4f} "
          f"{r['exact_all']:6.2f} {r['parse_ok']:7.2f} {br:>8}")
by = {}
for r in results:
    by.setdefault(r["arm"].split(" r")[0], []).append(r["f1_all"])
print("\n  spread across repeats, F1 on ALL test transitions (worst must beat the ALL floor):")
for k, v in by.items():
    print(f"    {k:24} worst {min(v):.4f}  best {max(v):.4f}  n={len(v)}")
print(f"\nwritten to {out}")
