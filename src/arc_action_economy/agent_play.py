"""The playing agent (step 2a): explore -> perceive -> train the residual model
into the weights -> act by one-step lookahead, re-training as play continues.

The agent never knows the goal. Its action objective is goal-free:
  * predicted change of the board is good (a move that does nothing is not),
  * predicted arrival at an already-seen board is bad (loops),
  * predicted novel object events (appear / vanish / new shape) are a bonus,
  * an action that produced a level-up before is tried first when the board
    matches the state it worked from.
Everything the model predicts goes through the same object layer and rendering
as the prediction experiments, so a prediction here is exactly what F26/F27
measured.

Phases, each time-boxed against the per-game budget:
  EXPLORE  the fixed seeking policy (explore.py's rule), N_EXPLORE steps or
           EXPLORE_FRAC of the budget -- these steps count as actions too.
  TRAIN    fit the mean-move heuristic on the transitions seen, then LoRA-train
           the residual model (formulation B) with dev carved by correction type.
  PLAY     lookahead over the available actions; periodic re-training every
           RETRAIN_EVERY transitions if time remains.
Falls back to the heuristic alone if the model is unavailable or the time is gone.
"""

from __future__ import annotations

import os
import random
import time

import numpy as np
import torch

from .actions import ACTION_TO_SEMANTIC, SEMANTIC_TO_ACTION
from .encoding import BORDER, crop, transition_delta
from .objects import apply, background, perceive, render, track, transactions
from .residual import Heuristic, all_ok_answer, apply_answer, complete_headers, prompt as r_prompt, target as r_target
from .goal import centre, gap, guess_target, identify_player, plan_first_action, resolve, sig
from .fit_policy import FitPolicy

MODEL = "Qwen/Qwen2.5-3B"
N_EXPLORE = int(os.getenv("ARC_N_EXPLORE", "120"))
EXPLORE_FRAC = 0.2
TRAIN_FRAC = 0.45
RETRAIN_EVERY = 80
PERSIST, EPSILON = 0.5, 0.15

# Iteration 2 (2026-08-29, from the 17-game sweep -- docs/game-atlas.md "what transfers"):
#   * an under-trained adapter is WORSE than the heuristic (epoch-1 F1 below the floor on
#     8/13 games) -> gate: deploy the adapter only if its dev F1 beats the heuristic's;
#   * floor >= 0.85 leaves <= 0.05 headroom and cd82 is never beaten -> skip training,
#     spend the budget on play;
#   * 11/13 games are within 90% of their best by epoch 2, sc25 by 3 -> 3 epochs, and
#     subsample the pairs if the measured epoch cost would not fit a second epoch.
# ARC_AGENT_ITER=1 restores the iteration-1 behaviour (play_v3) for the ablation.
ITER = int(os.getenv("ARC_AGENT_ITER", "2"))
# 2026-08-30 goal track: ARC_GOAL=1 -> guess the objective with the LM and seek it (goal.py)
GOAL = os.getenv("ARC_GOAL", "0") == "1"
GOAL_PATIENCE = 12                # steps at the target without a level-up before re-guessing
EPOCHS = 4 if ITER == 1 else 3
HEUR_SKIP_F1 = 0.85            # held-out heuristic F1 at/above this: do not train
DEV_N = 24                     # dev carve size (type-balanced), used for the gate
NAT_N = 40                     # natural (unbalanced) held-out tail, used for the skip decision
MIN_TRAIN = 40


class PlayAgent:
    def __init__(self, budget_s: float | None = None, model_name: str = MODEL, seed: int = 0,
                 no_model: bool = False, preloaded=None):
        self.budget = budget_s or 295.0
        self.model_name = model_name
        self.seed = seed
        self.no_model = no_model       # heuristic-only mode (concurrency: one model slot per process)
        self._base = None
        self._tok = None
        if preloaded is not None:      # (base, tok): loaded once per process, BEFORE game threads start
            self._base, self._tok = preloaded
            self._stop_token = "<|endoftext|>" if "<|endoftext|>" in self._tok.get_vocab() else self._tok.eos_token
            self._stop_id = self._tok.convert_tokens_to_ids(self._stop_token)

    # ------------------------------------------------------------------ lifecycle
    def reset(self, game_id: str):
        self.game = game_id
        self.rng = random.Random(hash(game_id) % (2 ** 32) ^ self.seed)
        self.t0 = time.monotonic()
        self.transitions = []          # (pobjs, act_term, cobjs, ga, gb, bg)
        self.prev_objs = None
        self.prev_grid = None
        self.prev_spec = None
        self.prev_changed = False
        self.outcomes = {}             # action term -> set of (oid, event)
        self.seen_boards = set()
        self.levelups = {}             # board hash -> action spec that produced a level-up
        self.last_levels = 0
        self.heur = None
        self.model = None
        self.n_since_train = 0
        self.gen_cost = 20.0           # last observed lookahead seconds (starts pessimistic)
        self.phase = "explore"
        self.steps = 0
        self.player = None; self.target = None; self.tried = []; self.at_target = 0; self.guess_level = -1
        self.player_sig = None; self.target_sig = None; self.player_pos = None; self.target_pos = None
        self.lost = 0; self.unreach = 0; self.goal_mode = "touch"
        self.fit = FitPolicy(game_id, self.rng, BORDER) if GOAL else None
        self.heur_deployed = None
        self.n_trainings = 0

    def _elapsed(self):
        return time.monotonic() - self.t0

    # ------------------------------------------------------------------ engine glue
    def _grid(self, frame):
        return crop(np.asarray(frame.frame[-1]), BORDER)

    def _candidates(self, frame, objs):
        from arcengine.enums import GameAction
        names = []
        for a in frame.available_actions:
            ga = a if isinstance(a, GameAction) else GameAction.from_id(int(a))
            if ga == SEMANTIC_TO_ACTION["reset"]:
                continue
            names.append(ACTION_TO_SEMANTIC[ga])
        cands = [{"name": n, "term": n} for n in names if n != "click"]
        if "click" in names:
            for o in objs:
                xs = [x for x, _ in o.cells]; ys = [y for _, y in o.cells]
                cx, cy = int(np.median(xs)), int(np.median(ys))
                if (cx, cy) not in o.cells:
                    cx, cy = next(iter(o.cells))
                cands.append({"name": "click", "x": cx + BORDER, "y": cy + BORDER, "term": f"click:{o.oid}"})
            cands.append({"name": "click", "x": self.rng.randrange(BORDER, 64 - BORDER),
                          "y": self.rng.randrange(BORDER, 64 - BORDER), "term": "click:empty"})
        return cands or [{"name": "up", "term": "up"}]

    def _emit(self, spec):
        action = SEMANTIC_TO_ACTION[spec["name"]]
        data = {"x": spec["x"], "y": spec["y"]} if spec["name"] == "click" else None
        if data:
            action.set_data(data)
        self.prev_spec = spec
        self.steps += 1
        return action, data

    # ------------------------------------------------------------------ bookkeeping
    def _observe(self, frame):
        """Record the transition caused by the previous action; return current objects."""
        g = self._grid(frame)
        bg = background(g)
        boundary = (frame.levels_completed != self.last_levels) or (self.prev_grid is not None and self.prev_grid.shape != g.shape)
        if self.prev_objs is None or boundary:
            objs = perceive(g, bg)
        else:
            objs = track(self.prev_objs, perceive(g, bg))
        if self.prev_objs is not None and self.prev_spec is not None and not boundary and self.prev_grid.shape == g.shape:
            self.transitions.append((self.prev_objs, self.prev_spec["term"], objs, self.prev_grid, g, bg))
            if self.fit is not None:
                self.fit.observe_transitions(self.transitions)
            self.n_since_train += 1
            tx = transactions(self.prev_objs, objs)
            ev = {("-", "none")} if tx == "none" else set()
            pa = {o.oid for o in self.prev_objs}
            for line in ([] if tx == "none" else tx.split(" | ")):
                oid = line.split(" ")[0]
                ev.add((oid, "move" if "->" in line else "gone" if "gone" in line else "appear" if oid not in pa else "shape"))
            self.outcomes.setdefault(self.prev_spec["term"], set()).update(ev)
            self.prev_changed = tx != "none"
            if frame.levels_completed > self.last_levels:
                self.levelups[self._hash(self.prev_grid)] = self.prev_spec
        self.seen_boards.add(self._hash(g))
        self.last_levels = frame.levels_completed
        self.prev_objs, self.prev_grid = objs, g
        return objs, g, bg

    @staticmethod
    def _hash(g):
        return hash(g.tobytes())

    # ------------------------------------------------------------------ learning
    # ---- iteration-2 helpers
    @staticmethod
    def _ctype(t, heur):
        """Correction type of a transition w.r.t. a heuristic: what the residual target asks for."""
        tgt = r_target(t[0], t[2], t[1], heur)
        if tgt.strip() == all_ok_answer(t[0], t[1], heur).strip():
            return "zero"
        if "->" in tgt:
            return "override"
        if "stop" in tgt:
            return "stop"
        return "new"

    def _dev_carve(self):
        """Carve DEV_N transitions for dev BEFORE training, round-robin over correction
        type (the 2b rule: dev must contain every type present), rest = train."""
        items = list(self.transitions)
        heur0 = Heuristic(items)
        by = {}
        for i, t in enumerate(items):
            by.setdefault(self._ctype(t, heur0), []).append(i)
        rng = random.Random(self.seed * 7919 + len(items))
        for v in by.values():
            rng.shuffle(v)
        dev_idx, kinds = [], sorted(by)
        while len(dev_idx) < DEV_N and any(by[k] for k in kinds):
            for k in kinds:
                if by[k] and len(dev_idx) < DEV_N:
                    dev_idx.append(by[k].pop())
        dev_set = set(dev_idx)
        return [items[i] for i in range(len(items)) if i not in dev_set], [items[i] for i in dev_idx]

    @staticmethod
    def _heur_f1(items, heur):
        from .obj_data import score
        vals = []
        for t in items:
            try:
                vals.append(score(apply_answer(all_ok_answer(t[0], t[1], heur), t[0], t[1], heur), t)["f1"])
            except (ValueError, IndexError, KeyError):
                vals.append(0.0)
        return float(np.mean(vals)) if vals else float("nan")

    def _model_f1(self, m, items, heur):
        from .batching import generate_batched
        from .obj_data import score
        gens = generate_batched(m, self._tok, [r_prompt(t[0], t[1], heur) for t in items], 64, self._stop_id, 16,
                                stop_strings=["\n"])
        vals = []
        for g_, t in zip(gens, items):
            try:
                vals.append(score(apply_answer(g_["text"], t[0], t[1], heur), t)["f1"])
            except (ValueError, IndexError, KeyError):
                vals.append(0.0)
        return float(np.mean(vals)) if vals else float("nan")

    # ---- goal track
    def _guess(self, objs, exclude=()):
        """One LM forward pass: which object is the goal? Sets self.target (or None)."""
        try:
            self._ensure_model()
            self.player_sig = identify_player(self.transitions)
            pl = resolve(objs, self.player_sig, self.player_pos)
            self.player = pl.oid if pl else None
            self.player_pos = (pl.x0, pl.y0) if pl else self.player_pos
            top = guess_target(self._base, self._tok, objs, self.player, exclude=exclude)
            by = {o.oid: o for o in objs}
            tg = by.get(top[0]) if top else None
            self.target = tg.oid if tg else None
            self.target_sig = sig(tg) if tg else None
            self.target_pos = (tg.x0, tg.y0) if tg else None
            self.at_target = self.lost = self.unreach = 0; self.goal_mode = "touch"
            self.guess_level = self.last_levels
            print(f"[goal] {self.game}: player={self.player}{self.player_sig[0] if self.player_sig else ''} "
                  f"target={self.target}{'/' + str(self.target_sig[0]) if self.target_sig else ''} (top {top}) "
                  f"tried={len(exclude)} at t={self._elapsed():.0f}s", flush=True)
        except Exception as e:                                   # noqa: BLE001
            print(f"[goal] {self.game}: guess failed: {type(e).__name__}: {e}", flush=True)
            self.target = None

    def _goal_score(self, term, objs):
        """Negative predicted player-to-target distance under the heuristic dynamics."""
        by = {o.oid: o for o in objs}
        tgt = by.get(self.target)
        if tgt is None:
            return None
        if self.player is None or self.player not in by:          # click game: prefer clicking the target
            return 1.0 if term == f"click:{self.target}" else 0.0
        pos = centre(by[self.player])
        for oid, a, b in self.heur.propose(objs, term) if self.heur else []:
            if oid == self.player:
                pos = (pos[0] + b[0] - a[0], pos[1] + b[1] - a[1])
        tc = centre(tgt)
        return -(abs(pos[0] - tc[0]) + abs(pos[1] - tc[1]))

    def _train(self):
        """Fit the heuristic and (time permitting) the residual model on what has been seen."""
        self.heur = Heuristic(self.transitions)
        if self.no_model or os.getenv("ARC_NO_MODEL"):   # heuristic-only play
            return
        remaining = self.budget - self._elapsed()
        if remaining < 30 or len(self.transitions) < MIN_TRAIN:
            return
        # 2026-08-30 (play_v5_small): a retrain after the training deadline attached a fresh adapter,
        # ran 0 steps, and let the gate reject it -- discarding a deployed model. Retrain only if at
        # least one epoch fits, and continue the deployed adapter (warm start) rather than restart.
        train_deadline = self.t0 + self.budget * (EXPLORE_FRAC + TRAIN_FRAC)
        if ITER >= 2 and self.n_trainings > 0:                  # a retrain: only if one epoch still fits
            est = getattr(self, "sec_per_example", 1.0) * len(self.transitions)
            if time.monotonic() + est > train_deadline:
                self.n_since_train = 0
                print(f"[agent] {self.game}: retrain skipped (one epoch ~{est:.0f}s does not fit) at t={self._elapsed():.0f}s", flush=True)
                return
        train_items, dev, heur_tr = self.transitions, [], self.heur
        if ITER >= 2:
            # skip decision: the heuristic must already win on BOTH a NATURAL held-out slice (the
            # last NAT_N transitions, unbalanced -- the window-floor view) AND the type-balanced
            # dev the gate uses. 2026-08-30 (play_v5_small run 3): natural alone (0.88) skipped
            # training on ar25 where the model beats the heuristic on the balanced dev
            # (0.89 vs 0.58) and had won 3 levels; heuristic-only play then spent 1000 actions
            # in 5 s for 1 level. Skipping buys nothing when there is headroom on the gate metric.
            nat = self.transitions[-NAT_N:]
            h_nat = self._heur_f1(nat, Heuristic(self.transitions[:-NAT_N]))
            train_items, dev = self._dev_carve()
            heur_tr = Heuristic(train_items)                     # the heuristic the model learns to correct
            h_dev = self._heur_f1(dev, heur_tr)                  # gate reference: same dev, same heuristic
            if h_nat >= HEUR_SKIP_F1 and h_dev >= HEUR_SKIP_F1:
                if not getattr(self, "_skip_logged", False):     # re-checked every RETRAIN_EVERY; log once
                    print(f"[agent] {self.game}: heuristic held-out F1 {h_nat:.3f} (natural) / {h_dev:.3f} "
                          f"(balanced dev) >= {HEUR_SKIP_F1} -> no training, heuristic-only play "
                          f"at t={self._elapsed():.0f}s", flush=True)
                    self._skip_logged = True
                self.model = None
                self.n_since_train = 0
                return                                           # n_trainings unchanged: no retrain estimate exists
            print(f"[agent] {self.game}: heuristic held-out F1 {h_nat:.3f} (natural) / {h_dev:.3f} (balanced dev) "
                  f"-> training on {len(train_items)} at t={self._elapsed():.0f}s", flush=True)
            if len(train_items) < MIN_TRAIN:
                return
        self.n_trainings += 1
        m = None
        try:
            self._ensure_model()
            from .batching import train_epoch
            from .lora import attach_lora
            from peft import PeftModel
            warm = self.model is not None and ITER >= 2 and getattr(self, "heur_deployed", None) is not None
            if warm:
                heur_tr = self.heur_deployed                     # the adapter corrects THIS heuristic; keep it
                h_dev = self._heur_f1(dev, heur_tr) if dev else h_dev
                m = self.model
                try:
                    m.unmerge_adapter()
                except Exception:                                # noqa: BLE001
                    pass
                m.train()
                print(f"[agent] {self.game}: warm-starting the deployed adapter on {len(train_items)} pairs", flush=True)
            pairs = [(r_prompt(t[0], t[1], heur_tr), r_target(t[0], t[2], t[1], heur_tr)) for t in train_items]
            if not warm:
                m = attach_lora(self._fresh_base())
            # small GPUs (Kaggle T4, 14.6 GB): batch-1 training at our sequence lengths peaked at
            # 15.2 GB -> OOM. Gradient checkpointing trades ~25% speed for ~10x less activation memory.
            total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            if total_gb < 24:
                m.gradient_checkpointing_enable()
                if hasattr(m, "enable_input_require_grads"):
                    m.enable_input_require_grads()
                print(f"[agent] gradient checkpointing ON ({total_gb:.1f} GB GPU)", flush=True)
            if self._base.dtype == torch.float16:                # fp16 base: keep trainable LoRA params in fp32
                for p_ in m.parameters():
                    if p_.requires_grad:
                        p_.data = p_.data.float()
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
            deadline = self.t0 + min(self.budget * (EXPLORE_FRAC + TRAIN_FRAC), self._elapsed() + remaining * 0.6)
            if ITER >= 2 and dev:
                deadline -= 8.0                                  # reserve for the gate's dev generation
            t_train = time.monotonic()
            ep_pairs, n_ex = pairs, 0
            for ep in range(EPOCHS):
                m.config.use_cache = False
                t_ep = time.monotonic()
                train_epoch(m, opt, ep_pairs, self._tok, self._stop_token, 1, shuffle_seed=ep,
                            deadline=deadline)               # stops between steps, not between epochs
                n_ex += len(ep_pairs)
                if time.monotonic() > deadline:
                    break
                if ITER >= 2:
                    # cost-aware: if a full epoch will not fit, subsample so one does (>= MIN_TRAIN pairs)
                    per_ex = (time.monotonic() - t_ep) / max(1, len(ep_pairs))
                    fit = int((deadline - time.monotonic()) / max(per_ex, 1e-3))
                    if fit < len(pairs):
                        if fit < MIN_TRAIN:
                            break
                        ep_pairs = random.Random(ep).sample(pairs, fit)
            m.config.use_cache = True
            if total_gb < 24:
                m.gradient_checkpointing_disable()               # inference: no recompute
            m.eval()
            m.merge_adapter()                                    # measured 2026-08-30: 115 -> 75 ms per decode step
            dt = time.monotonic() - t_train
            print(f"[agent] {self.game}: trained {len(pairs)} pairs, {ep + 1} epoch(s) ({n_ex} examples) in {dt:.1f}s "
                  f"({dt / max(1, n_ex):.3f} s/example) at t={self._elapsed():.0f}s", flush=True)
            if n_ex >= MIN_TRAIN:
                self.sec_per_example = dt / n_ex
            if dt < 5.0 and not warm:                            # the deadline cut it to ~0 steps: nothing was learned
                print(f"[agent] {self.game}: training ran {dt:.1f}s -> discarded", flush=True)
                m.unmerge_adapter(); self._base = m.unload(); self.model = None; self.n_since_train = 0
                return
            if ITER >= 2 and dev:
                t_g = time.monotonic()
                m_dev = self._model_f1(m, dev, heur_tr)
                verdict = "DEPLOY" if m_dev > h_dev else "REJECT"
                print(f"[agent] {self.game}: gate dev F1 model {m_dev:.3f} vs heuristic {h_dev:.3f} -> {verdict} "
                      f"({time.monotonic() - t_g:.1f}s) at t={self._elapsed():.0f}s", flush=True)
                if verdict == "REJECT":
                    if warm:                                     # continued training made it worse: keep it usable anyway
                        m.eval(); m.merge_adapter(); self.model = m; self.heur = heur_tr
                        self.n_since_train = 0
                        return
                    m.unmerge_adapter()
                    self._base = m.unload() if hasattr(m, "unload") else self._base
                    self.model = None                            # heuristic-only play; self.heur = fit on all
                    self.n_since_train = 0
                    return
                self.heur = heur_tr                              # the model corrects THIS heuristic's proposals
                self.heur_deployed = heur_tr
            self.model = m
            self.n_since_train = 0
        except Exception as e:                                   # noqa: BLE001
            print(f"[agent] training skipped: {type(e).__name__}: {e}", flush=True)
            # 2026-08-30: one CUDA OOM left LoRA layers injected in the shared base and every later
            # game in the process failed with AttributeError. Strip the adapter and free memory.
            try:
                if m is not None and hasattr(m, "unload"):
                    self._base = m.unload()
                del m
                torch.cuda.empty_cache()
            except Exception as e2:                              # noqa: BLE001
                print(f"[agent] base recovery failed: {type(e2).__name__}: {e2}", flush=True)
            self.model = None

    @staticmethod
    def load_base(model_name: str = MODEL):
        """Load base model + tokenizer once; returns (base, tok) for `preloaded=`."""
        import time as _t
        from transformers import AutoModelForCausalLM, AutoTokenizer
        t0 = _t.monotonic()
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        try:
            bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:
            bf16 = torch.cuda.get_device_capability()[0] >= 8
        dt = torch.bfloat16 if bf16 else torch.float16
        base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dt, device_map="cuda")
        print(f"[agent] base model loaded on {torch.cuda.get_device_name(0)} as {dt} in {_t.monotonic() - t0:.0f}s", flush=True)
        return base, tok

    def _ensure_model(self):
        if self._tok is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            if self._tok.pad_token is None:
                self._tok.pad_token = self._tok.eos_token
            self._stop_token = "<|endoftext|>" if "<|endoftext|>" in self._tok.get_vocab() else self._tok.eos_token
            self._stop_id = self._tok.convert_tokens_to_ids(self._stop_token)
            # P100-class GPUs (Kaggle save-runs) have no bfloat16: fall back to fp16 base
            # weights; LoRA params are cast to fp32 in attach_lora's caller below
            try:                                                  # P100 reports bf16 "supported" via emulation
                bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            except TypeError:
                bf16 = torch.cuda.get_device_capability()[0] >= 8
            dt = torch.bfloat16 if bf16 else torch.float16
            self._base = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dt, device_map="cuda")
            print(f"[agent] model loaded on {torch.cuda.get_device_name(0)} as {dt}", flush=True)

    def _fresh_base(self):
        # LoRA wraps the base in place; unload any previous adapter first
        if self.model is not None and hasattr(self.model, "unload"):
            try:
                self.model.unmerge_adapter()
            except Exception:                                    # noqa: BLE001 (never merged)
                pass
            self._base = self.model.unload()
            self.model = None
        return self._base

    # ------------------------------------------------------------------ prediction
    def _predict(self, objs, g, bg, cands):
        """Predicted next board per candidate: heuristic proposal, model correction if available."""
        preds = {}
        prompts, keys = [], []
        if len(cands) > 32:                                      # measured 2026-08-30: 47 click candidates = 11 s lookahead
            informative = lambda c: len(self.outcomes.get(c["term"], ()))
            cands = sorted(cands, key=lambda c: (c["name"] == "click", -informative(c)))[:32]
        for c in cands:
            term = c["term"]
            if self.heur is None:
                preds[term] = None
                continue
            prompts.append(r_prompt(objs, term, self.heur)); keys.append(term)
        answers = {}
        # v3 (G6 time clause): a lookahead near the deadline took 30-60 s and blew
        # the budget on 7 games in play_v2; require room for twice the last one
        if self.model is not None and prompts and self._elapsed() < self.budget - max(15.0, 2 * self.gen_cost):
            from .batching import generate_batched
            t0 = time.monotonic()
            try:
                # play grammar: verdicts + new-object headers only (stop at the mask's ':'), then
                # fill the box -- measured 2026-08-30: the masks were the 64-token-cap rows
                gens = generate_batched(self.model, self._tok, prompts, 48, self._stop_id, 32, stop_chars="\n:")
                answers = {k: complete_headers(gg["text"]) for k, gg in zip(keys, gens)}
            except Exception:                                   # noqa: BLE001
                answers = {}
            self.gen_cost = time.monotonic() - t0
            if self.steps % 50 == 0:
                print(f"[agent] {self.game}: lookahead over {len(prompts)} candidates took {self.gen_cost:.1f}s at t={self._elapsed():.0f}s", flush=True)
        for term in keys:
            ans = answers.get(term) or all_ok_answer(objs, term, self.heur)
            try:
                tx = apply_answer(ans, objs, term, self.heur)
            except (ValueError, IndexError, KeyError):
                tx = apply_answer(all_ok_answer(objs, term, self.heur), objs, term, self.heur)
            try:
                preds[term] = render(apply(tx, objs), g.shape, bg)
            except (ValueError, IndexError, KeyError):
                preds[term] = None
        return preds

    def _score(self, term, pred, g):
        if pred is None:
            return 0.0 + self.rng.random() * 0.01
        changed = int((pred != g).sum())
        if changed == 0:
            return -1.0
        s = min(changed, 60) / 60.0
        if self._hash(pred) in self.seen_boards:
            s -= 0.8
        seen_terms = len(self.outcomes.get(term, ()))
        s += 0.3 / (1 + seen_terms)                                 # novelty of the action itself
        return s + self.rng.random() * 0.02

    # ------------------------------------------------------------------ policy
    def is_done(self, frames, latest):
        return "WIN" in str(latest.state)

    def choose_action(self, frames, latest):
        objs, g, bg = self._observe(latest)
        cands = self._candidates(latest, objs)
        # a level-up is the only goal signal the engine gives; repeat what worked
        if self._hash(g) in self.levelups:
            return self._emit(self.levelups[self._hash(g)])
        # --- phase control
        if self.phase == "explore" and (self.steps >= N_EXPLORE or self._elapsed() > self.budget * EXPLORE_FRAC):
            self.phase = "play"
            print(f"[agent] {self.game}: explore done, {self.steps} steps, {len(self.transitions)} transitions at t={self._elapsed():.0f}s", flush=True)
            self._train()
        elif self.phase == "play" and self.n_since_train >= RETRAIN_EVERY and self._elapsed() < self.budget * 0.75:
            self._train()
        # --- explore: the seeking policy
        if self.phase == "explore":
            if self.prev_spec and self.prev_changed and self.rng.random() < PERSIST \
                    and any(c["term"] == self.prev_spec["term"] for c in cands):
                return self._emit(next(c for c in cands if c["term"] == self.prev_spec["term"]))
            if self.rng.random() < EPSILON:
                return self._emit(self.rng.choice(cands))
            k = min(len(self.outcomes.get(c["term"], ())) for c in cands)
            return self._emit(self.rng.choice([c for c in cands if len(self.outcomes.get(c["term"], ())) == k]))
        # --- fit-the-piece (click games): regions as targets, empirical click search
        if GOAL and self.phase == "play" and self.fit is not None and not any(c["name"] in ("up", "down", "left", "right") for c in cands):
            spec = self.fit.step(objs, self.last_levels, cands)
            if spec is not None:
                return self._emit(spec)
        # --- goal track: seek the guessed target; drop the guess when it does not pay
        if GOAL and self.phase == "play":
            if self.target_sig is None or self.last_levels != self.guess_level:
                if self.last_levels != self.guess_level or self.steps - getattr(self, "_last_guess_step", -99) >= 25:
                    if self.last_levels != self.guess_level or len(self.tried) >= 12:
                        self.tried = []                          # new level, or every hypothesis tried: start over
                    self._last_guess_step = self.steps
                    self._guess(objs, exclude=self.tried)
            # re-identify player and target by appearance in THIS frame (ids are not stable)
            pl = resolve(objs, self.player_sig, self.player_pos)
            tg = resolve(objs, self.target_sig, self.target_pos)
            if pl: self.player, self.player_pos = pl.oid, (pl.x0, pl.y0)
            if tg: self.target, self.target_pos = tg.oid, (tg.x0, tg.y0)
            if self.target_sig is not None and tg is None:
                self.lost += 1
                if self.lost >= 5:                                # gone for good (collected?): next hypothesis
                    print(f"[goal] {self.game}: target {self.target_sig[0]} vanished (step {self.steps}) -> next", flush=True)
                    self.tried.append(self.target_sig); self._guess(objs, exclude=self.tried)
                    tg = resolve(objs, self.target_sig, self.target_pos)
            else:
                self.lost = 0
            if pl and tg:
                done = (abs(pl.x0 - tg.x0) + abs(pl.y0 - tg.y0) <= 1) if self.goal_mode == "overlap" else gap(pl, tg) <= 1
                if done:                                         # the hypothesis had its chance
                    self.at_target += 1
                    if self.at_target >= GOAL_PATIENCE:
                        if self.goal_mode == "touch":            # touching did nothing: try sitting on it
                            print(f"[goal] {self.game}: touched {self.target_sig[0]}, no level-up -> try overlap (step {self.steps})", flush=True)
                            self.goal_mode = "overlap"; self.at_target = 0; self.unreach = 0
                        else:
                            print(f"[goal] {self.game}: reached {self.target_sig[0]}, no level-up after {GOAL_PATIENCE} steps (step {self.steps}) -> next", flush=True)
                            self.tried.append(self.target_sig); self._guess(objs, exclude=self.tried)
                            tg = resolve(objs, self.target_sig, self.target_pos)
                else:
                    self.at_target = 0
            elif tg and self.player_sig is None and self.outcomes.get(f"click:{tg.oid}"):   # click game only
                self.at_target += 1
                if self.at_target >= 3:
                    self.tried.append(self.target_sig); self._guess(objs, exclude=self.tried)
                    tg = resolve(objs, self.target_sig, self.target_pos)
            if pl and tg and self.heur is not None and self.rng.random() >= 0.05:
                act = plan_first_action(objs, pl.oid, tg.oid, self.heur.mean, g.shape, mode=self.goal_mode)
                if act is None and (gap(pl, tg) > 1 if self.goal_mode == "touch" else abs(pl.x0 - tg.x0) + abs(pl.y0 - tg.y0) > 1):
                    self.unreach += 1
                    if self.unreach >= 8:                         # unreachable for 8 frames: next hypothesis
                        print(f"[goal] {self.game}: target {self.target_sig[0]} unreachable (step {self.steps}) -> next", flush=True)
                        self.tried.append(self.target_sig); self._guess(objs, exclude=self.tried)
                        tg = resolve(objs, self.target_sig, self.target_pos)
                        act = plan_first_action(objs, pl.oid, tg.oid, self.heur.mean, g.shape, mode=self.goal_mode) if tg else None
                else:
                    self.unreach = 0
                if act is not None:
                    spec = next((c for c in cands if c["term"] == act), None)
                    if spec is not None:
                        return self._emit(spec)
            by = {o.oid: o for o in objs}
            if self.target is not None:
                scored = []
                for c in cands:
                    gs = self._goal_score(c["term"], objs)
                    if gs is None:
                        continue
                    revisit = -0.5 if self.prev_spec and c["term"] == self.prev_spec["term"] and not self.prev_changed else 0.0
                    scored.append((gs + revisit + self.rng.random() * 0.05, c))
                if scored and self.rng.random() >= 0.1:
                    return self._emit(max(scored, key=lambda x: x[0])[1])
        # --- play: one-step lookahead
        preds = self._predict(objs, g, bg, cands)
        best = max(cands, key=lambda c: self._score(c["term"], preds.get(c["term"]), g))
        if self.rng.random() < 0.05:                                # keep a little exploration
            best = self.rng.choice(cands)
        return self._emit(best)
