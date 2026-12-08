"""Batched LoRA training and generation.

Why this exists: every training example was being processed alone, on hardware
built for parallelism, with ~900-token sequences. Measured cost was 1.06 s per
example against a competition budget of 295 s per game -- 12.9x over (F17).
Batching is the largest unexploited lever and PRD R6.5 makes it a prerequisite
for any model-size work.

**Padding side is the trap.** Training wants RIGHT padding (the loss ignores pad
positions via -100 labels). Batched greedy generation wants LEFT padding, or the
model attends across pad tokens sitting before the prompt and quietly produces
worse output. Neither mistake raises an error -- both just degrade results. So
the padding is hand-rolled here rather than delegated to `tok.padding_side`,
which is global mutable state that leaks between call sites, and both directions
are covered by equivalence tests in `scripts/verify_batching.py`: batched output
must equal one-at-a-time output.
"""

from __future__ import annotations

import random

import numpy as np
import torch
from transformers import StoppingCriteria, StoppingCriteriaList

IGNORE = -100


def encode_pair(prompt: str, target: str, tok, stop_token: str):
    """One training row: (ids, labels) with the prompt masked out.

    The prompt is tokenized WITH special tokens and the target without, matching
    the original per-example loop exactly so batching cannot silently change
    what the model is trained on.
    """
    p_ids = tok(prompt, return_tensors=None).input_ids
    t_ids = tok(target + stop_token, add_special_tokens=False).input_ids
    return p_ids + t_ids, [IGNORE] * len(p_ids) + t_ids


def collate_train(rows, pad_id: int, device: str = "cuda"):
    """RIGHT-pad a list of (ids, labels). Padding is masked out of the loss."""
    width = max(len(i) for i, _ in rows)
    input_ids, labels, mask = [], [], []
    for ids, lab in rows:
        gap = width - len(ids)
        input_ids.append(ids + [pad_id] * gap)
        labels.append(lab + [IGNORE] * gap)
        mask.append([1] * len(ids) + [0] * gap)
    return (torch.tensor(input_ids, device=device),
            torch.tensor(mask, device=device),
            torch.tensor(labels, device=device))


def collate_gen(prompts, tok, device: str = "cuda"):
    """LEFT-pad prompts for batched generation.

    Left padding also makes the slicing uniform: every row's real prompt ends at
    the same column, so the generated continuation starts at `width` for all of
    them. With right padding each row would start somewhere different, which is
    how the single-example code (`gen[0][prompt_len:]`) silently breaks.
    """
    seqs = [tok(p, return_tensors=None).input_ids for p in prompts]
    width = max(len(s) for s in seqs)
    pad_id = tok.pad_token_id
    input_ids, mask = [], []
    for s in seqs:
        gap = width - len(s)
        input_ids.append([pad_id] * gap + s)
        mask.append([0] * gap + [1] * len(s))
    return (torch.tensor(input_ids, device=device),
            torch.tensor(mask, device=device),
            width)


def _batches(n_items: int, order, batch_size: int):
    return [order[i:i + batch_size] for i in range(0, n_items, batch_size)]


def _sortish(rows, batch_size: int, seed: int | None, bucket: bool):
    """Shuffle, then sort only WITHIN windows of 8 batches.

    Sorting globally by length would be slightly more efficient, but answer
    length correlates with content: the near-empty answers would all land in the
    same batches, giving a big coherent gradient towards "predict nothing".
    That is the majority-class collapse of `experiment-protocol.md` trap 3a,
    which cost this project a whole run once. re86 is 0% silent so it would not
    bite here, but this recipe has to run on the other 16 certified games and
    several of those are mostly silent.
    """
    order = list(range(len(rows)))
    if not bucket:
        return order
    if seed is not None:
        random.Random(seed).shuffle(order)
    window = batch_size * 8
    out = []
    for i in range(0, len(order), window):
        out.extend(sorted(order[i:i + window], key=lambda j: len(rows[j][0])))
    return out


def train_epoch(model, opt, pairs, tok, stop_token: str, batch_size: int,
                device: str = "cuda", shuffle_seed: int | None = None,
                bucket: bool = True, scheduler=None,
                deadline: float | None = None) -> tuple[float, int]:
    """One pass over `pairs`. Returns (token-weighted mean loss, optimizer steps).

    The loss is weighted by supervised tokens, not averaged over batches: HF
    returns a per-batch mean, so a plain mean-of-batches would be a different
    statistic from the old per-example mean and would silently break
    comparability with the existing loss curves.

    `bucket` groups similar lengths together so a batch is not padded out to its
    longest member. Answers here run 2-1356 tokens against a p95 of 481, so one
    outlier would otherwise inflate a whole batch. Batch ORDER is shuffled, which
    does not touch the train/test split -- that is temporal and set elsewhere.
    """
    rows = [encode_pair(p, t, tok, stop_token) for p, t in pairs]
    order = _sortish(rows, batch_size, shuffle_seed, bucket)
    groups = _batches(len(rows), order, batch_size)
    if shuffle_seed is not None:
        random.Random(shuffle_seed + 1).shuffle(groups)

    model.train()
    total_loss, total_tok, steps = 0.0, 0, 0
    import time as _time
    for g in groups:
        # a play-time budget must be able to stop training BETWEEN steps: eight
        # of twenty-five games overran the 295 s budget by 2-29 s because an
        # epoch could not be interrupted once started (G6 time clause)
        if deadline is not None and _time.monotonic() > deadline:
            break
        ids, mask, labels = collate_train([rows[i] for i in g], tok.pad_token_id, device)
        out = model(input_ids=ids, attention_mask=mask, labels=labels)
        out.loss.backward()
        opt.step()
        if scheduler is not None:
            scheduler.step()
        opt.zero_grad(set_to_none=True)
        n_sup = int((labels != IGNORE).sum())
        total_loss += float(out.loss) * n_sup
        total_tok += n_sup
        steps += 1
    return total_loss / max(total_tok, 1), steps




_NL_CACHE: dict = {}


def _char_ids(tok, chars: str):
    """Token ids whose surface text contains any of `chars` (cached per tokenizer + chars)."""
    key = (id(tok), chars)
    if key not in _NL_CACHE:
        _NL_CACHE[key] = [i for t, i in tok.get_vocab().items()
                          if any(c in tok.convert_tokens_to_string([t]) for c in chars)]
    return _NL_CACHE[key]


class _NewlineStop(StoppingCriteria):
    """Per-row stop once a token bearing one of the stop characters (or the stop token) appears
    after the prompt. Default: newline. In play, ':' as well -- the answer's verdicts and the
    new-object headers come before the first ':', the run-length mask body after it, and the
    policy needs only the header (measured 2026-08-30: masks are what hit the 64-token cap)."""
    def __init__(self, tok, width, stop_id, device, chars: str = "\n"):
        self.width = width; self.stop_id = stop_id
        self.nl = torch.tensor(_char_ids(tok, chars), device=device)

    def __call__(self, input_ids, scores, **kw):
        new = input_ids[:, self.width:]
        if new.shape[1] == 0:
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        return torch.isin(new, self.nl).any(dim=1) | (new == self.stop_id).any(dim=1)


@torch.no_grad()
def generate_batched(model, tok, prompts, max_new: int, stop_id: int,
                     batch_size: int, device: str = "cuda", bucket: bool = True,
                     stop_strings: list[str] | None = None, stop_chars: str | None = None):
    """Greedy-generate for many prompts. Returns one dict per prompt, IN ORDER.

    Per-row `hit_cap`: the single-example code derived this from the output
    tensor width, which under batching is the max over the batch and therefore
    wrong for every row that stopped early. Here it is "no stop token was
    produced in this row".
    """
    model.eval()
    order = list(range(len(prompts)))
    if bucket:
        order.sort(key=lambda i: len(tok(prompts[i], return_tensors=None).input_ids))
    results: dict[int, dict] = {}

    for g in _batches(len(prompts), order, batch_size):
        ids, mask, width = collate_gen([prompts[i] for i in g], tok, device)
        # stop_strings is not a nicety: the answer is one line by construction
        # and the decoder already discards everything after the first newline,
        # so stopping there is free -- and it removes the repetition tail this
        # model is documented to produce under greedy decoding. Measured on the
        # Phase 0 gate: 6 of 6 cold generations ran to the full token cap.
        # 2026-08-30 (inference engineering, measured): HF `stop_strings` re-decodes text every
        # step and cost ~1 s per 8-row lookahead; a token-level criterion on newline-bearing
        # tokens is free and stops each row independently at its first newline.
        extra = {}
        if stop_chars:
            extra["stopping_criteria"] = StoppingCriteriaList([_NewlineStop(tok, ids.shape[1], stop_id, device, stop_chars)])
        elif stop_strings == ["\n"]:
            extra["stopping_criteria"] = StoppingCriteriaList([_NewlineStop(tok, ids.shape[1], stop_id, device)])
        elif stop_strings:
            extra = {"stop_strings": stop_strings, "tokenizer": tok}
        out = model.generate(input_ids=ids, attention_mask=mask,
                             max_new_tokens=max_new, do_sample=False,
                             eos_token_id=stop_id, pad_token_id=tok.pad_token_id,
                             **extra)
        for row, idx in enumerate(g):
            new = out[row][width:].tolist()
            stopped = stop_id in new
            if stopped:
                new = new[: new.index(stop_id)]
            text = tok.decode(new, skip_special_tokens=True)
            # A row can also terminate on a newline (stop_strings). "Hit the cap"
            # means it terminated by NEITHER route -- it simply never stopped.
            # Deriving this from the tensor width would be wrong: under batching
            # that width is the max over the batch, so every row that finished
            # early would be mislabelled.
            first_line = text.split("\n")[0]
            results[idx] = {"text": first_line.strip(),
                            "raw": text,
                            "n_new": len(new),
                            "hit_cap": not stopped and "\n" not in text}
    return [results[i] for i in range(len(prompts))]
