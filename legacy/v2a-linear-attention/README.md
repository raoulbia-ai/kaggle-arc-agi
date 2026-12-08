# Retired: the single-arm / unbatched generation (tag `v2a-linear-attention-retired`)

Same research question as the live code — learn a game's dynamics into the weights — but
these scripts are superseded, and every number they produced came from a
**mostly-linear-attention** model (18 of 24 layers). See `docs/findings.md` **F19**.

| file | why retired |
|---|---|
| `poc_ttt.py` | The original three-arm script. Carries the **F18 decoder bug**: `generate()` with no stop token, and it trains against `<\|im_end\|>`, whose output row PEFT's `all-linear` freezes. Every number it produced is from a broken decoder. |
| `poc_epochs.py` | Arm C only, one example at a time. Superseded by `scripts/poc_arms.py`, which runs all three arms with batched generation and reports cost beside every score. |
| `run_g3_diagnostic.sh`, `run_after_base.sh` | One-off run chains, already executed. Kept because commits reference them. |

**Do not import from here.** Enforced by `scripts/verify_no_legacy_imports.sh`.

## What replaced them
`scripts/poc_arms.py` — one trainer, one scorer, batched, with the stop-token fix, per-arm
repeat policy, and R6.4 cost reporting.

## Why the results are kept anyway
`results/poc/arms_re86_s1_*.json` stay in place. They are the evidence for F19: six repeats
across two adapter configurations, showing the 4x run-to-run spread and the coordinate-offset
error signature. A pivot justified by measurements you then delete is not justified.
