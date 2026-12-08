# Retired work

Two generations are fenced off here.

- **`src/`, `scripts/`** — the v1 disagreement idea (tag `v1-disagreement-retired`), described below.
- **`v2a-linear-attention/`** — v2 scripts superseded on 2026-08-21 (tag `v2a-linear-attention-retired`); see that folder's README and F19.

---

## v1: the disagreement-exploration idea

Everything here belongs to the project's first hypothesis — that a model's
**disagreement with itself** signals when it has learned enough about a game to
stop exploring. It does not. The evidence is in `docs/findings.md` F7–F14,
including two same-day retractions.

Boundary: git tag `v1-disagreement-retired`. Current plan:
`docs/PRD-v2_world-model-in-weights.md`.

**Nothing in the live pipeline may import from here** (PRD R5.5). Verified by
`scripts/verify_no_legacy_imports.sh`.

## Why it is kept rather than deleted
The findings cite these files. Deleting them would make the retracted results
unreproducible, and a retraction you cannot re-check is worth little.

## What did NOT come here, and why
- `probe_record.record_episode` — the seeded, model-free episode recorder. It
  never used a model and still produces every training set we have.
- `actions.py` — the action vocabulary and candidate enumeration, extracted from
  `baseline_agent.py` and `experiment.py` so the recorder need not import from
  `legacy/`.
- `encoding.py`, `metrics.py`, `rendering.py`, `submission/` — still in use.

## One gap this move opened
`preflight.py` came here because it measured the retired vLLM pipeline. The
*requirement* it served (R5.7 — measure real cost before a long run, using the
settings the run will actually use) is now unmet for the training pipeline and
needs a replacement. That requirement exists because F13/F14 were both caused by
a cost check measuring a configuration that never ran.
