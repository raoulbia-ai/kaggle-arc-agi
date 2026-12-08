# Gate 1 verdict — offline evaluation (D1)

**Date:** 2026-08-17 · **Verdict: GO** — fully offline local evaluation works end-to-end.

## What was established

1. **The official offline engine exists and works** (PRD open question §10.5: answered).
   - `arc-agi` 0.9.9 (PyPI) + `arcengine` 0.9.3 (PyPI, numpy-based local game engine).
   - `Arcade(operation_mode=OperationMode.OFFLINE)` discovers and runs games from local `environment_files/` with zero network dependency.

2. **All 25 public games downloaded** to `environment_files/` (~4.2 MB total).
   - Each game is plain Python source + `metadata.json` — inspectable, hackable, fast.
   - Pulled via `scripts/pull_games.py` (NORMAL mode, anonymous API key auto-fetched). One-time; everything after runs offline.
   - **Per-level human baseline_actions ship with each game's metadata** — the metric denominators are local.

3. **Offline execution proven** (`scripts/offline_smoke_test.py`):
   - Random agent on `ls20`: 135 actions → `GAME_OVER`, 0/7 levels (expected for random).
   - Local scorecard produced with per-level scores, actions, and baselines.
   - Re-run with `ARC_BASE_URL` and all proxies pointed at a dead port (`127.0.0.1:9`): identical behavior → no network calls. (`unshare -n` not permitted on this host.)

4. **Scorer verified** (`scripts/verify_scorer.py` — 5/5 hand-computed cases pass):
   - Per level (completed): `min(100 · (baseline/actions)², 115)`; else 0.
   - Per game: level-index-weighted (1-indexed) average, **capped at (weighted fraction of completed levels) × 100**.
   - Total: average of game scores.
   - Confirmed against docs.arcprize.org/methodology — the **115% per-level cap is authoritative** (changed in arc-agi v0.9.7).

## PRD corrections needed

- **§2 scoring formula is stale**: says `min(human/agent, 1.0)²`. Actual: per-level cap is **1.15**, so beating the human baseline pays up to 15% extra per level (game-level cap still limits total to the completed-levels ceiling). Doesn't change the thesis — actions are still the scarce resource — but the exact-scorer claims and any calibration tables should use the real formula.
- **§3.1 actions**: `FrameDataRaw` fields are `levels_completed`/`win_levels` (renamed from `score`/`win_score`). Available actions arrive per-frame via `available_actions`.
- **Competition mode constraints** (relevant for submission design, from the toolkit README): environments via API only, no Game Resets (become Level Resets), single `make` per environment, single scorecard, no in-flight score reads.

## Interface notes (for the harness)

- `LocalEnvironmentWrapper`: `reset() -> FrameDataRaw`, `step(action, data=None, reasoning=None) -> FrameDataRaw`. No `close()`.
- `GameAction`: `RESET`, `ACTION1`–`ACTION5`, `ACTION6` (takes `data={"x":…, "y":…}`), `ACTION7`.
- `FrameDataRaw`: `game_id, state, levels_completed, win_levels, action_input, guid, full_reset, available_actions`.
- Scorecards: `arc.open_scorecard(tags=[…]) → id`, `arc.make(game, scorecard_id=…, save_recording=True)`, `arc.close_scorecard(id)`. Recordings land in `recordings/` as JSONL.
- Kaggle MCP competition endpoints (`get_competition`, `list_competition_pages`) error on the ARC competitions — consistent with PRD open question #3; use the website/docs directly.

## Repo state

- `uv`-managed project (`pyproject.toml`, Python 3.12), dep: `arc-agi`.
- `scripts/pull_games.py` — one-time game download.
- `scripts/offline_smoke_test.py` — offline episode + scorecard smoke test.
- `scripts/verify_scorer.py` — scorer verification suite.
- Reference clone: `/home/raoulbia/projects-misc/ARC-AGI-3-Agents` (agent interface + random baseline).

## Next (per PRD §7)

- Gate 0 field scan (blocking, ~2 days) — novelty check on Track 1.
- **R9: enter both Kaggle competitions (browser) — not yet done, deadline Oct 26, unrecoverable.**
- Fork/reproduce Reki baseline; representation ablation; budget accountant.
