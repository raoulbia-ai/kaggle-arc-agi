# Reki (Milestone 1, 2nd place) — baseline fork notes

Source: `milestone1-2nd-solution.ipynb` (pulled 2026-08-17, full read). This is the reactive baseline Track 1/2 measure against (PRD D2).

## Stack
- **Model:** Gemma-4-31B-IT (Kaggle model asset), full weights, no quant.
- **Serving:** vLLM 0.23.0 from offline wheels, spawned as subprocess by the agent itself: `--max-num-seqs 20 --gpu-memory-utilization 0.94 --max-model-len 32768 --enable-prefix-caching`, OpenAI-compatible API on :8000, lazy singleton shared across game threads.
- Sampling: temp 0.6 (thinking) / 0.2 (no thinking, default), top_p 0.95, top_k 20, rep_penalty 1.08, vLLM JSON mode.

## Agent loop (per-step policy + short queue)
- Step 0 always RESET (gateway needs early activity before vLLM warmup; first-action deadline 14 min).
- State to model: **rendered PNG images only** (no ASCII) — last 4 frames, 16-color palette, ×8 nearest-neighbor upscale (512×512), red "STEP n" stamp, base64 image_url parts.
- Output JSON: `{board_change_assessment, plan_summary, actions:[{name},...]}`, semantic names (up/down/click/...) mapped to ACTION1–7; plans capped at 4 actions, executed open-loop from a queue with per-dequeue safety checks; queue cleared on level change / reflection / GAME_OVER / unusable action.
- Parse failure → repair call (256 tokens, no thinking). Nothing usable → fallback cycles legal actions.

## Reflection memory
- Every 10 transitions, separate LLM call (10K tokens, 11 context images) rewrites a ≤1800-char Markdown memory: `# Agent Memory / ## Rules / ## Goal / ## Progress / ## Avoid`.
- Persisted per game_id to disk, reloaded on init — survives resets within a submission. Injected verbatim into every action prompt.

## Dead-signature rule (the refutation-tracking prior art, PRD §6)
- (a) Exact-state: action with `changed_pixels==0 and levels_delta==0` added to `failed_state_actions[frame_hash]` (SHA1 of grid with 3-px border ignored); filters prompts, plans, fallback.
- (b) Structural: clicks attributed to 4-connected component with signature `(color, size, is_rect, twins)`. Zero-change **2×** (K=2) and never-effective → class suppressed for the level; ever-effective → protected. **All reset on level change.** Veto also applied to LLM's own clicks (toggleable).

## ACTION6 click heuristic (numpy, fallback path only)
- Segment 4-connected components; score = 0.5·color-rarity + 0.5·size-step (small+rare wins); skip dead classes and failed coords; click most-central pixel of best component.

## Confirmed for Gate 0
- **No world model, no next-frame prediction, no planning-in-simulation, no info-gain/uncertainty/disagreement mechanism.** Novelty prompts only ("prefer purposeful new states").

## Ablation knobs (they built our Track 2 arms for us)
- `GEMMA_DEADSIG=0`, `GEMMA_SALIENT_CLICK=0` → byte-identical "0.64 base"; deltas are additive. Also `GEMMA_DEADSIG_K`, `GEMMA_DEADSIG_VETO_LLM`, `LLM_ACTION_THINKING`, `VLLM_MODEL_PATH` (swap ladder rungs!), `VLLM_START_SERVER=0` + `VLLM_BASE_URL` (external server — e.g. our Spark vLLM).

## Fork mechanics
- Whole agent is one `%%writefile my_agent.py` cell; registered into the competition framework's `agents/templates/`, run via `python main.py --agent myagent`; Swarm = one thread per game, shared vLLM + global 9h clock (20-min shutdown reserve, 8h per-game cap).
- Offline self-test built in: spawns `Arcade(OFFLINE, environments_dir=...).listen_and_serve(port=8001, competition_mode=True, save_all_recordings=True)` — same engine we validated in Gate 1.
- Observability: JSONL trace of every LLM call + PNG dumps of context images — our budget accountant can extend this.

## Implications for our harness
- The **prediction probe** and **K-sample disagreement selector** bolt onto this loop at the action-call site (same prompt, add predicted-next-frame + stated-goal fields; sample K).
- The **capability ladder** is a `VLLM_MODEL_PATH` swap.
- Track 2 Ablation 1 arms map directly: A1-REFLECT is Reki stock; A1-FIFO removes reflection for a rolling window; A1-BRIEF/A1-BRIEF−R restructure the memory doc.
