> **SUPERSEDED 2026-08-19** — this document belongs to the retired disagreement-exploration
> plan (everything before git tag `v1-disagreement-retired`). Kept as history. The current
> plan is [`PRD-v2_world-model-in-weights.md`](PRD-v2_world-model-in-weights.md).

# Autonomous loop goal — arc-action-economy

**Read this file at the start of every loop iteration.** It defines what the loop is for, the order of work, and when to stop or escalate.

## Goal

Advance the ARC Prize 2026 project (`docs/ARC-2026_PRD.md`) through its gates and deliverables, in order, autonomously — pausing for the user only at decisions the PRD reserves for judgment calls (gate verdicts that demote a track, model licence acceptance, anything spending money or making public submissions).

## State (update this section every iteration)

- [x] **Gate 1 / D1** — offline evaluation: **GO** (2026-08-17, `docs/gate1-offline-eval.md`)
- [x] **R9** — user has entered both competitions (2026-08-17, confirmed by user)
- [x] **Gate 0 / D0** — field scan **COMPLETE** (2026-08-17): research question OPEN, architecture NOT novel — reposition novelty onto the measurement (sweep + H2 mechanism + decomposition). Full verdict + citation obligations in `docs/gate0-field-scan.md`. **Needs user sign-off on the repositioning before the paper framing is locked.**
  - Bonus intel: Duck = Qwen3.6-27B-FP8 (PRD §5.2c check answered); Qwen 3.8 27B (Aug 14 release) is the new community favorite — ladder candidate; tokens-not-actions is the binding constraint in practice (R3 confirmed); arcengine animation frames are dropped by all harnesses (opportunity).
  - Kaggle MCP still errors on all endpoints; **kaggle CLI works fine** (`uvx --from kaggle kaggle ...`) — use the CLI, stop retrying the MCP.
- [x] **Repositioning sign-off** — APPROVED by user (2026-08-17): PRD v3.2 + brief v2.2 committed. New standing obligations: R15 (monitor forum/arXiv monthly for concurrent sweeps), R16 (verify all §3.4 citations before writeup). Cosmetic: harmonize rubric "entropy" → "dispersion" in a later doc pass.
- [~] **D2** — Reki baseline: **plumbing WORKING** (iter 3, 2026-08-17). `src/arc_action_economy/baseline_agent.py` (Reki-style port) + `scripts/run_baseline.py` runs offline vs local engine with ollama gemma4:26b (vision confirmed: model correctly describes board; JSON actions, reflection, plan queue, ineffective-masking, budget accountant all live). Remaining for D2: throughput (~24 s/action too slow — try qwen3.6, /no_think, or vLLM container), full-episode + multi-game runs, score reproduction with ≥3 repeats.
  - Engine facts learned: `GameAction.from_id()` (tuple-valued enum); `frame.frame` = list of ndarray animation frames (last = settled) — animation data accessible for free, per TAAF finding.
- [ ] **D3** — representation decision (Ablation 2 early run)
- [ ] **D4** — first AGI-3 submission (pipeline validation; needs user approval to submit)
- [ ] **D5** — Track 1 feasibility verdict (actions-to-convergence go/no-go)

- [~] **Prediction probe (Track 1 instrument)** — v0 WORKING (iter 5): direction accuracy + change-region IoU + believed_goal logged per action. First data: gemma3:12b on ls20 → direction 1.0, IoU 0.026.
- [~] **Disagreement selector (Track 1 policy arm)** — v0 WORKING (iter 6): K batched samples per decision, differentiated scores, sensible picks. Cost 23.3 s/decision @ K=3 (R3 quantified). Next: wire probe+selector into a two-policy episode runner (info-gain vs heuristic) and produce the first accuracy-per-interaction curves on 2–3 games; then ladder rungs.

## Session log 2026-08-18 (post-pause work)

- [x] **v7 retry submitted** — kernel v7, submission 55768025 (2026-08-25 10:24 UTC), approved retry; the 00:15 UTC auto-retry silently failed (code-competition submits need `-v`). **SCORED 0.06** — packaging proven end-to-end on the hidden set (single-run score is noise; 0.06 vs 0.09 clicker not meaningful).
- [ ] **SUBMISSIONS PRE-APPROVED** (user, 2026-08-25): leaderboard submissions no longer need per-submission approval — only the paper does (see Rules). Next planned submission: the iteration-2 agent once it passes G6 locally (with-model > no-model, ≥2 games improved, all ≤295 s) and wins a visible-rerun on T4.
- [x] **F44 (2026-09-01): perception-unification attempt falsified as a bounded refactor — five generic seams found and fixed in sequence, tu93 L1-L2 pass unified but L3 stalls invariantly (exploration-path entanglement with the F37 statistics); controlled revert to 7f8b1a2, restoration verified; work banked as docs/patches/f44_unified_perception.patch + ordered seam list. cn04 seeds 1-2 / wa30 stay gated on resuming it seam-by-seam. No LoRA candidate exposed.**
- [x] **F43 (2026-09-01): breadth screen (wa30/cn04/s5i5/su15/r11l-L3: all explicit, no LoRA case). cn04: pose avatar groups + contact-matched placements + probe round-robin -> L1 deliberately on seed 0 (40 actions, 1.38x human); seeds 1-2 blocked by discovery-order pose-slot duplication; the fix is the F37-mask/F38-component perception unification (specified, parked). Suite bit-identical all seeds.**
- [x] **F42 (2026-08-31): per-object tracks within a colour (matching, per-track replay/period/reversal, mobility tie-break occlusion, controlled-colour fix) — tu93 L5 108 actions (0.88x human, was 251), 5/9 all seeds, suite identical; SINGLE_AUTO ablation fails L5. L6 diagnosed: parity-impossible crossing + timed corridor + direction-conditional traps; the needed death-rule refinement broke L1-L5 when global and was reverted — parked with an exact spec in F42. LoRA gate NOT passed again.**
- [x] **F41 (2026-08-31): tu93 L5 via multi-component autonomous SETS (replay + set-period, occlusion discipline: coverer-colour / moved-with-player / border-bar) — 5/9 all seeds, L5 = 251 vs human 123 (2.04x); ARC_NAV_SINGLE_AUTO ablation fails L5; suite identical. LoRA gate again NOT passed (deterministic action-clocked replayable dynamics). L6 = passability/goal-shaped failure, undiagnosed.**
- [x] **F40 (2026-08-31): tu93 L4 via a compact explicit autonomous-object model (rigid tracking per attempt clock, replay/period/reversal prediction, joint (cell,time) Dijkstra) — 4/9 on all seeds, L4 = 40 actions vs human 42; ablations fail L4; suite bit-identical. LoRA gate NOT passed: deterministic single-object dynamics are cheaply system-identifiable; no adapter loaded, sweep protocol untouched. L5 failure = goal selection (two black nodes as oscillating targets), diagnose before calling it predictive.**
- [x] **F39 (2026-08-31 early): program triggers — `program_control.py` (cursor-visited slots, glyph state → step table, toggle transitions, Dijkstra over states, write-and-run) under ClickMixin: tn36 L1 deliberately in 32 actions on 3/3 seeds (= human; random 0/3); ablations all 0/7 (no program / random routing / random program / no presses / no assignment). tn36 L2 = stored programs + selector + preview + composition: 0/3, vocabulary boundary (effect model), not a LoRA-first target. Regression suite intact on all seeds. Next choice: tu93 L4 (explicit hazard model vs LoRA) or another breadth test.**
- [x] **F38 (2026-08-30 night): click modality under the same loop — `click_control.py` (pointer / coupling / press / clickability / obstacle-corridor, learned in-episode) beneath the unchanged assignment layer: r11l 2/6 on all seeds (L2 22/21/27 clicks vs human 33); re86 3/8 and tu93 3/9 preserved on all seeds. Ablations: no response model 0/6, no presses 0/6, no assignment 0/6, no coupling 1/6, no obstacle model 1/6; geometry/transfer vacuous here. Boundary: r11l L3 strikes on probes. Cross-modality transfer of the goal architecture, not a new goal family.**
- [x] **F37 (2026-08-30 late): re86 level 3 — object-level movers (identity by mask fit on the leading edge + dead reckoning) and geometric assignment; ONE binary: re86 3/8 on all seeds (L3 60/62/60 actions vs human 86) and tu93 3/9 on all seeds. Ablations: colour identity 1/8, no geometry 0/8, no assignment 0/8; random order vacuous (1 solution); colour compatibility not load-bearing. 25-game scan: no other gains. Open: re86 L4 (new colour class), tu93 L4 (moving hazard).**
- [x] **F36 (2026-08-30 evening): second goal type — GoalAgent infers 'cover every same-colour target with the mover's own shape' from interaction and completes re86 level 2 in 3/3 clean-process repeats (38/42/40 actions vs human 42); ablations: cover hypothesis and colour compatibility are load-bearing; tu93 unchanged at 3/9 with the same agent (reach = special case). Open: re86 level 3, more compatibility features.**
- [x] **F35 (2026-08-30): NavAgent completes tu93 levels 2 AND 3 on 3/3 clean-process repeats (L2 15 actions vs human 16; L3 32 vs 34); level 4 needs a moving-hazard model (not built). Earlier: 22 level-2 actions, non-oracle, no LM, no source constants (`nav_agent.py`, `play_eval --agent nav`). Ablations: death-edge learning and target ranking are load-bearing. Next: transfer to a second keys game; level 3; object-level mover model for games with shared colours (ar25).**
- [ ] **GOAL-ACQUISITION LADDER (user override, 2026-08-30 ~14:30): keep pushing on winning levels; only the missing goal model is admissible.** Design memo `docs/20260830_goal-acquisition-ladder.md`: blind spots (level-up transition discarded by the agent; GAME_OVER = level reset + move counters; win predicates all 'every mover on its matching target'; 8 level-ups in 340k recorded steps), 3 mechanisms (M1 coverage predicates, M2 reward ranking, M3 active probing), pre-registered rule (level 2 on ≥1 of 7 games in all 3 repeats; ≤6 GPU-h; by 2 Sep), ladder T0 replay → T1 ar25 oracle → T2 pilot → T3 multi-game. **Nothing runs until the user confirms A3 and the B3 numbers.**
- [!] **F34 (2026-08-30 13:40): levels are not being won; run stopped by the user.** play_v5_small (engineered lookahead, 3 defect-fix restarts) confirms no agent version completes more than level 1 of any game; heuristic-only leads the 6-game table (5 levels); the deploy gate flips on ar25 between runs (DEV_N=24 noise). **No 25-game run / G6 / kernel rebuild until the direction is discussed** (memory: no-full-run-before-levels-discussion). Sweep lanes resumed (tu93, tr87 → sk48 C → bp35). Recommendation: paper on the prediction result + inference-engineering account; report v7 honestly.
- [ ] **DIRECTION (user, 2026-08-30 ~16:30): frame the work around INFERENCE ENGINEERING for a small model.** The bet stays Qwen2.5-3B + test-time LoRA; the contribution becomes the engineered play loop that makes a 3B model *usable* inside 295 s: prefix-KV reuse for lookahead (2–3× decisions/game), constrained decoding on the residual grammar (no parse failures, no runaways), adapter isolation (F32) with a KL fidelity metric, exploration/train/play budget split from measurement. Memo: `docs/inference-engineering-assessment.md`. Paper framing: our sweep as a data point in the weights-vs-KV continual-learning debate. Tag `v2-goal-mechanics-f31` marks the end of the goal/mechanics track (F29–F31 stand as the honest "what is left"). Sweep lanes resumed for the 17-game table (paused briefly for timing benchmarks).
- [x] **Fit-the-piece build STOPPED at the overfitting line (2026-08-30 ~15:00, F31)**: generic machinery built (regions, colour pairing, learned click response, bounded search); r11l L2 not solved (rod switching); 6-game check 2 levels vs control 4; tn36 reveals a *trigger* click class the affine model cannot fit. Next natural step if resumed: per-game movement-model selection (keys / pointer / trigger) from the exploration trace. **User decision pending**; sweep lanes still waiting (memory: finish-sweep-lanes-later).
- [ ] **Goal probe done (2026-08-30 10:00, F30 addendum)**: levels want *reach-and-fit* (piece into its matching outline/cup), mechanics vary (click-rotation on r11l). Build needed: outlines as targets + fits-test + mechanics-aware planner, ~1.5 days, checkpoint = r11l level 1. **Awaiting user go/no-go.**
- [!] **F30 (2026-08-30 08:40): text-only goal hypotheses + planner = 4 levels vs 4 control on the 6 level-able games — no signal.** Right hypothesis on ar25 but target unreachable (mechanics gap); elsewhere goals are not "reach" (vocabulary gap). Awaiting user decision: goal vocabulary (reach/collect/avoid/match/sequence/push, LM-chosen) and/or vision hypotheses (Qwen3.5-4B, `docs/vision-model-options.md`).
- [!] **PRIORITY CHANGE (user, 2026-08-30 ~08:00): find something that finishes levels.** All sweep lanes stopped (tu93 at last repeat, tr87 arm B r2, sk48 arm C r0 — all resumable with `poc_arms_obj --resume`; bp35 rerun not started). Sweep table stands at 13/17 complete. Current work: goal-guessing test with the 3B LM (option 3: menu-prompted goal guess → target-seeking play, heuristic-only, on the 6 games where any agent ever finished a level: ar25 lf52 lp85 r11l tn36 vc33), measured in levels finished vs the current objective.
- [!] **G6 FAIL — iteration 2 (2026-08-30 03:49)**: play_v4 0.002 / play_v3 0.000 vs no-model 5.864 (F29). Gate/skip/epochs work as designed; no agent version finishes levels (5/4/2 levels on 25 games) — the play objective is the bottleneck, not the model. **Kernel v8 staged but NOT submitted** (evidence gate). Awaiting user decision on direction (policy iteration vs keep v7 as the linked submission and move to the paper).
- [x] **RESUMED 2026-08-29 ~15:00 IST** (`scripts/resume_sweep.sh`, `poc_arms_obj --resume`): tu93 + tr87 full protocol, **sk48 arm C only** — user decision: its remaining K=32 in-context windows (2 of 3 repeats done, verdict ~0.00) are not worth 1–2 GPU-days; paper footnotes sk48's K=32 arm B as 2 repeats. Agent chain relaunched behind the lanes.
- [x] **ALL GPU RUNS HALTED 2026-08-29 14:25 IST** (user needs the GPU for another job). Killed: run_step3.sh, run_step3_tail.sh, run_step3_lane3.sh, run_agent_chain.sh and the three poc_arms_obj processes (sk48, tu93, tr87). Nothing relaunches by itself. Partial state preserved in the incremental JSONs: sk48 = arm A + B k8 ×3 + B k32 r0 complete, r1 partial; tu93 = A, B, C r0 complete, C r1 partial; tr87 = A + B k8 r0 partial. **Before restarting:** add row-level resume to poc_arms_obj.py (skip evals whose rows exist; redo only the incomplete repeat), then relaunch the three games + `run_agent_chain.sh` (edit its PID waits). sk48's arm B is pathological (~25k-token K=32 prompts, 6–12 min/question) — decide with the user whether its remaining arm-B windows are worth ~1–2 GPU-days.
- [~] **Iteration-2 agent CODED** (2026-08-29, commit 322365c): gate / skip / cost-aware epochs; `ARC_AGENT_ITER=1` = v3 ablation. Queue (`scripts/run_agent_chain.sh`, PID 495657): sweep (main + tail lane) → play_v3 → play_v4 → bp35 rerun. Then G6 verdict → T4 visible rerun → submit (pre-approved, report it). Sweep 13/17 done; sk48, tu93 running; tr87 next.
- [x] **v1 smoke submitted** — kernel `raoulbiagioni/arc-action-economy-v1` v1, submission 55736908 (2026-08-24). Diagnostic read: ~0.00 = crash; ~0.09-level = v0 fallback ran; better = model path worked on the judging GPU.
- [x] **D4 submitted** — kernel `raoulbiagioni/arc-action-economy-v0` v1, submission 55596569, **PENDING >3.5h** (forum reports ~2h reruns; watch for the known gateway-sidecar bug → 0.00 + 3411-byte dummy parquet).
- [x] **F3 metric fix** — shared `metrics.py` (accuracy, base_rate, trivial_baseline, lift, balanced_accuracy, MCC). Re-analysis: gemma3:12b MCC **−0.264**, anti-correlated with reality.
- [x] **Native ollama transport** — `think:false`; qwen3.8:27b working (raw probe acc 0.889 vs gemma3 0.31, needs base-rate correction to compare properly).
- [x] **PRD v3.3** — §5.1c (three pilot-forced corrections), §5.1d (paired probes + honest hardware justification), §5.3 metrics, R12 mitigation, entropy→dispersion harmonized.
- [x] **Calibration battery** (`scripts/calibration_battery.py`) — per-rung noise floor with rule-comprehension contamination check. **Written, not yet run** (GPU busy).
- [x] **Paired-probe runner** (`scripts/run_paired_probe.py`) — imports verified, **not yet run against models**.
- [~] **qwen3.8 rung cells** — 6 cells running since 10:29; ~30 min/cell (slower than gemma3's 12.8), ETA ~3h.

- [x] **D4 SCORED: 0.09** (submission 55596569, COMPLETE). **Pipeline works — no gateway bug.** Non-zero leaderboard score from a model-free heuristic; G3 (valid non-trivial submission) achieved. Leaderboard top is ~2.8; rank ~1925/2380.
- [!] **qwen3.8 cells STOPPED** (user, 2026-08-18) — F6: unbudgeted reasoning makes each decision ~3 min (~90 min/cell). Four options recorded in findings F6; **awaiting user choice before any rerun.**

**Next on resume (nothing running; GPU free):**
1. Decide the F6 option for the qwen rung (brevity / model-level think-off / accept cost / vLLM).
2. **Add pre-flight cost calibration to the harness** — one full decision measured (tokens + seconds) before any sweep launch. This is the fix for the F5+F6 class of error.
3. Then: two-rung ladder datum, calibration battery per rung, first paired-probe episode, power-fixed cells.

## Ladder decisions (2026-08-18, user-approved)

- **Ladder = same-family Qwen3.5 only**: 2B (r1) / 4B (r2) / 9B (r3) / **27B (r4)** / 35B-A3B (r5).
  27B download started 2026-08-18 (~54 GB, `Qwen/Qwen3.5-27B`, vision-capable — `Qwen3_5ForConditionalGeneration`).
  r1+r2 stopped to make room (both already measured in F8); ollama/hermes untouched. Keeps capability as the only varying factor (attacks R12).
- **Qwen3.8-27B is NOT a ladder rung.** Different generation → would confound the curve. It is the *submission candidate* (what the competition's leading agents run) and gets characterised separately, closer to submission work. ollama's copy is 4-bit GGUF (15.6 GB vs ~55 GB full) so it is also precision-mismatched to the ladder — fine for submission testing, not for the curve.

## Work order (updated 2026-08-18, user-directed)

**Top priority on resume: D4 submission packaging.** Submit early with a throwaway-quality agent purely to validate the pipeline (Kaggle packaging via ARC-AGI-3-Agents framework, offline vLLM wheels per Reki's recipe, model as Kaggle asset, gateway protocol, 14-min first-action deadline). One submission/day makes pipeline debugging slow — start now, don't wait for a good agent. Then, in order: F2.5 data-quality check → throughput (vLLM container / think-off transport) → paired-probe design fold-in → power-fixed countable cells.

## Work order (from PRD §7)

1. **Gate 0 field scan** (current): search competition notebooks + forum for world models, transition/dynamics models, planning, model-based RL, information gain, active learning, cross-game transfer. Read the three Milestone 1 notebooks in full (links in PRD §12). Write `docs/gate0-field-scan.md` with an explicit verdict: Track 1 open / partially explored / crowded. **Exit criterion:** if well-explored, flag for user decision (demote Track 1) — do not decide alone.
2. **Reki baseline**: download the 2nd-place notebook, get it running against the local offline harness, reproduce a nonzero score.
3. **Instrumentation**: budget accountant (real actions, tokens, GPU-s, wall-clock per episode).
4. **Representation ablation prep**: harness support for image / ascii / both / split arms.

## Deferred fixes (do when nothing is running)

- [ ] **`scripts/ladder_leg.sh`: pre-flight on a certified game, not `ls20`.**
      The cost probe is hard-coded to `ls20`, which F12 retired and which has 4
      candidates against the certified games' 5-8. It therefore under-reads the
      real per-decision cost (22.6 s measured on ls20 vs 31.7 s on cd82).
      Change to the first entry of `$GAMES`. **Do not edit while a leg is
      running** - bash reads a script incrementally, so editing it mid-execution
      can make it resume at the wrong byte offset.
- [ ] **`scripts/preflight.py`: `calls`/decision line prints nothing** when the
      trace lacks a `calls` field (the `run_cell` path). Either thread it
      through or drop the line - a silent-nothing is worse than either.

## Rules

- Commit meaningful progress to git with clear messages; update the State section above and the relevant `docs/` memo each iteration.
- Competition (leaderboard) submissions are pre-approved (user, 2026-08-25): submit when readiness evidence supports it, report each one. The 1/day quota and evidence gates still apply.
- The PAPER is the exception: it is never submitted without the user reviewing the draft first — review, then approval, then submission. This covers the Paper Track write-up and anything else published under the user's name.
- Paper drafting follows `docs/paper-rubric.md` (fetched 2026-08-27): six 0–5 rubric categories; the linked Kaggle submission's score IS the Accuracy category; the paper must cover the submitted agent (prediction study as evidence); novelty positioned against Akyürek 2024 TTT; results = leaderboard + public eval only; short and clear; earlier submission wins ties.
- Prefer local/offline work; the Kaggle MCP competition endpoints partially fail on ARC competitions (known) — fall back to web fetch of kaggle.com/docs.arcprize.org.
- If blocked >2 iterations on the same obstacle, write the blocker into State and surface it to the user instead of thrashing.
- Variance discipline: any measured result needs ≥3 repeats before it goes in a memo as a finding.

## Stop conditions

- All items in State are checked, or
- A gate fails in a way that requires user re-planning, or
- The user says stop.
