# Step 2 pre-registration AMENDMENT v2 (2026-09-13, before any Stage A re-run data exists)

Amends gptoss/PREREG.md (sha256 19d80ebb…, unchanged and still in force for everything not listed here).
Trigger: Stage A v2 returned HARM with T bundle 0.000 — caused by an infrastructure defect, diagnosed and
reproduced locally, not by model capability. No result from the amended arm exists; nothing below was chosen
after seeing an outcome of the amended treatment.

## What the Stage A v2 run established (evidence, not choice)
1,717 request failures (22.9/run vs control 1.03); 1,426 were HTTP 500. Reproduced locally on the exact
version the wheelhouse pins (openai_harmony 0.0.8):
- 1,416 × `HarmonyError: Unexpected token N while expecting start token N` — gpt-oss continues writing after
  it has closed a harmony message (text after `<|end|>`, `<|call|>` or `<|return|>` with no `<|start|>`).
- 10 × `HarmonyError: Unknown role: functions.python[...]` — the model role-plays a tool-author turn.
vLLM 0.19 drives a strict StreamableParser over generated tokens in two UNPROTECTED places
(`parse_chat_output` at chat_completion/serving.py:1324 and `OpenAIToolParser.extract_tool_calls`), so the
error becomes a 500. vLLM 0.17.1 (local) tolerated it — which is exactly why local integration passed and
why PREREG.md's declared limitation ("local 0.17.1 vs Kaggle 0.19") materialised.
Serving itself was healthy: 231,008 tokens KV, max_waiting 0, 0 preemptions, 617 tok/s.

## Change 1 — serving-stack shim (new)
`duck-harness/gptoss/vllmpatch/vllm_harmony_tolerance.py`, delivered by a sitecustomize on the vLLM server's
PYTHONPATH and gated by `VLLM_HARMONY_TOLERANT=1`: `parse_output_into_messages` stops at the first
HarmonyError and keeps the well-formed prefix. Verified locally against harmony 0.0.8 — a trailing-junk
response still yields its analysis AND its tool call; well-formed output parses identically. This restores
the tolerance vLLM 0.17.1 had. It changes no prompt, model, sampling, tool or agent behaviour.

## Change 2 — JSON-escape repair in the disclosed adapter
gpt-oss writes code containing invalid JSON escapes (e.g. an undoubled `\d`); vLLM passes the text through
unparsed, Duck's json.loads fails, the call degrades to `{}` and the turn is wasted (174 occurrences,
~15% of responses on Kaggle vs ~2% locally). `duck_toolname_normalize.repair_json_arguments` doubles only
backslashes that are not already valid JSON escapes, and only when that makes the string parse; otherwise
the original is left untouched. Format repair, no capability change.

## Change 3 — request-error validity gate (corrects my design error)
PREREG.md listed request errors per run as "reported alongside, not gating", so a run in which 83% of
requests failed was scored HARM instead of INVALID. Added gate: **INVALID if treatment request
errors/run > 3 × control (i.e. > 3.09)**. Also gating: the server log must contain
`VLLM HARMONY TOLERANCE ACTIVE`.

## Unchanged
Question, arms, control (4 faithful passes, bundle 1.589), primary metric S, within-game permutation with
20,000 draws, HARM bar -0.62, Stage B bar 0.62, staging (public-25 = workbench, hidden LB = reported),
3 passes, prompts, sampling, concurrency, reasoning_effort default, deferred Qwen text-only arm.
The Stage A v2 HARM verdict is NOT retroactively reclassified; it stands as recorded, with its cause.

## Honest scope statement
The gpt-oss arm is now "Duck + gpt-oss with two disclosed compatibility shims", not "faithful Duck with the
model swapped". Both shims repair output-format handling; neither adds capability, game knowledge or prompt
changes. Residual risk: vLLM 0.19 cannot be executed locally (its wheel is x86-only, this box is aarch64),
so the shim is validated against 0.19's extracted source and the pinned harmony version, not by running it.
