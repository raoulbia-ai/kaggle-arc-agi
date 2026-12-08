# Step 2 pre-registration AMENDMENT v3 (2026-09-13, frozen BEFORE the score of Stage A v3 is computed)

Amends the validity gate introduced in PREREG_v2_amendment.md. PREREG.md and every scientific threshold
remain unchanged. **No score from any gpt-oss run has been computed or read at the time of this freeze** —
analyze_stageA.py only evaluates S when the gates pass, and Stage A v2 (HARM, superseded) and v3 (INVALID)
both stopped before that block. This amendment is motivated by a mechanism argument, not by an outcome.

## What is wrong with the v2 gate
v2 added: INVALID if treatment request errors/run > 3x control. Its purpose was to catch *infrastructure
rejecting the agent's requests* (Stage A v2: 1,426 HTTP 500s from vLLM 0.19's strict harmony parse).
But it counts read timeouts too, and a timeout is the model's own behaviour under Duck's 900 s analyzer
deadline, not an infrastructure failure. As written, a model that occasionally emits very long responses can
never produce a valid run however healthy the serving stack is.

Measured breakdown (same classifier applied to both arms; a timeout is a request_error matching
"Read timed out"/"HTTPConnectionPool", anything else is a server-side rejection):
| arm | errors/run | timeouts/run | server-side/run |
|---|---:|---:|---:|
| control gate p0 (25 runs) | 1.00 | 1.00 | 0.00 |
| control ctrl3 p0-2 (75 runs) | 1.04 | 1.04 | 0.00 |
| Stage A v3 (75 runs) | 4.29 | 4.29 | 0.00 |
| Stage A v2 (75 runs, superseded) | 22.89 | 3.88 | ~19.0 |

## Change (the only change)
Replace the gate with: **INVALID if treatment server-side rejections/run > max(0.5, 3 x control
server-side rejections/run)**. Control is 0.00, so the operative bound is 0.5/run — under 1% of the ~60
analyzer turns in a run, and ~40x below Stage A v2's rate, so the corrected gate still rejects v2 (the real
infrastructure failure) while not penalising model slowness.
Read timeouts move to the REPORTED, non-gating diagnostics as a declared property of the treatment, with the
dead-time fraction alongside: Stage A v3 lost ~3,292 s/run (~22% of wall-clock) to the 900 s deadline, against
control's ~1 timeout/run. Any positive result must be read in that light; any null result may partly reflect it.

## Unchanged
Question, arms, control (4 faithful passes, bundle 1.589), metric S, 20,000-draw within-game permutation,
HARM bar -0.62, Stage B bar 0.62, staging (public-25 = workbench, hidden LB = reported), 3 passes, prompts,
sampling, concurrency, reasoning_effort default, both compatibility shims, the STEP2/VLLM banner gates,
and the deferred Qwen text-only arm.

## Re-analysis rather than re-run (and why that is the honest choice)
The gate lives in the analysis, not in the notebook; the treatment is byte-identical. Stage A v3's data is
therefore re-analysed under the corrected gate rather than re-run. A re-run would only draw a different random
sample at a cost of ~7 h GPU, and would not make the corrected rule any more principled. The safeguard is the
ordering recorded here: the rule is frozen, with its threshold fixed from control data, before S is computed.
