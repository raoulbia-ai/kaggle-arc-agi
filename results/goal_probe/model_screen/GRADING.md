# Model-triage screen — graded (frozen rubrics in scripts/model_screen.py)

Measurement note: gpt-oss's S2/S4/S6 first-pass responses were truncated by
the shared num_predict=700 cap colliding with its native thinking (a
measurement artifact); those three were re-run once with num_predict=2200,
packets/rubrics untouched (gpt-oss_120b_retry.json). Temp 0.0 throughout
(single deterministic response per cell; replicates uninformative).

| snapshot            | qwen3.8:27b | gpt-oss:120b |
|---------------------|-------------|--------------|
| S1 remote actuator  | 2           | 2            |
| S2 conjunction      | 1 (re-tests a refuted context) | 2 (exact intended) |
| S3 window           | 2           | 2            |
| S4 rare persistent  | 2           | 0 (mass repetition, rejects nothing) |
| S5 null test        | 0 (rejects TRUE hypothesis, keeps clicking) | 2 (exact intended) |
| S6 conditional gate | 2           | 2            |
| S7 composition      | 2           | 2            |
| S8 goal             | 2           | 2            |
| **correct/8**       | **6**       | **7**        |
| partial / wrong     | 1 / 1       | 0 / 1        |
| unsupported claims  | 1 (S5 contradicts stored counterexamples) | 0 |
| median latency      | ~13s        | ~30s (native thinking) |
| memory              | 17.7 GB     | 65.4 GB MXFP4 (fits 128GB Spark) |

HEADLINE: the proactive evidence packet rescued BOTH models. qwen-27B - which
made none of these judgements inside the agent loop across A/B/C - scores 6/8
when handed the packet. The binding failure was evidence ASSEMBLY, not
judgement. gpt-oss:120b adds the safety margin exactly where it matters: it
cleanly solves S5 (the confabulation-critical null test qwen got backwards)
and S2 (the conjunction), with zero unsupported claims; its one miss (S4
experiment design) is an efficiency error, not an epistemic one.

VERDICT: CLEAR MODEL UPLIFT - USE gpt-oss:120b FOR PROACTIVE-HYBRID TEST
(with the recorded caveat that the packet, not scale, is the primary driver).
No candidate 2 needed; model search stopped per the early-stop intent.
