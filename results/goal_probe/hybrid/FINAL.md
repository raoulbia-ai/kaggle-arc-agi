# Proactive-hybrid FINAL (prereg 5b19793) — EARLY STOP, NO ACTION-LEVEL GAIN

| task        | CONS              | hybrid                    | judge calls |
|-------------|-------------------|---------------------------|-------------|
| CondPassage | WIN @163 (banked) | WIN @143                  | 0           |
| RemoteToggle| WIN @204 (banked) | WIN @204                  | 0           |
| DecoyForest | WIN @1,459        | WIN @1,459 (identical)    | 0 (T1 never fired: episodes end by forced timeout, not voluntary reset) |
| ChainLevel2 | 1 level @8,000    | 0 levels @8,001 (WORSE)   | 10 (~7.5 min inference) |

Call ledger (ChainLevel2): probe_6 x2 (evidence-grounded, but CONS explores
those anyway - NEUTRAL), probe_12 x1 (NEUTRAL), cross_12 x6 (repeated the
same directive with no memory of its prior futility; consumed actions CONS
would have spent progressing - HARMFUL in aggregate). 0 HIGH VALUE calls.
Trigger discipline itself worked perfectly: zero spurious calls on all
solved tasks; authoritative evidence machinery never overridden; no
unsupported claims in any judge response.

Diagnosis (three stacked reasons, all structural):
1. Where CONS succeeds, judgement has nothing to add - the candidates are
   CONS's own repertoire, so the model can only reshuffle it.
2. Where CONS fails (ChainLevel2), the blocker is EXECUTION-layer
   (parity-locked phase alignment), which no candidate can express and no
   judgement can fix.
3. Fresh-context judging repeats directives; a packet-memory of prior
   directives would be needed - but that road leads back to the workbench.

The model-screen result stands (packets make even mid-size models judge
well); what this experiment adds: good packet-judgement converts to
capability ONLY where the binding constraint is a judgement bottleneck, and
on our current diagnostic suite it is not - the constraints are execution
gaps and already-solved mechanisms. VERDICT: NO ACTION-LEVEL GAIN - CLOSE
HYBRID IDEA (on this evidence base; a genuine judgement-bottleneck
diagnostic - e.g. true zero-gradient goal ambiguity that CONS's frontier
does not already handle - was not demonstrated to exist in our suite).
