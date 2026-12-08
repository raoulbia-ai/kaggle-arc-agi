#!/bin/bash
# Selective-wipe cell (ours) — hidden sample; gated on the no-wipe submission having gone in, the save-run DONE, and the PREREG death-rate gate.
G=/home/raoulbia/projects-misc/kaggle-arc-agi/replicates; export PATH="/home/raoulbia/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
[ -f $G/SELWIPE_SUBMITTED ] && exit 0
[ -f $G/NOWIPE_SUBMITTED ] || exit 0
[ -f $G/selwipe2/GATE_OK ] || exit 0
V=$(python3 -c "import json; print(json.load(open('$G/selwipe2/status.json')).get('version', 1))")
cd /home/raoulbia/projects-misc/kaggle-arc-agi
out=$(uvx --from kaggle kaggle competitions submit -c arc-prize-2026-arc-agi-3 -k raoulbiagioni/taaf-duck-selwipe-flashnext -v $V -f submission.parquet -m "Duck harness + SELECTIVE WIPE ON DEATH (ours, sel-wipe-v1) on keithtyser's Flash-Next recipe: on GAME_OVER the harness keeps the model's world/goal/action models (RESET restarts the same level), clears the plan that led to the death and records the failure as a finding. Motivated by our measurements: the stock wipe loses valid notes; a full no-wipe made the agent re-execute the killing plan (1.40 vs 0.8 deaths/run). Credit: Tufa Labs (harness), keithtyser (serving recipe)." 2>&1)
echo "$(date -Is) $out" >> $G/submit_selwipe.log
sleep 30; if uvx --from kaggle kaggle competitions submissions -c arc-prize-2026-arc-agi-3 2>/dev/null | grep -q "SELECTIVE WIPE ON DEATH (ours"; then touch $G/SELWIPE_SUBMITTED; printf "\n## %s — SELECTIVE-WIPE cell submitted (ours, hidden sample)\n\n%s\n" "$(date +%F)" "$out" >> docs/journal.md; fi
