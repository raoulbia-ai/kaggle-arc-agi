#!/bin/bash
# No-wipe-only ablation (ours) — hidden sample; gated on the control submission having gone in and the save-run being DONE.
G=/home/raoulbia/projects-misc/kaggle-arc-agi/replicates; export PATH="/home/raoulbia/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
[ -f $G/NOWIPE_SUBMITTED ] && exit 0
[ -f $G/CONTROL_SUBMITTED ] || exit 0
python3 -c "import json,sys; s=json.load(open('$G/nowipe/status.json')); sys.exit(0 if s.get('stage')=='DONE' else 1)" || exit 0
V=$(python3 -c "import json; print(json.load(open('$G/nowipe/status.json')).get('version', 1))")
cd /home/raoulbia/projects-misc/kaggle-arc-agi
out=$(uvx --from kaggle kaggle competitions submit -c arc-prize-2026-arc-agi-3 -k raoulbiagioni/taaf-duck-nowipe-flashnext -v $V -f submission.parquet -m "Duck harness + NO-WIPE-ON-DEATH (ours; ablation of our episode ledger, sha 2195e481) on keithtyser's Flash-Next recipe: one harness condition changed so GAME_OVER no longer erases the model's own carried world model (RESET restarts the same level; the stock harness lost 11/11 such notes at death in our control cell). Nothing else changed. Credit: Tufa Labs (harness), keithtyser (serving recipe)." 2>&1)
echo "$(date -Is) $out" >> $G/submit_nowipe.log
sleep 30; if uvx --from kaggle kaggle competitions submissions -c arc-prize-2026-arc-agi-3 2>/dev/null | grep -q "NO-WIPE-ON-DEATH (ours"; then touch $G/NOWIPE_SUBMITTED; printf "\n## %s — NO-WIPE cell submitted (ours, hidden sample)\n\n%s\n" "$(date +%F)" "$out" >> docs/journal.md; fi
