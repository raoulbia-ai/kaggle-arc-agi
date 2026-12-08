#!/bin/bash
# Declared BASE CONTROL submission (user approved 2026-09-14 "control OK"): unmodified public recipe, credited, never selected as final.
G=/home/raoulbia/projects-misc/kaggle-arc-agi/replicates; export PATH="/home/raoulbia/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
[ -f $G/CONTROL_SUBMITTED ] && exit 0
python3 -c "import json,sys; s=json.load(open('$G/control/status.json')); sys.exit(0 if s.get('stage')=='DONE' else 1)" || exit 0
[ -f /home/raoulbia/projects-misc/kaggle-arc-agi/ledger/REPLICATE_SUBMITTED ] || exit 0
V=$(python3 -c "import json; print(json.load(open('$G/control/status.json')).get('version', 1))")
cd /home/raoulbia/projects-misc/kaggle-arc-agi
out=$(uvx --from kaggle kaggle competitions submit -c arc-prize-2026-arc-agi-3 -k raoulbiagioni/taaf-duck-flashnext-control -v $V -f submission.parquet -m "CONTROL (not our work): byte-identical copy of keithtyser's public Duck + Qwen3.8-Flash-Next NVFP4 + MTP notebook, submitted once as a declared single-run baseline for attributing our own harness change (episode ledger, 56219787 = 2.60). Credit: Tufa Labs (harness), keithtyser (serving recipe). Will not be selected as a final submission." 2>&1)
echo "$(date -Is) $out" >> $G/submit_control.log
sleep 30; if uvx --from kaggle kaggle competitions submissions -c arc-prize-2026-arc-agi-3 2>/dev/null | grep -q "CONTROL (not our work)"; then touch $G/CONTROL_SUBMITTED; printf "\n## %s — BASE CONTROL submitted (declared, credited, not ours)\n\n%s\n" "$(date +%F)" "$out" >> docs/journal.md; fi
