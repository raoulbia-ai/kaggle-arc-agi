#!/bin/bash
# One-shot: re-submit the identical ledger kernel v1 as hidden sample #2 (first slot after the UTC day boundary).
G=/home/raoulbia/projects-misc/kaggle-arc-agi/ledger; export PATH="/home/raoulbia/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
[ -f $G/REPLICATE_SUBMITTED ] && exit 0
cd /home/raoulbia/projects-misc/kaggle-arc-agi
out=$(uvx --from kaggle kaggle competitions submit -c arc-prize-2026-arc-agi-3 -k raoulbiagioni/taaf-duck-episode-ledger-on-flash-next -v 1 -f submission.parquet -m "Hidden-set REPLICATE of 56219787 (identical kernel v1): Duck harness + our episode ledger on keithtyser's Flash-Next recipe. Purpose: second sample of the same code to separate a run fault from a real effect (first sample 2.60). Credit: Tufa Labs (harness), keithtyser (serving recipe)." 2>&1)
echo "$(date -Is) $out" >> $G/submit_replicate.log
echo "$out" | grep -qi "success\|submitted" && { touch $G/REPLICATE_SUBMITTED; printf "\n## %s — Ledger v1 RE-SUBMITTED as hidden sample #2\n\n%s\n" "$(date +%F)" "$out" >> docs/journal.md; }
