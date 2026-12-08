"""Append the frozen xgpt pre-registration (rule text + hashes + git + models) to the project journal."""
import json
from pathlib import Path

XG = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/xgpt"); CODE = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/xgpt")
JOURNAL = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/docs/journal.md")
fz = json.loads((XG / "frozen_config.json").read_text())
body = (CODE / "PREREG.md").read_text().split("\n", 1)[1].strip()
entry = f"""
## {fz['frozen_at'][:10]} — PRE-REGISTRATION FROZEN: xgpt cross-game post-training (before any training)
Frozen at {fz['frozen_at']} (PREREG.md sha256 {fz['prereg_sha256']}). Epochs = {fz['epochs']} by the pre-declared
rule ({fz['epoch_rule']}; dry run {fz['dry_run']['tok_per_s']} tok/s, est. {fz['dry_run']['est_hours_2ep']} h for 2 epochs,
peak {fz['dry_run']['peak_mem_gb']} GB). Data sha256: {json.dumps(fz['data_sha256'])}.
Base {fz['base_model']['repo']}@{fz['base_model']['snapshot']}; deploy {fz['deploy_model']['repo']}@{fz['deploy_model']['snapshot'][:12]}.
Git: kaggle-arc-agi {fz['git']['kaggle-arc-agi']['head'][:10]} ({fz['git']['kaggle-arc-agi']['dirty_entries']} dirty entries),
duck-harness {fz['git']['duck-harness']['head'][:10]} ({fz['git']['duck-harness']['dirty_entries']} dirty entries).
Code sha256 recorded for {len(fz['code_sha256'])} files in /home/raoulbia/projects-misc/kaggle-arc-agi/local/xgpt/frozen_config.json.

{body}
"""
with open(JOURNAL, "a") as f:
    f.write(entry)
print("journal prereg entry appended:", len(entry), "chars")
