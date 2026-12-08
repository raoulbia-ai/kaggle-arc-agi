"""NO-WIPE-ONLY ablation of the episode-ledger patch: the single harness change that stops
_update_summarized_knowledge_from_step_summary from erasing the model-authored world model on GAME_OVER (RESET restarts the
same level, so the notes remain valid; the floor cell lost 10 of 12 such notes at death). No ledger text, no prompt change.
usage: apply_nowipe_patch.py PATH/tool_agent.py (pristine Tufa file, sha 535ee88b...)"""
import hashlib, json, sys
from pathlib import Path
p = Path(sys.argv[1]); s = p.read_text(); before = hashlib.sha256(s.encode()).hexdigest()
old = '        if summary.get("level_transition") or summary.get("run_complete") or summary.get("game_over"):\n            for key in (\n'
new = '        if summary.get("level_transition") or summary.get("run_complete"):  # no-wipe-v1: GAME_OVER no longer erases the carried world model (RESET restarts the same level)\n            for key in (\n'
assert s.count(old) == 1, s.count(old); s = s.replace(old, new); p.write_text(s); after = hashlib.sha256(s.encode()).hexdigest()
(p.parent / "NOWIPE_PATCH_IDENTITY.json").write_text(json.dumps({"target": str(p), "sha256_before": before, "sha256_after": after, "patch": "no-wipe-v1"}, indent=2))
print(f"patched {p}: {before[:12]} -> {after[:12]}")
