"""SELECTIVE-WIPE patch (ours, sel-wipe-v1) for the pristine Tufa tool_agent.py (sha 535ee88b...).
On GAME_OVER the stock harness erases the whole model-authored world model although RESET restarts the same level. The
no-wipe ablation kept everything and died more (1.40 deaths/run vs 0.76-0.88): the agent re-executes the plan that killed
it. This patch keeps what stays valid (world/goal/action models), clears what led to the death (plan, open questions), and
records the failure as a finding so the next plan is made against it. Level transition / run end still clear everything.
usage: apply_selwipe_patch.py PATH/tool_agent.py"""
import hashlib, json, sys
from pathlib import Path
p = Path(sys.argv[1]); s = p.read_text(); before = hashlib.sha256(s.encode()).hexdigest()
old = '''        if summary.get("level_transition") or summary.get("run_complete") or summary.get("game_over"):
            for key in (
                "world_model",
                "goal_model",
                "action_model",
                "recent_findings",
                "open_questions",
                "current_plan",
            ):
                self._summarized_knowledge[key] = ""
'''
new = '''        if summary.get("level_transition") or summary.get("run_complete"):
            for key in (
                "world_model",
                "goal_model",
                "action_model",
                "recent_findings",
                "open_questions",
                "current_plan",
            ):
                self._summarized_knowledge[key] = ""
        elif summary.get("game_over"):
            # sel-wipe-v1: RESET restarts the same level, so the world/goal/action models stay valid; what led to the
            # death (the plan, the open questions) is cleared and the failure is recorded as a finding.
            seq = [str(n).strip() for n in (summary.get("executed_actions") or []) if str(n).strip()]
            tail = ", ".join(seq[-6:]) if seq else "unknown"
            end = summary.get("end_action_num")
            note = f"GAME_OVER at action {end} after [{tail}]: the previous plan failed; do not repeat it unchanged."
            prev_findings = _normalize_summary_text(self._summarized_knowledge.get("recent_findings", ""), max_chars=160)
            self._summarized_knowledge["recent_findings"] = f"{note} {prev_findings}".strip()
            self._summarized_knowledge["open_questions"] = ""
            self._summarized_knowledge["current_plan"] = ""
'''
assert s.count(old) == 1, s.count(old); s = s.replace(old, new); p.write_text(s); after = hashlib.sha256(s.encode()).hexdigest()
(p.parent / "SELWIPE_PATCH_IDENTITY.json").write_text(json.dumps({"target": str(p), "sha256_before": before, "sha256_after": after, "patch": "sel-wipe-v1"}, indent=2))
print(f"patched {p}: {before[:12]} -> {after[:12]}")
