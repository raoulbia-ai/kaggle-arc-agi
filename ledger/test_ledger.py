"""Unit test: exercise _EpisodeLedger with synthetic step summaries shaped like tool_agent._summarize_step_sequence output."""
import re, sys
from typing import Any
src = open(sys.argv[1]).read(); m = re.search(r"\nclass _EpisodeLedger:.*?(?=\ndef _request_tool_choice\()", src, re.S); ns = {"Any": Any}; exec(m.group(0), ns); L = ns["_EpisodeLedger"]
def summ(actions, *, level, end, game_over=False, level_transition=False): return {"executed_actions": list(actions), "level": level, "end_action_num": end, "game_over": game_over, "level_transition": level_transition, "run_complete": False}
def items(actions, changed=True): return [{"executed": True, "executed_actions": list(actions), "board_changed": changed}]
l = L(); assert l.render() == []
l.record(summ(["ACTION1", "ACTION2"], level=1, end=2), items(["ACTION1", "ACTION2"]))
l.record(summ(["ACTION3"], level=1, end=3, game_over=True), items(["ACTION3"], changed=False))
r = "\n".join(l.render()); assert "Deaths on this level so far: 1" in r and "death #1 at action 3: last executed [ACTION3]." in r and "ACTION1 1 (1)" in r and "ACTION3 1 (0)" in r, r
l.record(summ(["ACTION5", "ACTION3"], level=1, end=6, game_over=True), items(["ACTION5", "ACTION3"]))
r = "\n".join(l.render()); assert "death #2 at action 6: last executed [ACTION5, ACTION3] -- final action ACTION3 also ended 1 earlier death(s)" in r, r
l.record(summ(["ACTION2", "ACTION4"], level=2, end=9, level_transition=True), items(["ACTION2", "ACTION4"]))
r = "\n".join(l.render()); assert "Deaths" not in r and "level 1->2 at action 9 after [ACTION2, ACTION4] (2 deaths on that level)" in r and "Actions executed" not in r, r
for k in range(7): l.record(summ([f"ACTION{k%3+1}"], level=2, end=10 + k, game_over=True), items([f"ACTION{k%3+1}"]))
r = "\n".join(l.render()); assert "Deaths on this level so far: 7" in r and r.count("death #") == 5 and "death #3 " in r and "death #7 " in r, r
l.record(None, None); l.record(summ([], level=2, end=20, game_over=True), [])
assert l.deaths[-1]["final"] is None and "unknown" in "\n".join(l.render())
print("ledger unit test OK; sample render:\n" + "\n".join(l.render()))
