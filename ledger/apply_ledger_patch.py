"""Apply the EPISODE LEDGER patch to a pristine Tufa/Duck tool_agent.py (sha256 535ee88b..., 2063 lines).
Mechanism (measured on 100 control runs, see docs/journal.md 2026-09-13 23:55): death knowledge in the Duck harness has
three failure points -- the model-authored carried world model is absent in 77% of deaths, wiped on every GAME_OVER
when present, and the raw record is evicted from the 31.7k context after ~5 turns; 40% of identical-final-action repeat
deaths happen beyond that horizon. Fix: (1) a harness-maintained ledger of deaths / level-ups / per-action outcomes,
rendered into every prompt from the run's own data, surviving trimming and deaths; (2) the model's own notes are no
longer wiped on GAME_OVER (RESET restarts the same level, so they stay valid) -- only on level transition / run end.
No ground truth, no game-specific content. usage: apply_ledger_patch.py PATH/tool_agent.py"""
import hashlib, json, re, sys
from pathlib import Path

LEDGER_CLASS = '''
class _EpisodeLedger:
    """Harness-recorded facts about this run (deaths, level-ups, per-action outcomes). Model-independent: rendered into
    every prompt whether or not the model wrote notes, survives context trimming, kept across GAME_OVER because RESET
    restarts the same level; cleared (except level-up history) on a level transition."""

    MAX_DEATHS_LISTED = 5
    MAX_SEQ = 6
    MAX_ACTIONS_LISTED = 8

    def __init__(self) -> None:
        self.level: Any = None
        self.deaths: list[dict[str, Any]] = []
        self.levelups: list[dict[str, Any]] = []
        self.tally: dict[str, list[int]] = {}

    def record(self, summary: dict[str, Any] | None, action_results: list[dict[str, Any]] | None) -> None:
        if not summary:
            return
        level = summary.get("level")
        seq = tuple(str(name).strip() for name in (summary.get("executed_actions") or []) if str(name).strip())
        end = summary.get("end_action_num")
        for item in action_results or []:
            if not isinstance(item, dict) or not item.get("executed"):
                continue
            names = item.get("executed_actions")
            if not isinstance(names, list):
                names = [item.get("action_display")] if item.get("action_display") else []
            changed = bool(item.get("board_changed"))
            for name in names:
                name = str(name).strip().split("(", 1)[0].strip()  # tally by action family: MOUSE(row=..,col=..) -> MOUSE
                if name:
                    entry = self.tally.setdefault(name, [0, 0])
                    entry[0] += 1
                    entry[1] += int(changed)
        if summary.get("game_over"):
            final = seq[-1] if seq else None
            same = sum(1 for d in self.deaths if final is not None and d["final"] == final)
            self.deaths.append({"level": level, "step": end, "seq": seq[-self.MAX_SEQ:], "final": final, "same_final_before": same})
        if summary.get("level_transition"):
            self.levelups.append({"from": self.level, "to": level, "step": end, "seq": seq[-self.MAX_SEQ:], "deaths": len(self.deaths)})
            self.deaths = []
            self.tally = {}
        if level is not None:
            self.level = level

    def render(self) -> list[str]:
        lines: list[str] = []
        if self.deaths:
            n = len(self.deaths)
            lines.append(f"- Deaths on this level so far: {n}.")
            start = max(1, n - self.MAX_DEATHS_LISTED + 1)
            for k, d in enumerate(self.deaths[-self.MAX_DEATHS_LISTED:], start=start):
                seq = ", ".join(d["seq"]) if d["seq"] else "unknown"
                rep = ""
                if d["same_final_before"]:
                    rep = f" -- final action {d['final']} also ended {d['same_final_before']} earlier death(s) on this level"
                lines.append(f"  - death #{k} at action {d['step']}: last executed [{seq}]{rep}.")
            lines.append(
                "  - A repeated final action is not always fatal (the board state matters); before repeating one, "
                "inspect `history` around the earlier death and confirm the current state differs."
            )
        if self.levelups:
            parts = []
            for u in self.levelups[-3:]:
                src = u["from"] if u["from"] is not None else "?"
                parts.append(f"level {src}->{u['to']} at action {u['step']} after [{', '.join(u['seq']) or 'unknown'}] ({u['deaths']} deaths on that level)")
            lines.append("- Level-ups this run: " + "; ".join(parts) + ".")
        if self.tally:
            items = sorted(self.tally.items(), key=lambda kv: -kv[1][0])[:self.MAX_ACTIONS_LISTED]
            lines.append(
                "- Actions executed on this level, by action family (count, of which inside a sequence that changed the board): "
                + ", ".join(f"{name} {t[0]} ({t[1]})" for name, t in items) + "."
            )
        if not lines:
            return []
        return [
            "Episode ledger (harness-recorded facts from this run; survives context trimming; RESET restarts the same level, so they remain valid):",
            *lines,
        ]

'''

def main():
    p = Path(sys.argv[1]); s = p.read_text(); before = hashlib.sha256(s.encode()).hexdigest()
    if "_EpisodeLedger" in s: print("already patched"); return
    def rep(old, new, count=1):
        nonlocal s
        assert s.count(old) == count, (old[:60], s.count(old)); s = s.replace(old, new)
    # 1. class definition before _request_tool_choice
    rep("\ndef _request_tool_choice(", LEDGER_CLASS + "\ndef _request_tool_choice(")
    # 2. construct the ledger wherever the world model is (re)initialised (ctor + new session)
    s, n = re.subn(r"^(\s+)self\._summarized_knowledge = _empty_world_model\(\)\n", r"\1self._summarized_knowledge = _empty_world_model()\n\1self._ledger = _EpisodeLedger()\n", s, flags=re.M)
    assert n == 2, n
    # 3. record every executed step
    rep("            self._last_step_summary = self._summarize_step_sequence(action_results)\n            self._update_summarized_knowledge_from_step_summary()\n",
        "            self._last_step_summary = self._summarize_step_sequence(action_results)\n            if getattr(self, '_ledger', None) is None:\n                self._ledger = _EpisodeLedger()\n            self._ledger.record(self._last_step_summary, action_results)\n            self._update_summarized_knowledge_from_step_summary()\n")
    # 4. keep the model's own notes across GAME_OVER (same level after RESET); wipe only on level transition / run end
    rep('        if summary.get("level_transition") or summary.get("run_complete") or summary.get("game_over"):\n            for key in (\n',
        '        if summary.get("level_transition") or summary.get("run_complete"):\n            for key in (\n')
    # 5. render the ledger after the carried world model (separate header, so the carried-model metric stays comparable)
    rep('''        lines = [f"- {label}: {value}" for label, value in entries if value]
        if not lines:
            return []
        return [
            "Working world model carried from earlier turns:",
            *lines,
            "- Revise any item above immediately if `current_frame` or `history` contradicts it.",
        ]
''', '''        lines = [f"- {label}: {value}" for label, value in entries if value]
        ledger = getattr(self, "_ledger", None)  # unpickled solver instances skip __init__
        ledger_lines = ledger.render() if ledger is not None else []
        if not lines and not ledger_lines:
            return []
        out: list[str] = []
        if lines:
            out.extend([
                "Working world model carried from earlier turns:",
                *lines,
                "- Revise any item above immediately if `current_frame` or `history` contradicts it.",
            ])
        out.extend(ledger_lines)
        return out
''')
    p.write_text(s); after = hashlib.sha256(s.encode()).hexdigest()
    (p.parent / "LEDGER_PATCH_IDENTITY.json").write_text(json.dumps({"target": str(p), "sha256_before": before, "sha256_after": after, "patch": "episode-ledger-v1.1"}, indent=2))
    print(f"patched {p}\n  before {before[:12]} after {after[:12]}")

if __name__ == "__main__": main()
