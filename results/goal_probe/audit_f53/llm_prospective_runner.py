"""F53 PROSPECTIVE frozen-LLM checkpoints (2026-08-31).

Protocol: same model (qwen2.5:7b-instruct @ temp 0) and same SCHEMA as the F51
retrospective gate, verbatim.  Packets contain ONLY facts observable in the frozen
agent's own traces/logs from the F53 audit runs (1000-action budget, seed 0).
Packets were frozen BEFORE any manual investigation of these games; the true
mechanisms are unknown to the author at query time.  Scoring happens later, once
each frontier is independently understood.
"""
import json
import urllib.request

SCHEMA = """You are analysing a grid-based puzzle game that an automated agent is learning to play from scratch.
The agent has correct low-level perception and control, but it is stuck: it does not know what concept or goal structure the game uses.
Below are compact factual observations gathered so far, including experiments that already FAILED.

Propose at most 5 RANKED hypotheses (most promising first) about the missing game concept (its goal structure or interaction mechanism).
For each hypothesis give exactly:
H<n>: <one-sentence generic mechanism/relation - no game-specific coordinates>
E<n>: <one cheap discriminating experiment the agent could run to test it>

Be concrete and testable. Generic concepts only. No vague advice like "explore more"."""

PACKETS = {
"P1_ft09": """OBSERVATIONS:
- The game offers only clicking; there are no movement keys.
- The board shows many coloured regions/objects of different sizes and shapes on a background.
- The agent's interaction planner found no click targets matching any pattern it knows (no buttons, no pointer, no movable pieces), so it fell back to clicking roughly 900 distinct cells spread over the whole board.
- Only a small fraction of clicks produced any visible change; clicks on background cells almost never change anything, clicks on coloured cells sometimes do.
- One of the ~1000 clicks ended the attempt (a GAME_OVER).
FAILED EXPERIMENTS:
- clicking nearly every distinct cell once, in a spread-out order: no level progress.
CURRENT FAILURE: the agent has no hypothesis for WHICH cells to click, in what ORDER, or what relation between clicked cells the game rewards.""",

"P2_dc22": """OBSERVATIONS:
- Arrow keys move a small multi-coloured object in fixed 2-pixel steps; the step vector of each key is verified on both axes.
- Much of the board's pixel content changes frequently regardless of what the mover does (animation-like activity away from the mover).
- Planned paths to several distant static-object targets consistently fail: the learned passability map shows no route from the mover's region to those targets.
- Touching the static objects that ARE reachable produced no level completion.
- 7 attempts ended in GAME_OVER during ordinary movement.
FAILED EXPERIMENTS:
- covering each reachable static-object class with the mover, one after another: level did not advance.
- cycling all four keys from many positions to map passability: mapped, but no route to the far targets appeared.
CURRENT FAILURE: the goal hypothesis list is exhausted; the planner alternates between unreachable targets and blind exploration.""",

"P3_sp80": """OBSERVATIONS:
- Level 1 was completed by moving a controllable block onto a static target of a particular class; the agent assumes the same completion rule for level 2.
- Level 2 contains TWO controllable blocks of the same kind; a 5th key switches which block the arrow keys control.
- The agent's plan requires the currently-inactive block to reach a target cell; the currently-active block already sits on a target.
- Pressing the switch key repeatedly does NOT hand control to the other block: after each switch press the active block is unchanged.
- Movement keys move the active block normally; perception of both blocks is stable.
- Many attempts ended in GAME_OVER (over 30 across the episode), far more than in level 1.
FAILED EXPERIMENTS:
- alternating switch-presses and movements for hundreds of actions: control never transfers, the level never advances.
CURRENT FAILURE: the agent cannot obtain control of the second block, or its assumption that level 2 has the same goal structure as level 1 is wrong.""",
}

results = {}
for name, packet in PACKETS.items():
    body = json.dumps({
        "model": "qwen2.5:7b-instruct",
        "prompt": SCHEMA + "\n\n" + packet + "\n\nYour ranked hypotheses:",
        "stream": False,
        "options": {"temperature": 0, "num_predict": 900},
    }).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    results[name] = out.get("response", "")
    print(f"===== {name}\n{results[name]}\n")
json.dump(results, open("results/goal_probe/audit_f53/llm_prospective_f53.json", "w"), indent=1)
