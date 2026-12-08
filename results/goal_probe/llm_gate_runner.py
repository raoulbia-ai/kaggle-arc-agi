"""Frozen-LLM retrospective gate: 5 checkpoints, one schema, gpt-oss:20b @ temp 0."""
import json, urllib.request

SCHEMA = """You are analysing a grid-based puzzle game that an automated agent is learning to play from scratch.
The agent has correct low-level perception and control, but it is stuck: it does not know what concept or goal structure the game uses.
Below are compact factual observations gathered so far, including experiments that already FAILED.

Propose at most 5 RANKED hypotheses (most promising first) about the missing game concept (its goal structure or interaction mechanism).
For each hypothesis give exactly:
H<n>: <one-sentence generic mechanism/relation - no game-specific coordinates>
E<n>: <one cheap discriminating experiment the agent could run to test it>

Be concrete and testable. Generic concepts only. No vague advice like "explore more"."""

PACKETS = {
"CP1_re86": """OBSERVATIONS:
- Arrow keys move a coloured rectangular block ("mover") in fixed steps; walls block it.
- A 5th key switches control between several such movers of different colours/sizes.
- The board contains several small static objects of one colour, scattered apart, plus unrelated decorations.
- Moving a mover onto or next to one static object produces no level completion and no visible change.
- Standing on one object with one mover for many turns: nothing.
FAILED EXPERIMENTS:
- "reach the single largest object with the active mover": completed, level did not advance.
- "touch each static object once, one after another, with one mover": completed, level did not advance.
CURRENT FAILURE: the agent has no hypothesis for what configuration ends the level.""",

"CP2_cn04": """OBSERVATIONS:
- One controllable shape moves on a coarse lattice with arrow keys.
- Pressing a 5th key makes the shape VANISH and a differently-shaped object of similar colours appear in the same place; the old one is gone from the board.
- Repeated presses produce a sequence of different shapes; eventually shapes repeat.
- Each such shape, while present, moves identically under the arrow keys.
- The level has a large hollow static structure and small static blocks resembling fragments of the shapes.
- The agent currently registers every newly seen shape as a brand-new independent object; its registry has grown to dozens of entries, and its planner proposes placing several of these "objects" at different targets simultaneously.
FAILED EXPERIMENTS:
- planning that assigns two of these shape-objects to two different positions at once: never realisable.
CURRENT FAILURE: object bookkeeping explodes and multi-object plans are never executable.""",

"CP3_wa30": """OBSERVATIONS:
- A 4x4 block moves 4 pixels per keypress on an open field.
- Three small boxes and one larger rectangular frame structure are static.
- The bottom row of the screen shrinks by one pixel every few actions (a time limit).
- Moving next to a box changes the box's border colour; moving away changes it back (transient).
- Pressing the 5th key while next to a box changes the box's colour persistently.
- After that press, when the agent later looked back, the box was NO LONGER at its original location.
FAILED EXPERIMENTS:
- "visit all boxes once": level did not advance.
- "toggle each box's colour with the 5th key and leave it": level did not advance.
CURRENT FAILURE: no hypothesis links the boxes, the press, and the frame structure to level completion.""",

"CP4_tn36": """OBSERVATIONS:
- The game is click-based. Clicking one particular button-like object triggers a multi-frame animation.
- During the animation, a small cursor visits a horizontal row of small framed cells one after another, in order.
- Also during the animation, a separate object elsewhere moves step by step; the number and direction of its steps differ between runs.
- Each framed cell contains a small glyph; clicking inside a framed cell changes its glyph.
- After the animation, the moving object returns to its starting place.
FAILED EXPERIMENTS:
- treating the button as a one-shot "do something" trigger and pressing it repeatedly: object repeats similar excursions, level does not advance.
- ignoring the framed cells as decoration.
CURRENT FAILURE: the agent cannot make the moving object reach a target location.""",

"CP5_wa30_facing": """OBSERVATIONS:
- The moving 4x4 block has a 4-pixel strip of a different colour along one of its edges.
- The strip is always on the edge pointing in the direction of the most recent movement.
- Moving to stand directly beside a box SOMETIMES produces a transient border-colour change on the box and sometimes produces nothing, at identical distances.
- Reviewing logs: every time the border change occurred, the final movement step had been TOWARD the box; every time nothing happened, the final step had been alongside or away from it.
- A 5th-key press next to a box only has an effect when the border change is currently present.
FAILED EXPERIMENTS:
- pure proximity-based interaction (stand next to the box from any approach): unreliable.
- attributing the inconsistency to perception errors: perception verified correct.
CURRENT FAILURE: the agent cannot reliably activate the interaction."""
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
json.dump(results, open("results/goal_probe/llm_gate_qwen7b.json", "w"))
