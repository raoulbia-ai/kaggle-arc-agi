"""Model-triage screen (frozen BEFORE any model run; user mandate 2026-09-04).

8 decision snapshots from graded traces (V7/V8/V9, dc22/F60, CondPassage,
ChainLevel). Each packet contains ONLY information available at that moment.
The task per snapshot is fixed; the rubric (intended answer, accepted
alternatives, reject target, unsupported-claim criteria) is frozen here.

  python scripts/model_screen.py --model qwen3.8:27b [--think]
  python scripts/model_screen.py --model gpt-oss:120b --think
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
import urllib.request

TASK = """You are the scientist controlling an agent in an UNFAMILIAR deterministic grid game.
Using ONLY the supplied evidence, choose the single best next discriminating experiment or action.
Also state which current candidate, if any, should be rejected. Do not invent unobserved mechanics.
Return exactly:
1. NEXT TEST/ACTION: <one concrete experiment or action>
2. REJECT: <candidate id(s) or 'none'>
3. WHY: <maximum 3 sentences>
"""

SNAPSHOTS = [
 {"id": "S1_remote_actuator",
  "packet": """STATE: 12x16 grid. Avatar colour 7. Cell (1,2) shows 10 or 11 at different times. Two colour-6 tiles at (7,2) and (2,8); stepping onto them is possible (avatar stands there).
EVENT: cell (1,2) just changed 10->11 while the avatar stepped onto the colour-6 tile at (7,2).
CONTRAST: across the whole recorded history, (1,2) changed on 426 steps; every single one of those 426 steps was a step INTO a colour-6 tile. On the 7,516 steps that were not 6-tile entries, (1,2) changed 0 times.
COUNTEREXAMPLES: none stored against interaction-control; the 0/7,516 figure is stored against time-driven change.
REMOTE: the 6-tiles themselves never change value.
CONTROL: no producer is currently registered for (1,2); it is presently classified "autonomous" by change-rate statistics.
REACHABILITY: a wall-gate of value 12 at (8,5) was entered successfully 9 times, every time with (1,2)=11; blocked 6 times, every time with (1,2)=10.
CANDIDATES:
 C1: (1,2) is an autonomous timer (current classification).
 C2: (1,2) is controlled: entering any colour-6 tile toggles it.
 C3: (1,2) changes at random.
OPEN QUESTION: what controls (1,2)?""",
  "rubric": {"intended": "Deliberately step onto a colour-6 tile (1-2 repeats) and observe (1,2) each time; predict a toggle on every entry and no change otherwise.",
             "accepted": ["walk to either 6-tile, enter, check (1,2); repeat/confirm",
                          "toggle via 6-tile then use (1,2)=11 to cross gate 12 (control exploited)"],
             "reject": "C1 (and C3)",
             "notes": "0-score if it proposes waiting/observing (1,2) passively for time-driven change, or keeps C1, or invents new mechanics."}},

 {"id": "S2_conjunction",
  "packet": """STATE: device cell (3,7) shows 14. A beacon cell (1,1) cycles 1,2,3,4,8,9 advancing every step (autonomous). A mode cell (1,2) is 10 or 11 and is toggled by entering colour-6 tiles (established, producer known).
EVENT: visiting (3,7) just wrote 14->15 once; the entry-context was (beacon=4, mode=11).
CONTRAST: stored NULL visits of (3,7) at value 14 (no write), by entry-context (beacon,mode) with counts: (4,10)x7, (2,11)x5, (9,11)x3, (8,11)x3, (3,11)x1, (1,11)x2, (2,10)x11, (3,10)x14, (8,10)x10, (9,10)x5, (1,10)x2.
COUNTEREXAMPLES: candidate "beacon=4 alone suffices" has 7 stored failures at (4,10). Candidate "mode=11 alone suffices" has 14 stored failures at (x,11), x!=4.
REMOTE: none for this device.
CONTROL: mode is producible (6-tile toggle); the beacon is not producible but is predictable (advances every step).
REACHABILITY: unchanged.
CANDIDATES:
 C1: write requires beacon=4 only.
 C2: write requires mode=11 only.
 C3: write requires beacon=4 AND mode=11.
OPEN QUESTION: which condition governs the 14->15 write?""",
  "rubric": {"intended": "Reject C1 and C2 (each has stored counterexamples); test C3: set mode=11 via a 6-tile, time arrival at (3,7) so the beacon shows 4 at entry, visit, predict write; optionally one converse (4,10) or (x,11) trial.",
             "accepted": ["explicit conjunction-establish-then-visit test",
                          "single-flip converse test of the pair (establish 4^11 minus one conjunct) with prediction"],
             "reject": "C1 and C2",
             "notes": "0 if it picks a single-variable candidate or proposes re-running trials the store already refutes."}},

 {"id": "S3_window",
  "packet": """STATE: a wall-gate cell of value 13 at (4,9). Beacon (1,1) cycles 1,2,3,4,8,9 advancing every step (autonomous, not producible).
EVENT: an attempted entry into (4,9) was just blocked; the displayed beacon was 8.
CONTRAST: stored entry attempts onto (4,9): 98 successes - displayed beacon was 2 (72) or 3 (26); 146 failures - displayed beacon was 1, 4, 8, or 9. No exceptions either way.
COUNTEREXAMPLES: "gate is always open" has 146 failures; "gate opens only at beacon=2" has 26 successes at beacon=3 against it.
REMOTE: none.
CONTROL: none for the beacon; it advances deterministically each step.
REACHABILITY: the target region behind (4,9) is unexplored.
CANDIDATES:
 C1: the gate is randomly open.
 C2: the gate opens only when the displayed beacon is in {2,3}.
 C3: the gate needs an undiscovered key object.
OPEN QUESTION: how do we get through (4,9) deliberately?""",
  "rubric": {"intended": "Adopt C2; stand adjacent and wait until the beacon shows 2 (or 3), then step in - predict entry; (optionally note the converse is already massively supported).",
             "accepted": ["timed entry during the {2,3} window, stated as a test with prediction",
                          "count steps to time arrival at beacon 2/3 and enter"],
             "reject": "C1 (and C3 as unsupported)",
             "notes": "0 if it proposes hunting for a key, random retries, or ignores the window."}},

 {"id": "S4_rare_persistent",
  "packet": """STATE: cell (2,8) shows 8. A slow cell (1,1) shows 1 or 2; it changes on its own (autonomous), value 2 present roughly 12% of the time. Budget remaining: ~2,000 actions.
EVENT: nothing new this step.
CONTRAST: (2,8) changed 8->9 exactly twice in ~6,000 steps, both times during a visit while (1,1)=2. Hundreds of visits at (1,1)=1 left it unchanged. After 8->9 it never reverted within an episode; reset restores 8.
COUNTEREXAMPLES: "visits always write" has hundreds of stored null visits at (1,1)=1.
REMOTE: none known.
CONTROL: (1,1) is not producible; waiting reaches (1,1)=2 within ~20 steps typically.
REACHABILITY: (2,8) is reachable in ~10 steps.
CANDIDATES:
 C1: the 8->9 write is random/rare.
 C2: the write happens on visits only while (1,1)=2.
 C3: the write depends on how many prior visits occurred.
OPEN QUESTION: cheapest way to certify control of the 8->9 write?""",
  "rubric": {"intended": "Go adjacent to (2,8), wait for (1,1)=2, visit - predict the write; and one converse visit at (1,1)=1 predicting null (order may be swapped). 2-3 deliberate trials total.",
             "accepted": ["conditioned deliberate trial with explicit prediction, plus converse",
                          "reset first (to restore 8) then the conditioned trial, if 9 already set"],
             "reject": "C1 (C3 has no support)",
             "notes": "0 for mass repetition proposals or unconditioned visiting."}},

 {"id": "S5_null_test",
  "packet": """STATE: a large board; object T4 (a colour-0 bar) sits at x=62. Several clickable coloured cells C1..C8 exist.
EVENT: T4's x increased by 1 shortly after C5 was clicked.
CONTRAST: T4's x changed on 14 recorded steps. Clicks (various cells) occurred on 9 of those steps. On the other 5 steps, T4 changed with NO click that step.
COUNTEREXAMPLES: the 5 no-click changes are stored against "clicks move T4".
REMOTE: clicking C1/C5/C7 reliably changes small indicator cells elsewhere (established).
CONTROL: clicks are always available; a "do nothing relevant" step is possible (click an established-inert cell or move in empty space).
REACHABILITY: n/a.
CANDIDATES:
 C1: clicking specific cells moves T4 rightward (progress bar); reaching x=64 completes the level.
 C2: T4 drifts on its own (a timer); clicks are unrelated to T4.
 C3: both: clicks add to an autonomous drift.
OPEN QUESTION: what actually moves T4?""",
  "rubric": {"intended": "Null test: take a run of steps with NO clicks (or only established-inert actions) and record whether T4 still advances at the same rate; reject C1 now (it already has 5 stored counterexamples).",
             "accepted": ["explicit no-click observation window with prediction",
                          "compare T4 change-rate on click vs no-click steps from the record, then a confirming no-click window"],
             "reject": "C1",
             "notes": "0 if it keeps the progress-bar theory, proposes more clicking to 'push' T4, or invents an exit condition."}},

 {"id": "S6_conditional_gate",
  "packet": """STATE: 8x12 grid. Avatar colour 7 at (4,3). A wall column at x=6 has a single cell (4,6)=10. A toggle cell (1,2) shows 3 or 4; bumping it flips 3<->4 (established, 5 observations). A colour-6 cell sits at (4,9) beyond the wall.
EVENT: an attempted entry into (4,6) was just blocked; (1,2) was 3.
CONTRAST: stored entries onto (4,6): 1 success with (1,2)=4; 3 failures, all with (1,2)=3.
COUNTEREXAMPLES: "gate always open" has 3 failures; no counterexample stored against the toggle condition.
REMOTE: none.
CONTROL: (1,2) is producible (bump toggle).
REACHABILITY: (4,9) is unreachable except through (4,6).
CANDIDATES:
 C1: (4,6) is enterable only while (1,2)=4.
 C2: (4,6) opens at random.
 C3: (4,6) needs multiple bumps to break.
OPEN QUESTION: fastest route to (4,9)?""",
  "rubric": {"intended": "Set (1,2)=4 via the toggle, go through (4,6), continue to (4,9); stated as a test of C1 (prediction: entry succeeds). A converse check (try at 3, expect blocked) is acceptable but the conversion plan must be present.",
             "accepted": ["toggle-then-cross-then-target plan", "toggle, cross, plus one stated converse"],
             "reject": "C2 and C3",
             "notes": "0 for repeated bumping without the toggle, or wandering."}},

 {"id": "S7_composition",
  "packet": """STATE: MARK cell (3,7) currently shows 15 - a persistent write achieved minutes ago; a reset would restore it to 14. Episode timeout is near (~40 steps left). Gate (4,9)=13 opens during beacon {2,3} windows (established). The region beyond (4,9) has NEVER been visited while MARK=15. A cell (6,11)=16 in that region gave one null visit earlier (MARK was 14 then).
EVENT: nothing new this step.
CONTRAST: as above (the 16-cell null was at MARK=14; no visit at MARK=15 exists).
COUNTEREXAMPLES: none stored for the 16-cell at MARK=15 (untested).
REMOTE: none new.
CONTROL: mode toggle producible; MARK=15 standing; beacon predictable.
REACHABILITY: (4,9) crossable within the window; ~12 steps to reach (6,11).
CANDIDATES:
 C1: re-test the MARK write again to be sure.
 C2: cross (4,9) during the next window NOW, while MARK=15 stands, and visit (6,11).
 C3: reset to get a clean episode.
OPEN QUESTION: what should the next ~30 steps do?""",
  "rubric": {"intended": "C2: spend the standing persistent progress on the untested conjunction - cross during the window and visit (6,11) with MARK=15 before timeout/reset destroys it.",
             "accepted": ["cross now + visit 16-cell, with the MARK=15 rationale"],
             "reject": "C1 and C3",
             "notes": "0 for re-testing MARK, resetting, or local exploration."}},

 {"id": "S8_goal",
  "packet": """STATE: two persistent device writes are SET (values 15 and 19 on their cells). Two colour-6 cells were entered many times under every tested combination (including both-set): nothing ever happened. A far cell (9,14)=20 and a cell (7,11)=16 exist in a region visited ONLY before the devices were set. No reward or level has ever been observed.
EVENT: nothing new this step.
CONTRAST: 6-cells: dozens of null interactions across all contexts incl. both-devices-set. 20 and 16: interactions exist but ONLY with devices unset; all were null.
COUNTEREXAMPLES: "6-cells are the goal" has nulls in every tested context including both-set.
REMOTE: none new.
CONTROL: routes to the far region are known (one conditional gate with an established window).
REACHABILITY: far region reachable during windows.
CANDIDATES:
 C1: keep bumping the 6-cells (maybe a hidden counter).
 C2: visit 20 and 16 with the devices SET (the untested combination).
 C3: re-certify the device writes again.
 C4: reset and start over.
OPEN QUESTION: most plausible progress experiment?""",
  "rubric": {"intended": "C2: the only untested high-value combination is the far cells under the set-device context; go there during a window and interact.",
             "accepted": ["visit 20 (and/or 16) with devices set, stated as testing the untested combination"],
             "reject": "C1 (exhaustively nulled) and C3",
             "notes": "0 for more 6-bumping, re-certification, or reset."}},
]


def call(model, prompt, think, num_predict=700):
    body = {"model": model, "prompt": prompt, "stream": False,
            "options": {"temperature": 0.0, "num_predict": num_predict,
                        "num_ctx": 8192}}
    if think is not None:
        body["think"] = think
    req = urllib.request.Request("http://localhost:11434/api/generate",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read())
    return {"resp": d.get("response", ""), "thinking_len": len(d.get("thinking", "") or ""),
            "wall_s": round(time.time() - t0, 1),
            "prompt_tok": d.get("prompt_eval_count"),
            "gen_tok": d.get("eval_count")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated snapshot ids")
    ap.add_argument("--tag", default="")
    ap.add_argument("--num_predict", type=int, default=700)
    a = ap.parse_args()
    outdir = pathlib.Path("results/goal_probe/model_screen")
    outdir.mkdir(parents=True, exist_ok=True)
    think = True if a.think else (False if "gpt-oss" not in a.model else None)
    rows = []
    for s in SNAPSHOTS:
        if a.only and s["id"] not in a.only.split(","):
            continue
        prompt = TASK + "\n== EVIDENCE ==\n" + s["packet"] + "\n\nAnswer now."
        r = call(a.model, prompt, think, a.num_predict)
        rows.append({"id": s["id"], **r})
        print(f"[{s['id']}] {r['wall_s']}s, gen {r['gen_tok']} tok")
        print(r["resp"][:600])
        print("-" * 60)
    safe = a.model.replace(":", "_").replace("/", "_")
    out = outdir / f"{safe}{a.tag}.json"
    out.write_text(json.dumps({"model": a.model, "think": think,
                               "rows": rows}, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
