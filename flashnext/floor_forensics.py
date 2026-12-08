"""Automatic failure inventory for the new floor (Duck + Flash-Next), run when its save-run outputs land.
Purpose: give the ORIGINAL-work layer an evidence-based target. Reports only; changes nothing.
Metrics per game: levels, score, actions, actions/level vs baseline, request errors + read-timeout dead time,
text-only stops (finish=stop, no tool call), repeated identical actions on an unchanged board (no-op repeats),
level-transition turns, tokens. Writes flashnext/forensics.json + a journal entry."""
import datetime, json, re, statistics as st, sys, time
from collections import Counter
from pathlib import Path

G = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/flashnext")
OUT = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/kaggle-runs/flashnext_kaggle/saverun_output")
JOURNAL = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/docs/journal.md")


def wait():
    while True:
        try:
            s = json.loads((G / "status.json").read_text())
            if s.get("stage") in ("SUBMIT", "WAIT_SCORE", "DONE", "STOPPED_INVALID") and (OUT / "benchmark.json").exists():
                return s
            if s.get("stage", "").startswith("STOPPED_SAVE"):
                print("save-run errored; no forensics", flush=True); sys.exit(0)
        except Exception:
            pass
        time.sleep(120)


def main():
    s = wait()
    b = json.load(open(OUT / "benchmark.json")); rows = []
    for gr in b["game_runs"]:
        gid = gr["game_id"]; g4 = gid.split("-")[0]
        tx = OUT / "transcripts" / f"{gid}_p0.txt"
        t = tx.read_text(errors="replace") if tx.exists() else ""
        metas = re.findall(r"\[MODEL RESPONSE META\]\n(.*?)(?=\n\[[A-Z])", t, flags=re.S)
        stop0 = sum(1 for m in metas if "finish_reason: stop" in m and re.search(r"tool_call_count: 0", m))
        req = t.count("request_error"); tos = [float(x) for x in re.findall(r"read timeout=([0-9.]+)", t)]
        # no-op repeats: identical action() call text with 'board_changed: false' result, back to back
        results = re.findall(r"\[TOOL CALL: python\]\n(.*?)\[TOOL RESULT: python\]\n(.*?)(?=\n\[)", t, flags=re.S)
        noop = 0; prev = None
        for call, res in results:
            if "action(" in call and "board_changed: false" in res:
                sig = re.sub(r"\s+", " ", call.strip())[:200]
                if sig == prev: noop += 1
                prev = sig
            else:
                prev = None
        apl = gr.get("actions_per_level") or []; base = gr.get("base_actions_per_level") or []
        lv = int(gr.get("levels_completed") or 0)
        eff = [round(a / bl, 2) for a, bl in zip(apl[:lv], base[:lv]) if bl] if lv else []
        rows.append({"game": g4, "levels": lv, "of": gr.get("number_of_levels"), "score": round(float(gr.get("final_score") or 0), 2),
                     "carried_model_turns": len(re.findall(r"Working world model carried from earlier turns", t)), "assistant_content_msgs": len(re.findall(r"^\[ASSISTANT\]", t, re.M)),
                     "actions": sum(apl), "actions_over_baseline_per_completed_level": eff,
                     "responses": len(metas), "text_only_stops": stop0, "request_errors": req, "timeout_dead_s": round(sum(tos)),
                     "noop_repeats": noop, "tokens": int((re.search(r"tokens=(\d+)", gr.get("solver_note") or "") or [0, 0])[1] or 0)})
    rows.sort(key=lambda r: -r["score"])
    tot = {"bundle": round(st.mean(r["score"] for r in rows), 3), "levels": sum(r["levels"] for r in rows),
           "games_with_a_level": sum(1 for r in rows if r["levels"]), "req_err_per_run": round(st.mean(r["request_errors"] for r in rows), 2),
           "dead_s_per_run": round(st.mean(r["timeout_dead_s"] for r in rows)), "text_only_rate": round(sum(r["text_only_stops"] for r in rows) / max(1, sum(r["responses"] for r in rows)), 3),
           "noop_repeats_total": sum(r["noop_repeats"] for r in rows), "tokens_per_run": round(st.mean(r["tokens"] for r in rows)),
           "runs_with_any_carried_model": sum(1 for r in rows if r["carried_model_turns"] > 0), "runs_with_zero_assistant_content": sum(1 for r in rows if r["assistant_content_msgs"] == 0)}
    res = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "totals": tot, "per_game": rows}
    (G / "forensics.json").write_text(json.dumps(res, indent=1))
    lines = ["| game | lv | score | actions | act/base per lv | text-only | req_err | dead s | noop rep |", "|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['game']} | {r['levels']}/{r['of']} | {r['score']} | {r['actions']} | {r['actions_over_baseline_per_completed_level']} | {r['text_only_stops']} | {r['request_errors']} | {r['timeout_dead_s']} | {r['noop_repeats']} |")
    with open(JOURNAL, "a") as f:
        f.write(f"\n## {datetime.date.today()} — Floor (Duck + Flash-Next) failure inventory, automatic\n\nTotals: {json.dumps(tot)}\n\n" + "\n".join(lines) +
                "\n\nWritten by flashnext/floor_forensics.py for the original-work layer: where the new floor loses is the target.\n")
    print("forensics written", tot, flush=True)


if __name__ == "__main__":
    main()
