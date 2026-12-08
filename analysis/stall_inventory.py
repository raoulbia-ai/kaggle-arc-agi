"""Stall inventory v2 — built on the harness's own per-turn USER PROMPT record (complete for every turn), not on
tool-result blocks (which the model's own prints replace in most turns).
Per turn: actions executed in the previous sequence, their names, event (level_up | same | game_over | run_complete |
no_action | first), step, level, valid actions; board-change flag paired from the harness summary sentence between
consecutive prompts. Timing from benchmark.json history (per-action wall-clock, benchmark-relative -> first action).
Stall window = after the last level_up turn (whole run if none). Reusable on any TAAF output dir (every 2x2 cell).
usage: stall_inventory.py OUT_DIR [OUT_DIR ...] --json PATH
"""
import json, re, statistics as st, sys
from collections import Counter
from pathlib import Path

PROMPT = re.compile(r"\[USER PROMPT\]\n(.*?)(?=\n\[[A-Z])", re.S)


def parse_turns(t):
    turns = []; spans = [(m.start(), m.end(), m.group(1)) for m in PROMPT.finditer(t)]
    for i, (a, b, body) in enumerate(spans):
        head = body.split("\n", 1)[0]
        m = re.match(r"The code executed (\d+) actions? in the previous sequence\.", head)
        n = int(m.group(1)) if m else 0
        ev = ("first" if head.startswith("No previous sequence has been executed") else
              "no_action" if head.startswith("No previous action sequence was captured") else
              "level_up" if "You have progressed to a new level!" in body else
              "game_over" if "The game is over." in body else
              "run_complete" if "You have completed the run!" in body else "same")
        ex = re.search(r"^Executed actions: (.*?)\.$", body, re.M)
        names = tuple(x.strip() for x in ex.group(1).split(", ")) if ex and ex.group(1) != "none" else ()
        sm = re.search(r"Current state: step (\d+), level (\d+)", body)
        va = re.search(r"Valid actions right now: (.*?)\.", body)
        valid = tuple(x.strip() for x in va.group(1).split(",")) if va else ()
        between = t[spans[i-1][1]:a] if i else ""
        changed = None
        for mm in re.finditer(r"produced a board change|did not show a confirmed board change", between):
            changed = mm.group(0).startswith("produced")
        errs = between.count("request_error:")
        turns.append({"i": i, "n": n, "names": names, "event": ev, "step": int(sm.group(1)) if sm else None,
                      "level": int(sm.group(2)) if sm else None, "valid": valid, "changed": changed, "errs": errs})
    return turns


def run_rows(out_dir):
    out_dir = Path(out_dir); b = json.load(open(out_dir / "benchmark.json")); rows = []
    for gr in b["game_runs"]:
        k = int(re.search(r"_p(\d+)\.html$", gr["solver_analysis_html"]).group(1))
        tx = out_dir / "transcripts" / f"{gr['game_id']}_p{k}.txt"
        if not tx.exists():
            continue
        turns = parse_turns(tx.read_text(errors="replace"))
        # v3: derive per-turn facts from the STATE line, which is fresh every turn (the "executed N actions" line
        # describes the last executed sequence and persists across inspection-only turns).
        first = next((x for x in turns if x["step"] is not None), None)
        maxlv = (first["level"] or 0) if first else 0; prev_step = (first["step"] or 0) if first else 0
        for x in turns:
            step = x["step"] if x["step"] is not None else prev_step
            x["delta"] = max(0, step - prev_step); prev_step = step
            fresh = x["delta"] > 0
            lvl = x["level"] or 0
            if lvl > maxlv:
                x["event"] = "level_up"; maxlv = lvl
            elif x["event"] == "level_up":
                x["event"] = "same"           # a re-reported or post-reset level change, not a new level
            if x["event"] == "game_over" and not fresh:
                x["event"] = "same"           # repeated description of an earlier death
            if x["event"] not in ("first",) and not fresh:
                x["no_action"] = True
            else:
                x["no_action"] = False
        wc = [float(e["wallclock_seconds"]) for e in gr["history"]]; t0 = wc[0] if wc else 0.0
        tstep = lambda s: (wc[min(max(s, 1), len(wc)) - 1] - t0) if wc and s else 0.0
        ups = [x for x in turns if x["event"] == "level_up"]; lv = len(ups)
        start = ups[-1]["i"] + 1 if ups else 0
        win = turns[start:]
        acting = [x for x in win if x["delta"] > 0]
        noop = [x for x in acting if x["changed"] is False]
        exact = near = 0
        for j, x in enumerate(acting):
            if x["changed"] is not False or not x["names"]:
                continue
            if j >= 1 and acting[j-1]["names"] == x["names"] and acting[j-1]["changed"] is False:
                exact += 1
            elif any(acting[m]["names"] == x["names"] for m in range(max(0, j-3), j)):
                near += 1
        deaths = sum(1 for x in win if x["event"] == "game_over")
        noact = sum(1 for x in win if x["no_action"])
        t_start = tstep(ups[-1]["step"]) if ups else 0.0; t_end = (wc[-1] - t0) if wc else 0.0
        names = Counter(nm.split("(")[0] for x in acting for nm in x["names"])
        valid = set(v.split("(")[0] for x in win for v in x["valid"])
        kb_valid = {v for v in valid if v != "MOUSE"}; kb_tried = {n for n in names if n != "MOUSE"}
        cells = Counter(nm for x in acting for nm in x["names"] if nm.startswith("MOUSE"))
        txt = tx.read_text(errors="replace")
        carried = len(re.findall(r"Working world model carried from earlier turns", txt)); asst = len(re.findall(r"^\[ASSISTANT\]", txt, re.M))
        rows.append({"game": gr["game_id"][:4], "pass": k, "levels": lv, "of": gr["number_of_levels"], "score": round(float(gr["final_score"] or 0), 2),
                     "carried_model_turns": carried, "assistant_content_msgs": asst,
                     "levels_benchmark": int(gr["levels_completed"] or 0), "turns": len(turns), "stall_s": round(t_end - t_start), "stall_frac": round((t_end - t_start) / max(t_end, 1), 2),
                     "w_turns": len(win), "w_no_action_turns": noact, "w_actions": sum(x["delta"] for x in win), "w_acting_turns": len(acting),
                     "actions_total": sum(x["delta"] for x in turns), "actions_benchmark": len(gr["history"]),
                     "w_noop_turns": len(noop), "w_exact_repeat_noops": exact, "w_near_repeat_noops": near, "w_deaths": deaths,
                     "w_request_errors": sum(x["errs"] for x in win), "kb_untried": sorted(kb_valid - kb_tried), "kb_valid": sorted(kb_valid),
                     "mouse_clicks": sum(cells.values()), "mouse_distinct_cells": len(cells),
                     "mouse_top_cell_share": round(max(cells.values()) / sum(cells.values()), 2) if cells else None})
    return rows


def agg(rs, label):
    if not rs: return {"group": label, "runs": 0}
    f = lambda k: sum(r[k] for r in rs); tops = [r["mouse_top_cell_share"] for r in rs if r["mouse_top_cell_share"] is not None]
    return {"group": label, "runs": len(rs), "stall_s_mean": round(st.mean(r["stall_s"] for r in rs)), "stall_frac_mean": round(st.mean(r["stall_frac"] for r in rs), 2),
            "w_turns": f("w_turns"), "w_no_action_turns": f("w_no_action_turns"), "no_action_share": round(f("w_no_action_turns") / max(1, f("w_turns")), 2),
            "w_acting_turns": f("w_acting_turns"), "w_noop_turns": f("w_noop_turns"), "noop_share_of_acting": round(f("w_noop_turns") / max(1, f("w_acting_turns")), 2),
            "exact_repeat_noops": f("w_exact_repeat_noops"), "near_repeat_noops": f("w_near_repeat_noops"), "deaths": f("w_deaths"),
            "request_errors": f("w_request_errors"), "runs_with_untried_kb_action": sum(1 for r in rs if r["kb_untried"]), "kb_runs": sum(1 for r in rs if r["kb_valid"]),
            "mouse_runs": len(tops), "mouse_top_cell_share_mean": round(st.mean(tops), 2) if tops else None,
            "runs_with_any_carried_model": sum(1 for r in rs if r["carried_model_turns"] > 0), "runs_with_zero_assistant_content": sum(1 for r in rs if r["assistant_content_msgs"] == 0)}


def main():
    args = sys.argv[1:]; outp = args[args.index("--json") + 1] if "--json" in args else None
    dirs = [a for a in args if a not in ("--json", outp)]
    rows = [r for d in dirs for r in run_rows(d)]
    summ = [agg(rows, "all"), agg([r for r in rows if r["levels"] == 0], "zero-level runs"), agg([r for r in rows if r["levels"] > 0], "successful runs (window = after last level)")]
    for s in summ: print(json.dumps(s))
    print(f"cross-check vs benchmark: successful runs {sum(1 for r in rows if r['levels']>0)} (bench {sum(1 for r in rows if r['levels_benchmark']>0)}) | levels {sum(r['levels'] for r in rows)} (bench {sum(r['levels_benchmark'] for r in rows)}) | actions {sum(r['actions_total'] for r in rows)} (bench {sum(r['actions_benchmark'] for r in rows)}); runs with action mismatch: {sum(1 for r in rows if r['actions_total']!=r['actions_benchmark'])}")
    print("NOTE: board-change flags are not rendered into transcripts; noop/exact-repeat/near-repeat columns are UNAVAILABLE at turn level (shown as 0).")
    byg = {}
    for r in rows: byg.setdefault(r["game"], []).append(r)
    print("\n| game | levels/pass | stall frac | no-action turns | noop share | exact rep | near rep | deaths | kb untried | top-cell |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|---:|")
    for g, rs in sorted(byg.items(), key=lambda kv: -st.mean(r["score"] for r in kv[1])):
        A = max(1, sum(r["w_acting_turns"] for r in rs)); Tn = max(1, sum(r["w_turns"] for r in rs)); tops = [r["mouse_top_cell_share"] for r in rs if r["mouse_top_cell_share"] is not None]
        print(f"| {g} | {[r['levels'] for r in rs]} | {st.mean(r['stall_frac'] for r in rs):.2f} | {sum(r['w_no_action_turns'] for r in rs)}/{Tn} | {sum(r['w_noop_turns'] for r in rs)/A:.2f} | {sum(r['w_exact_repeat_noops'] for r in rs)} | {sum(r['w_near_repeat_noops'] for r in rs)} | {sum(r['w_deaths'] for r in rs)} | {sorted(set(a for r in rs for a in r['kb_untried']))} | {round(st.mean(tops),2) if tops else '-'} |")
    if outp: Path(outp).write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
