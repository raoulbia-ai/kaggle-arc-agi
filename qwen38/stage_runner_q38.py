"""Detached runner for step 3 (qwen38/PREREG.md: Duck + Qwen3.8-27B-FP8, reasoning_effort=medium). Resumable state machine.

WAIT_A -> ANALYSE_A -> (PROCEED) PUSH_SUB -> WAIT_SUB_SAVE -> SUBMIT -> WAIT_SCORES -> DONE
Terminal stops: STOPPED_A_ERROR, STOPPED_INVALID, STOPPED_HARM, STOPPED_SUB_SAVE_ERROR, STOPPED_SUB_BANNER.
Infrastructure diagnosis/fixes are NOT automated: any kernel error preserves the log and stops for a human.
Nothing here changes the treatment, analysis, thresholds or notebooks; notebook hashes are verified before push.
usage: stage_runner.py [--once]
"""
import hashlib, json, re, subprocess, sys, time, datetime
from pathlib import Path

G = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/qwen38")
K = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/kaggle-runs/qwen38_kaggle")
JOURNAL = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/docs/journal.md")
STATE = G / "overnight_status.json"
COMP = "arc-prize-2026-arc-agi-3"
KA = "raoulbiagioni/taaf-duck-step3-qwen38"
KSUB = "raoulbiagioni/taaf-duck-step3-qwen38-submit"
DUCK_SUB = 56188449
DUCK_FLOOR = {"ref": "56188449", "status": "COMPLETE", "score": 1.0}  # scored 2026-09-13, frozen input
PATTERN = r"(benchmark\.json|summary\.txt|taaf-.*\.log|_p[0-9]+\.txt|submission\.parquet)$"
POLL = 300
SUB_DESC = ("Step 3 Stage B (pre-registered): Tufa Labs' openly shared Duck harness, UNMODIFIED except model swapped to "
            "Qwen3.8-27B-FP8 with reasoning_effort=medium; images on, same parsers, no shims. Credit: Tufa Labs. "
            "Compared against faithful-Duck floor 56188449 (1.0); bar H_qwen38 - H_duck >= 0.62.")
BAR_B = 0.62


def now(): return datetime.datetime.now().isoformat(timespec="seconds")
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load():
    if STATE.exists(): return json.loads(STATE.read_text())
    return {"stage": "WAIT_A", "events": [], "started": now()}


def save(s): s["updated"] = now(); STATE.write_text(json.dumps(s, indent=1))


def event(s, msg):
    s["events"].append(f"{now()} {msg}"); save(s); print(f"{now()} {msg}", flush=True)


def journal(title, body):
    with open(JOURNAL, "a") as f: f.write(f"\n## {datetime.date.today()} — {title}\n\n{body.strip()}\n")


def kg(*args, timeout=900):
    for attempt in range(3):
        try:
            r = subprocess.run(["uvx", "--from", "kaggle", "kaggle", *args], capture_output=True, text=True, timeout=timeout,
                               cwd="/home/raoulbia/projects-misc/kaggle-arc-agi")
            out = (r.stdout or "") + (r.stderr or "")
            if "429" in out or "503" in out or "Connection" in out:
                time.sleep(60); continue
            return r.returncode, out
        except subprocess.TimeoutExpired:
            time.sleep(30)
    return 1, "kaggle CLI failed after retries"


def kstatus(ref):
    _, out = kg("kernels", "status", ref, timeout=180)
    m = re.search(r"KernelWorkerStatus\.([A-Z_]+)", out)
    return m.group(1) if m else None


def submission_row(ref=None, desc_prefix=None):
    _, out = kg("competitions", "submissions", "-c", COMP, timeout=180)
    for line in out.splitlines():
        if (ref and line.startswith(f"{ref} ")) or (desc_prefix and desc_prefix in line):
            m = re.search(r"SubmissionStatus\.([A-Z]+)\s+([0-9.]+)?", line)
            rid = line.split()[0]
            return {"ref": rid, "status": m.group(1) if m else None, "score": float(m.group(2)) if m and m.group(2) else None}
    return None


def pull(ref, dest):
    dest.mkdir(parents=True, exist_ok=True)
    rc, out = kg("kernels", "output", ref, "-p", str(dest), "--file-pattern", PATTERN, timeout=3600)
    return rc, out[-400:]


def step(s):
    st = s["stage"]
    s.setdefault("duck_floor", DUCK_FLOOR)
    s["heartbeat"] = now(); save(s)
    duck = s.get("duck_floor")
    if not duck or duck.get("status") != "COMPLETE":
        row = submission_row(ref=DUCK_SUB)
        if row and row != duck:
            s["duck_floor"] = row; event(s, f"duck floor submission {DUCK_SUB}: {row}")
            if row["status"] == "COMPLETE":
                journal(f"Faithful-Duck floor 56188449 scored: {row['score']}",
                        f"Hidden-leaderboard score for the unmodified Tufa Duck notebook: **{row['score']}** "
                        f"(our previous best submission 0.10). Recorded automatically by qwen38/stage_runner_q38.py.")

    if st == "WAIT_A":
        k = kstatus(KA)
        if k != s.get("a_status"): s["a_status"] = k; event(s, f"Stage A kernel status {k}")
        if k == "COMPLETE": s["stage"] = "ANALYSE_A"; save(s)
        elif k in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"):
            rc, tail = pull(KA, K / "eval" / "stageA_error")
            s["stage"] = "STOPPED_A_ERROR"; event(s, f"Stage A kernel {k}; log pulled (rc={rc}); stopping for human diagnosis")
            journal("Stage A v2 kernel ERROR (runner stopped for diagnosis)",
                    f"Kernel {KA} ended {k}. Log pulled to qwen38_kaggle/eval/stageA_error. No automated fix attempted.")
    elif st == "ANALYSE_A":
        out_dir = K / "eval" / "stageA_output"
        rc, tail = pull(KA, out_dir)
        event(s, f"Stage A outputs pulled (rc={rc})")
        assert sha(G / "analyze_step3.py") == json.loads((G / "freeze.json").read_text())["sha256"]["analyze_step3.py"], "analysis script hash changed"
        res_path = out_dir.parent / "stageA_result.json"
        r = subprocess.run([sys.executable, str(G / "analyze_step3.py"), str(out_dir), "--json", str(res_path)],
                           capture_output=True, text=True, timeout=7200)
        (out_dir.parent / "stageA_analysis.txt").write_text(r.stdout + r.stderr)
        res = json.loads(res_path.read_text()); v = res["verdict"]; s["stage_a"] = {k: res.get(k) for k in
            ("verdict", "S", "p_improve", "p_harm", "logo_min_S", "T_bundle", "C_bundle", "levels_per_pass_delta", "validity_gates")}
        s["stage_a"]["diagnostics_T"] = res.get("diagnostics_T"); save(s)
        journal(f"Stage A VERDICT (mechanical, frozen analysis): {v}", "```\n" + r.stdout.strip() + "\n```\n"
                "Full result: qwen38_kaggle/eval/stageA_result.json. Written automatically by qwen38/stage_runner_q38.py.")
        event(s, f"Stage A verdict {v}")
        s["stage"] = {"PROCEED": "PUSH_SUB", "HARM": "STOPPED_HARM"}.get(v, "STOPPED_INVALID"); save(s)
    elif st == "PUSH_SUB":
        want = json.loads((G / "freeze.json").read_text())["sha256"]["taaf-duck-step3-qwen38-submit.ipynb"]
        have = sha(K / "submit" / "taaf-duck-step3-qwen38-submit.ipynb")
        assert want == have, f"submit notebook hash mismatch {have} vs frozen {want}"
        rc, out = kg("kernels", "push", "-p", str(K / "submit"), timeout=600)
        m = re.search(r"Kernel version (\d+) successfully pushed", out)
        if not m: event(s, f"submit push failed rc={rc}: {out[-300:]} (will retry)"); return
        s["sub_version"] = int(m.group(1)); s["stage"] = "WAIT_SUB_SAVE"; event(s, f"Stage B notebook pushed v{s['sub_version']} (hash verified)")
    elif st == "WAIT_SUB_SAVE":
        k = kstatus(KSUB)
        if k != s.get("sub_status"): s["sub_status"] = k; event(s, f"Stage B save-run status {k}")
        if k == "COMPLETE":
            d = K / "submit" / "saverun_output"; pull(KSUB, d)
            logs = list(d.glob("taaf-*.log")); txt = logs[0].read_text(errors="replace") if logs else ""
            if "STEP3 QWEN38 ACTIVE: True" in txt and "STEP3 MULTIMODAL: True" in txt:
                s["stage"] = "SUBMIT"; event(s, "Stage B save-run COMPLETE with both STEP2 banners")
            else:
                s["stage"] = "STOPPED_SUB_BANNER"; event(s, "Stage B save-run COMPLETE but banners missing; not submitting")
        elif k in ("ERROR", "CANCEL_ACKNOWLEDGED"):
            pull(KSUB, K / "submit" / "saverun_error"); s["stage"] = "STOPPED_SUB_SAVE_ERROR"
            event(s, f"Stage B save-run {k}; log pulled; stopping for human diagnosis")
    elif st == "SUBMIT":
        existing = submission_row(desc_prefix="Step 3 Stage B")
        if existing:
            s["sub"] = existing; s["stage"] = "WAIT_SCORES"; event(s, f"Stage B submission present: {existing}"); return
        rc, out = kg("competitions", "submit", "-c", COMP, "-k", KSUB, "-v", str(s["sub_version"]), "-f", "submission.parquet", "-m", SUB_DESC, timeout=600)
        time.sleep(20)
        row = submission_row(desc_prefix="Step 3 Stage B")
        if row:
            s["sub"] = row; s["stage"] = "WAIT_SCORES"; event(s, f"Stage B SUBMITTED: {row}")
            journal("Stage B SUBMITTED (automatic, per PREREG)", f"Submission ref {row['ref']} from {KSUB} v{s['sub_version']}; status {row['status']}.")
        else:
            event(s, f"submit not accepted yet (likely daily limit): {out[-200:]}; retry in 1h"); s["retry_after"] = time.time() + 3600; save(s)
    elif st == "WAIT_SCORES":
        row = submission_row(ref=s["sub"]["ref"])
        if row and row != s.get("sub"): s["sub"] = row; event(s, f"Stage B submission: {row}")
        duck = s.get("duck_floor") or {}
        if row and row["status"] == "COMPLETE" and duck.get("status") == "COMPLETE":
            d = row["score"] - duck["score"]; v = "CONFIRMED" if d >= BAR_B else "NOT CONFIRMED"
            s["stage_b"] = {"H_qwen38": row["score"], "H_duck": duck["score"], "diff": d, "verdict": v}; s["stage"] = "DONE"
            event(s, f"Stage B verdict {v}: {row['score']} vs {duck['score']} (diff {d:+.3f}, bar {BAR_B})")
            journal(f"Stage B VERDICT: {v}", f"Hidden leaderboard: gpt-oss {row['score']} vs faithful Duck {duck['score']} "
                    f"(diff {d:+.3f}; pre-registered bar {BAR_B}). " + ("" if v == "CONFIRMED" else
                    ("Better leaderboard floor, not a demonstrated improvement." if d > 0 else "")))
        elif row and row["status"] == "ERROR":
            s["stage"] = "STOPPED_SUB_ERROR"; event(s, "Stage B submission ERROR on Kaggle; stopping")


def main():
    once = "--once" in sys.argv
    s = load()
    while True:
        if s["stage"] == "DONE" or s["stage"].startswith("STOPPED"):
            (G / "RUNNER_FINISHED").write_text(s["stage"] + "\n"); print("finished:", s["stage"]); return
        if time.time() >= s.get("retry_after", 0):
            try:
                step(s)
            except Exception as exc:  # noqa: BLE001
                s.setdefault("errors", []).append(f"{now()} {s['stage']}: {exc!r}")[-20:] if False else s.setdefault("errors", []).append(f"{now()} {s['stage']}: {exc!r}")
                save(s); print("step error:", repr(exc), flush=True)
                if len(s["errors"]) > 30: s["stage"] = "STOPPED_RUNNER_ERRORS"; save(s)
        if once: save(s); return
        time.sleep(POLL)


if __name__ == "__main__":
    main()
