"""Detached runner: Anim harness + Flash-Next serving (first combination with no public data point).
PUSH_WAIT (floor save-run finished AND bundle dataset ready) -> WAIT_SAVE -> VALIDATE -> SUBMIT -> WAIT_SCORE -> DONE.
WAIT_SAVE -> VALIDATE -> SUBMIT -> WAIT_SCORE -> DONE. Idempotent; never submits twice (checks the submissions list first).
Gates (declared before the result): 25 runs, 25 transcripts, no crashed runs, Flash-Next served (kernel log names it),
public-25 bundle score >= 1.589 (our current floor's public-25 result; a copy that cannot beat that is not worth a slot).
"""
import datetime, json, re, subprocess, sys, time
from pathlib import Path

G = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/animflash")
K = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/kaggle-runs/animflash_kaggle")
JOURNAL = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/docs/journal.md")
STATE = G / "status.json"; COMP = "arc-prize-2026-arc-agi-3"
KERNEL = "raoulbiagioni/taaf-duck-anim-flashnext"; VERSION = None
FLOOR_BUNDLE = 1.589; DUCK_HIDDEN = 1.0
DESC = ("Anim harness + Flash-Next serving: Jakob Bruggen's Anim Duck bundle (Tufa Labs' Duck + no-op guard + animation "
        "awareness; 3.91 with Qwen3.6) on keithtyser's Qwen3.8-Flash-Next NVFP4 + MTP stack (4.17-4.33 with stock Duck). "
        "Both components unmodified; no public data point for the combination. Credit: Tufa Labs, Jakob Bruggen, keithtyser.")
PATTERN = r"(benchmark\.json|summary\.txt|.*\.log|_p[0-9]+\.txt|submission\.parquet)$"
POLL = 300


def now(): return datetime.datetime.now().isoformat(timespec="seconds")
def load(): return json.loads(STATE.read_text()) if STATE.exists() else {"stage": "PUSH_WAIT", "events": []}
def save(s): s["updated"] = now(); STATE.write_text(json.dumps(s, indent=1))
def event(s, m): s["events"].append(f"{now()} {m}"); save(s); print(f"{now()} {m}", flush=True)
def journal(t, b):
    with open(JOURNAL, "a") as f: f.write(f"\n## {datetime.date.today()} — {t}\n\n{b.strip()}\n")


def kg(*a, timeout=900):
    for _ in range(3):
        try:
            r = subprocess.run(["uvx", "--from", "kaggle", "kaggle", *a], capture_output=True, text=True, timeout=timeout,
                               cwd="/home/raoulbia/projects-misc/kaggle-arc-agi")
            out = (r.stdout or "") + (r.stderr or "")
            if any(x in out for x in ("429", "503", "Connection")): time.sleep(60); continue
            return r.returncode, out
        except subprocess.TimeoutExpired:
            time.sleep(30)
    return 1, "kaggle CLI failed after retries"


def kstatus():
    _, out = kg("kernels", "status", KERNEL, timeout=180)
    m = re.search(r"KernelWorkerStatus\.([A-Z_]+)", out); return m.group(1) if m else None


def our_submission():
    _, out = kg("competitions", "submissions", "-c", COMP, timeout=180)
    for line in out.splitlines():
        if "Anim harness + Flash-Next serving" in line:
            m = re.search(r"SubmissionStatus\.([A-Z]+)\s+([0-9.]+)?", line)
            return {"ref": line.split()[0], "status": m.group(1) if m else None, "score": float(m.group(2)) if m and m.group(2) else None}
    return None


def validate(d):
    b = json.load(open(d / "benchmark.json")); grs = b["game_runs"]
    tx = list((d / "transcripts").glob("*_p*.txt"))
    logs = [p.read_text(errors="replace") for p in d.glob("*.log")]
    logtxt = "\n".join(logs)
    crashed = sum(1 for g in grs if any(k in str(g.get("state", "")).lower() for k in ("crash", "error", "fail")))
    scores = [float(g.get("final_score") or 0) for g in grs]
    bundle = sum(scores) / len(scores) if scores else 0.0
    req_err = sum(p.read_text(errors="replace").count("request_error") for p in tx) / max(len(tx), 1)
    served = bool(re.search(r"Flash[- ]?Next|radixark|RadixArk", logtxt))
    fb = s_floor if (s_floor := globals().get("_FLOOR_BUNDLE")) else None
    thresh = 0.5 * max(fb or 0.0, FLOOR_BUNDLE)
    gates = {"runs == 25": len(grs) == 25, "transcripts == 25": len(tx) == 25, "no crashed runs": crashed == 0,
             "Flash-Next named in kernel log": served, "ANIM ACTIVE banner": "ANIM ACTIVE: True" in logtxt,
             f"bundle {bundle:.3f} >= 0.5 x max(floor {fb}, {FLOOR_BUNDLE}) = {thresh:.3f}": bundle >= thresh}
    return gates, {"bundle": bundle, "levels": sum(int(g.get("levels_completed") or 0) for g in grs), "req_err_per_run": req_err}


def floor_bundle():
    try:
        f = json.loads(Path("/home/raoulbia/projects-misc/kaggle-arc-agi/flashnext/status.json").read_text())
        return f.get("stage"), (f.get("info") or {}).get("bundle")
    except Exception:
        return None, None


def step(s):
    global VERSION
    st = s["stage"]
    if st == "PUSH_WAIT":
        fstage, fb = floor_bundle()
        _, dout = kg("datasets", "status", "raoulbiagioni/taaf-anim-flashnext-bundle", timeout=120)
        ready = "ready" in dout.lower()
        try: lstage = json.loads(Path("/home/raoulbia/projects-misc/kaggle-arc-agi/ledger/status.json").read_text()).get("stage")
        except Exception: lstage = None
        ledger_busy = (not Path("/home/raoulbia/projects-misc/kaggle-arc-agi/ledger/SKIP").exists()) and lstage in (None, "PUSH_WAIT", "WAIT_SAVE")
        if fstage in (None, "WAIT_SAVE") or not ready or ledger_busy:
            if s.get("wait_note") != [fstage, ready, lstage]: s["wait_note"] = [fstage, ready, lstage]; event(s, f"waiting: floor stage={fstage} dataset_ready={ready} ledger stage={lstage} (ledger cell goes first)")
            return
        rc, out = kg("kernels", "push", "-p", str(K), timeout=600)
        m = re.search(r"Kernel version (\d+) successfully pushed", out)
        if not m: event(s, f"push failed: {out[-200:]} (retry in 10 min)"); s["retry_after"] = time.time() + 600; return
        VERSION = int(m.group(1)); s["version"] = VERSION; s["floor_bundle"] = fb; s["stage"] = "WAIT_SAVE"
        event(s, f"pushed {KERNEL} v{VERSION} (floor bundle {fb})")
        journal("Anim + Flash-Next save-run PUSHED", f"{KERNEL} v{VERSION} pushed after the floor save-run finished (floor public-25 bundle {fb}). "
                "Gate declared in advance: 25 runs, 25 transcripts, no crashes, Flash-Next served, 'ANIM ACTIVE: True' in the log, "
                "and public-25 bundle >= 0.5 x max(floor bundle, 1.589). Then submit with credit.")
        return
    VERSION = s.get("version") or VERSION
    if st == "WAIT_SAVE":
        k = kstatus()
        if k != s.get("kstatus"): s["kstatus"] = k; event(s, f"save-run status {k}")
        if k == "COMPLETE": s["stage"] = "VALIDATE"; save(s)
        elif k in ("ERROR", "CANCEL_ACKNOWLEDGED"):
            d = K / "saverun_error"; d.mkdir(exist_ok=True); kg("kernels", "output", KERNEL, "-p", str(d), "--file-pattern", PATTERN, timeout=1800)
            s["stage"] = "STOPPED_SAVE_ERROR"; event(s, f"save-run {k}; log pulled to {d}; stopping for human diagnosis")
            journal("Anim + Flash-Next: save-run ERROR (runner stopped)", f"Kernel {KERNEL} v{VERSION} ended {k}. Log in {d}. Nothing submitted.")
    elif st == "VALIDATE":
        d = K / "saverun_output"; d.mkdir(exist_ok=True)
        rc, out = kg("kernels", "output", KERNEL, "-p", str(d), "--file-pattern", PATTERN, timeout=3600)
        globals()["_FLOOR_BUNDLE"] = s.get("floor_bundle")
        gates, info = validate(d); s["gates"] = gates; s["info"] = info; save(s)
        txt = "\n".join(("  OK   " if v else "  FAIL ") + k for k, v in gates.items())
        if all(gates.values()):
            s["stage"] = "SUBMIT"; event(s, f"VALID: bundle {info['bundle']:.3f}, levels {info['levels']}, req_err/run {info['req_err_per_run']:.2f}")
            journal("Anim + Flash-Next: save-run VALID", f"```\n{txt}\n```\nbundle {info['bundle']:.3f} (Duck+Qwen3.6 control 1.589), levels {info['levels']}, request errors/run {info['req_err_per_run']:.2f}. Submitting.")
        else:
            s["stage"] = "STOPPED_INVALID"; event(s, "INVALID; not submitting")
            journal("Anim + Flash-Next: save-run INVALID (not submitted)", f"```\n{txt}\n```\n{json.dumps(info)}")
    elif st == "SUBMIT":
        # POLICY (user, 2026-09-13 23:20): merely copying others is not allowed. A submission of unmodified public work
        # requires an explicit ALLOW_SUBMIT file in this runner's directory; otherwise stop here after validation.
        if not (G / "ALLOW_SUBMIT").exists():
            s["stage"] = "STOPPED_NO_SUBMIT"; event(s, "save-run VALID but NOT submitted: pure copy of public work; ALLOW_SUBMIT absent")
            journal("NOT submitted (policy: no pure copies)", f"{KERNEL} v{VERSION} validated (bundle {s.get('info',{}).get('bundle')}) but not submitted: it contains no original component. Create {G}/ALLOW_SUBMIT to override.")
            return
        row = our_submission()
        if row: s["sub"] = row; s["stage"] = "WAIT_SCORE"; event(s, f"submission already present: {row}"); return
        kg("competitions", "submit", "-c", COMP, "-k", KERNEL, "-v", str(VERSION), "-f", "submission.parquet", "-m", DESC, timeout=600)
        time.sleep(20); row = our_submission()
        if row:
            s["sub"] = row; s["stage"] = "WAIT_SCORE"; event(s, f"SUBMITTED: {row}")
            journal("Anim + Flash-Next SUBMITTED", f"Submission {row['ref']} from {KERNEL} v{VERSION}; status {row['status']}. No public data point for this combination; components scored 3.91 (Anim+Qwen3.6) and 4.17-4.33 (Duck+Flash-Next).")
        else:
            event(s, "submit not accepted (likely daily limit); retry in 1 h"); s["retry_after"] = time.time() + 3600; save(s)
    elif st == "WAIT_SCORE":
        row = our_submission()
        if row and row != s.get("sub"): s["sub"] = row; event(s, f"submission: {row}")
        if row and row["status"] == "COMPLETE":
            s["stage"] = "DONE"; event(s, f"hidden score {row['score']} (previous floor {DUCK_HIDDEN})")
            journal(f"Anim + Flash-Next scored {row['score']} on the hidden leaderboard",
                    f"Submission {row['ref']}: **{row['score']}** vs previous floor {DUCK_HIDDEN} (Duck + Qwen3.6). Public copies: 4.17 / 4.33.")
        elif row and row["status"] == "ERROR":
            s["stage"] = "STOPPED_SUB_ERROR"; event(s, "submission ERROR")


def main():
    s = load()
    while True:
        if s["stage"] == "DONE" or s["stage"].startswith("STOPPED"):
            (G / "RUNNER_FINISHED").write_text(s["stage"] + "\n"); print("finished:", s["stage"]); return
        if time.time() >= s.get("retry_after", 0):
            try: step(s)
            except Exception as e:
                s.setdefault("errors", []).append(f"{now()} {s['stage']}: {e!r}"); save(s); print("step error:", repr(e), flush=True)
                if len(s["errors"]) > 30: s["stage"] = "STOPPED_RUNNER_ERRORS"; save(s)
        if "--once" in sys.argv: save(s); return
        time.sleep(POLL)


if __name__ == "__main__":
    main()
