"""Generic detached save-run-only cell runner (no submission). Waits until every --after status file shows a stage outside
(PUSH_WAIT, WAIT_SAVE) [a missing file counts as not finished], pushes the kernel dir, waits for COMPLETE, pulls outputs to
--out, journals bundle/levels. usage: saverun_cell.py --name N --kernel-dir K --kernel OWNER/SLUG --out DIR [--after status.json ...]"""
import argparse, datetime, json, re, subprocess, sys, time
from pathlib import Path
a = argparse.ArgumentParser(); a.add_argument("--name", required=True); a.add_argument("--kernel-dir", required=True); a.add_argument("--kernel", required=True); a.add_argument("--out", required=True); a.add_argument("--after", nargs="*", default=[]); a.add_argument("--once", action="store_true")
A = a.parse_args(); G = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/replicates") / A.name; G.mkdir(parents=True, exist_ok=True); STATE = G / "status.json"
JOURNAL = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/docs/journal.md"); PATTERN = r"(benchmark\.json|summary\.txt|.*\.log|_p[0-9]+\.txt)$"
def now(): return datetime.datetime.now().isoformat(timespec="seconds")
def load(): return json.loads(STATE.read_text()) if STATE.exists() else {"stage": "PUSH_WAIT", "events": []}
def save(s): s["updated"] = now(); STATE.write_text(json.dumps(s, indent=1))
def event(s, m): s["events"].append(f"{now()} {m}"); save(s); print(f"{now()} {m}", flush=True)
def kg(*args, timeout=900):
    r = subprocess.run(["uvx", "--from", "kaggle", "kaggle", *args], capture_output=True, text=True, timeout=timeout, cwd="/home/raoulbia/projects-misc/kaggle-arc-agi"); return r.returncode, (r.stdout or "") + (r.stderr or "")
def upstream_done():
    for p in A.after:
        try: st = json.loads(Path(p).read_text()).get("stage")
        except Exception: return False
        if st in ("PUSH_WAIT", "WAIT_SAVE"): return False
    return True
def main():
    s = load()
    while True:
        if s["stage"] == "DONE" or s["stage"].startswith("STOPPED"): (G / "RUNNER_FINISHED").write_text(s["stage"] + "\n"); return
        try:
            if s["stage"] == "PUSH_WAIT":
                if upstream_done():
                    rc, out = kg("kernels", "push", "-p", A.kernel_dir, timeout=600); m = re.search(r"Kernel version (\d+) successfully pushed", out)
                    if m: s["version"] = int(m.group(1)); s["stage"] = "WAIT_SAVE"; event(s, f"pushed {A.kernel} v{s['version']}")
                    else: event(s, f"push failed: {out[-200:]}"); time.sleep(600)
                elif s.get("wait_note") != "waiting": s["wait_note"] = "waiting"; event(s, f"waiting for {A.after}")
            elif s["stage"] == "WAIT_SAVE":
                _, out = kg("kernels", "status", A.kernel, timeout=180); k = (re.search(r"KernelWorkerStatus\.([A-Z_]+)", out) or [None, None])[1]
                if k != s.get("kstatus"): s["kstatus"] = k; event(s, f"status {k}")
                if k == "COMPLETE":
                    d = Path(A.out); d.mkdir(parents=True, exist_ok=True); kg("kernels", "output", A.kernel, "-p", str(d), "--file-pattern", PATTERN, timeout=3600)
                    b = json.load(open(d / "benchmark.json")); grs = b["game_runs"]; sc = [float(g.get("final_score") or 0) for g in grs]
                    info = {"bundle": sum(sc) / len(sc) if sc else 0, "levels": sum(int(g.get("levels_completed") or 0) for g in grs), "runs": len(grs), "transcripts": len(list((d / "transcripts").glob("*_p*.txt")))}
                    s["info"] = info; s["stage"] = "DONE"; event(s, f"DONE {info}")
                    with open(JOURNAL, "a") as f: f.write(f"\n## {datetime.date.today()} — replicate cell {A.name} ({A.kernel} v{s.get('version')}) landed: bundle {info['bundle']:.3f}, levels {info['levels']} ({info['runs']} runs, {info['transcripts']} transcripts)\n\nSave-run only (no submission). Outputs in {d}. Written by replicates/saverun_cell.py.\n")
                elif k in ("ERROR", "CANCEL_ACKNOWLEDGED"): s["stage"] = "STOPPED_ERROR"; event(s, f"save-run {k}")
        except Exception as e:
            s.setdefault("errors", []).append(f"{now()} {e!r}"); save(s); print("error", repr(e), flush=True)
        if A.once: save(s); return
        time.sleep(300)
if __name__ == "__main__": main()
