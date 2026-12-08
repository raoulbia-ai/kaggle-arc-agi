"""Attribution cell runner (save-run only, no submission): wait until the Anim+Flash-Next save-run has FINISHED
(so GPU quota is never contended), push Brüggen's Anim+Qwen3.6 notebook under our account, wait, pull outputs, run the
stall inventory, journal. This is the 4th cell of the 2x2 (harness x model)."""
import datetime, json, re, subprocess, sys, time
from pathlib import Path
G = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/animqwen"); K = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/kaggle-runs/animqwen_kaggle")
JOURNAL = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/docs/journal.md"); STATE = G / "status.json"
KERNEL = "raoulbiagioni/taaf-duck-anim-qwen36"; PATTERN = r"(benchmark\.json|summary\.txt|.*\.log|_p[0-9]+\.txt)$"
def now(): return datetime.datetime.now().isoformat(timespec="seconds")
def load(): return json.loads(STATE.read_text()) if STATE.exists() else {"stage": "PUSH_WAIT", "events": []}
def save(s): s["updated"] = now(); STATE.write_text(json.dumps(s, indent=1))
def event(s, m): s["events"].append(f"{now()} {m}"); save(s); print(f"{now()} {m}", flush=True)
def kg(*a, timeout=900):
    r = subprocess.run(["uvx", "--from", "kaggle", "kaggle", *a], capture_output=True, text=True, timeout=timeout, cwd="/home/raoulbia/projects-misc/kaggle-arc-agi")
    return r.returncode, (r.stdout or "") + (r.stderr or "")
def upstream_done():
    try:
        a = json.loads(Path("/home/raoulbia/projects-misc/kaggle-arc-agi/animflash/status.json").read_text())
        return a.get("stage") not in ("PUSH_WAIT", "WAIT_SAVE")
    except Exception:
        return False
def main():
    s = load()
    while True:
        if s["stage"] in ("DONE",) or s["stage"].startswith("STOPPED"):
            (G / "RUNNER_FINISHED").write_text(s["stage"] + "\n"); return
        try:
            if s["stage"] == "PUSH_WAIT":
                if upstream_done():
                    rc, out = kg("kernels", "push", "-p", str(K), timeout=600); m = re.search(r"Kernel version (\d+) successfully pushed", out)
                    if m: s["version"] = int(m.group(1)); s["stage"] = "WAIT_SAVE"; event(s, f"pushed {KERNEL} v{s['version']}")
                    else: event(s, f"push failed: {out[-200:]}"); time.sleep(600)
            elif s["stage"] == "WAIT_SAVE":
                _, out = kg("kernels", "status", KERNEL, timeout=180); k = (re.search(r"KernelWorkerStatus\.([A-Z_]+)", out) or [None, None])[1]
                if k != s.get("kstatus"): s["kstatus"] = k; event(s, f"status {k}")
                if k == "COMPLETE":
                    d = K / "saverun_output"; d.mkdir(exist_ok=True); kg("kernels", "output", KERNEL, "-p", str(d), "--file-pattern", PATTERN, timeout=3600)
                    r = subprocess.run([sys.executable, "/home/raoulbia/projects-misc/kaggle-arc-agi/analysis/stall_inventory.py", str(d), "--json", str(G / "stall_animqwen.json")], capture_output=True, text=True, timeout=1800)
                    (G / "stall_animqwen.txt").write_text(r.stdout + r.stderr)
                    with open(JOURNAL, "a") as f: f.write(f"\n## {datetime.date.today()} — 2x2 cell Anim+Qwen3.6 (attribution, save-run only): stall inventory\n\n```\n{r.stdout[:6000]}\n```\nWritten automatically by animqwen/cell_runner.py.\n")
                    s["stage"] = "DONE"; event(s, "outputs pulled, inventory journaled")
                elif k in ("ERROR", "CANCEL_ACKNOWLEDGED"):
                    s["stage"] = "STOPPED_ERROR"; event(s, f"save-run {k}")
        except Exception as e:
            s.setdefault("errors", []).append(f"{now()} {e!r}"); save(s)
        time.sleep(300)
if __name__ == "__main__": main()
