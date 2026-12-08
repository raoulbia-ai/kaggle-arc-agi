#!/usr/bin/env python3
"""xgpt overnight pipeline (pre-registered 2026-09-10). Resumable, idempotent state machine.

main:  wait_base -> train_A -> smoke_A -> upload_A -> push_A (Kaggle save-run starts at once)
       -> train_B -> smoke_B -> upload_B -> push_B -> await_A -> await_B -> analyze (frozen rule)
BREAKTHROUGH only (frozen before training): train_ALL -> smoke_ALL -> upload_ALL -> push_SUB
       -> await_SUB -> submit
Adapter trA = trained on fold-A games (held-out on fold B). Status: ROOT/overnight_status.json.
Relaunch-safe: children run in their own sessions and write exit files; a relaunched pipeline
re-attaches to a live child instead of starting a second one. Cron watchdog: ensure_running.sh.
"""
import hashlib, json, os, re, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/xgpt")
CODE = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/xgpt")
DH = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/duck-harness")
STATE = ROOT / "overnight_status.json"
PIDF = ROOT / "pipeline.pid"
FINISHED = ROOT / "FINISHED"
FROZEN = ROOT / "frozen_config.json"
PY = "/home/raoulbia/.python-vllm-custom/bin/python"
FP8_SNAPSHOT = "/home/raoulbia/.cache/huggingface/hub/models--vrfai--Qwen3.6-27B-FP8/snapshots/70462b01826175b3f45fa80065184167ddc973fb"
KAGGLE = ["/home/raoulbia/.local/bin/uvx", "--from", "kaggle", "kaggle"]
os.environ["PATH"] = "/home/raoulbia/.local/bin:" + os.environ.get("PATH", "/usr/bin:/bin")
os.environ.setdefault("HOME", "/home/raoulbia")
MAIN = ["wait_base", "train_A", "smoke_A", "upload_A", "push_A", "train_B", "smoke_B", "upload_B", "push_B",
        "await_A", "await_B", "analyze"]
SUB = ["train_ALL", "smoke_ALL", "upload_ALL", "push_SUB", "await_SUB", "submit"]
LIMIT = {"wait_base": 2, "train": 4, "smoke": 3, "upload": 4, "push": 4, "await": 3, "analyze": 2, "submit": 3}
SLUG = {"A": "xgpt-lora-tra", "B": "xgpt-lora-trb", "ALL": "xgpt-lora-all"}
KERNEL = {"A": "raoulbiagioni/taaf-duck-xgpt-tra", "B": "raoulbiagioni/taaf-duck-xgpt-trb", "SUB": "raoulbiagioni/taaf-duck-xgpt-submit"}
S = {}


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def log(msg):
    line = f"{now()} {msg}"
    with open(ROOT / "pipeline.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def save():
    S["updated"] = now()
    S["completed_stages"] = [k for k in MAIN + SUB if S["stages"].get(k, {}).get("status") == "done"]
    todo = MAIN + (SUB if S.get("verdict") == "BREAKTHROUGH" else [])
    S["remaining_work"] = [k for k in todo if S["stages"].get(k, {}).get("status") not in ("done", "skipped")]
    tmp = STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(S, indent=1)); tmp.replace(STATE)


def load():
    global S
    if STATE.exists():
        S = json.loads(STATE.read_text())
    else:
        S = {"experiment": "xgpt-2026-09-10", "created": now(), "stages": {}, "running": {}, "kaggle": {},
             "checkpoints": {}, "latest_metrics": {}, "failures": [], "verdict": None, "branch_stopped": {}}
    for k in MAIN + SUB:
        S["stages"].setdefault(k, {"status": "pending", "attempts": 0})
    return S


def alive(pid):
    try:
        os.kill(int(pid), 0); return True
    except Exception:
        return False


def fail(stage, msg):
    S["failures"].append({"stage": stage, "t": now(), "msg": msg[-3000:]}); log(f"FAIL {stage}: {msg[-400:]}")


def child(name, cmd, logfile, env=None, poll=30, on_poll=None):
    """run (or re-attach to) a detached child; returns its exit code (read from an exit file)."""
    ex = ROOT / f".exit_{name}"
    r = S["running"].get(name)
    if not (r and alive(r["pid"])):
        ex.unlink(missing_ok=True)
        wrapped = ["bash", "-c", 'exec >>"$0" 2>&1; "${@:1}"; echo $? > "' + str(ex) + '"', str(logfile)] + [str(c) for c in cmd]
        p = subprocess.Popen(wrapped, stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        S["running"][name] = {"pid": p.pid, "cmd": " ".join(map(str, cmd)), "log": str(logfile), "started": now()}
        save(); log(f"started {name} pid={p.pid}")
    else:
        log(f"re-attached to live {name} pid={r['pid']}")
    pid = S["running"][name]["pid"]
    while not ex.exists():
        if on_poll:
            on_poll()
        if not alive(pid) and not ex.exists():
            time.sleep(5)
            if not ex.exists():
                S["running"].pop(name, None); save(); return 99
        time.sleep(poll)
    rc = int(ex.read_text().strip() or 99)
    S["running"].pop(name, None); save()
    return rc


def tail(path, n=40):
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-n:])
    except Exception:
        return ""


def base_path():
    snaps = sorted((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.6-27B/snapshots").glob("*"))
    return snaps[-1] if snaps else None


# ---------------- stages ----------------
def st_wait_base():
    while "BASE-DOWNLOAD-DONE exit=0" not in tail(ROOT / "download_base.log", 5):
        if "BASE-DOWNLOAD-DONE" in tail(ROOT / "download_base.log", 5):
            subprocess.run(["bash", str(ROOT / "download_base.sh")], stdout=open(ROOT / "download_base.log", "a"), stderr=subprocess.STDOUT)
            continue
        time.sleep(60)
    b = base_path(); n = len(list(b.glob("*.safetensors")))
    assert n == 15, f"expected 15 shards, found {n}"
    S["base_snapshot"] = str(b); return True, {"base": str(b)}


def st_train(fold):
    out = ROOT / f"train_{fold}"
    if (out / "final" / "adapter_model.safetensors").exists():
        return True, {"final": str(out / "final")}
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, XGPT_BASE=S["base_snapshot"], XGPT_TOKENIZER=FP8_SNAPSHOT,
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")

    def metrics():
        lines = [json.loads(l) for l in tail(out / "train_log.jsonl", 20).splitlines() if l.strip().startswith("{")]
        steps = [l for l in lines if l.get("event") == "step"]
        if steps:
            S["latest_metrics"][f"train_{fold}"] = steps[-1]
        if (out / "ckpt" / "progress.json").exists():
            S["checkpoints"][f"train_{fold}"] = {"dir": str(out / "ckpt"), **json.loads((out / "ckpt" / "progress.json").read_text())}
        save()
    rc = child(f"train_{fold}", [PY, CODE / "train_lora.py", "--train-fold", fold, "--out", out,
                                 "--max-len", str(S["frozen"]["max_len"])], out / "stdout.log", env=env, poll=60, on_poll=metrics)
    metrics()
    if rc == 0 and (out / "final" / "adapter_model.safetensors").exists():
        return True, {"final": str(out / "final")}
    return False, f"rc={rc}\n{tail(out / 'stdout.log')}"


def st_smoke(fold):
    ad = ROOT / f"train_{fold}" / "final"
    lf = ROOT / f"smoke_{fold}.log"
    rc = child(f"smoke_{fold}", [PY, CODE / "smoke_vllm_lora.py", ad, ROOT / f"smoke_{fold}_vllm.log"], lf, poll=20)
    res = [l for l in tail(lf, 30).splitlines() if l.startswith('{"smoke"')]
    info = json.loads(res[-1]) if res else {}
    if rc == 0 and info.get("smoke") == "PASS":
        return True, info
    return False, f"rc={rc} {info}\n{tail(lf)}\n--- vllm ---\n{tail(ROOT / f'smoke_{fold}_vllm.log', 25)}"


def st_upload(fold):
    lf = ROOT / f"upload_{fold}.log"
    rc = child(f"upload_{fold}", ["bash", CODE / "upload_adapter.sh", ROOT / f"train_{fold}" / "final", SLUG[fold]], lf, poll=20)
    if rc == 0 and "UPLOAD-READY" in tail(lf, 5):
        return True, {"dataset": f"raoulbiagioni/{SLUG[fold]}"}
    return False, f"rc={rc}\n{tail(lf)}"


def kstatus(kernel):
    r = subprocess.run(KAGGLE + ["kernels", "status", kernel], capture_output=True, text=True, timeout=300)
    m = re.search(r"KernelWorkerStatus\.([A-Z_]+)", r.stdout + r.stderr)
    return m.group(1) if m else "UNKNOWN"


def st_push(key, fold, mode):
    d = ROOT / f"eval_{key}"
    subprocess.run(["python3", CODE / "make_eval_notebook.py", fold, SLUG[fold], d, mode], check=True, capture_output=True)
    for _ in range(48):
        r = subprocess.run(KAGGLE + ["kernels", "push", "-p", str(d)], capture_output=True, text=True, timeout=600)
        out = (r.stdout + r.stderr).strip()
        m = re.search(r"Kernel version (\d+) successfully pushed", out)
        if m:
            S["kaggle"][key] = {"kernel": KERNEL[key], "version": int(m.group(1)), "pushed": now(),
                                "url": f"https://www.kaggle.com/code/{KERNEL[key]}", "state": "PUSHED"}
            save(); return True, S["kaggle"][key]
        if re.search(r"quota|limit|too many|429", out, re.I):
            log(f"push {key}: quota/limit -> waiting 1h: {out[-200:]}"); S["kaggle"].setdefault(key, {})["state"] = "WAITING_QUOTA"; save()
            time.sleep(3600); continue
        return False, out[-2000:]
    return False, "quota wait exhausted (48h)"


def st_await(key, expected_runs):
    k = S["kaggle"][key]; d = ROOT / f"eval_{key}"
    while True:
        s = kstatus(k["kernel"]); k["state"] = s; k["last_poll"] = now(); save()
        if s == "COMPLETE":
            break
        if s in ("ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"):
            subprocess.run(["bash", DH / "kaggle_gate/pull_filtered.sh", k["kernel"].split("/")[1], d / "output", "PULLED"],
                           capture_output=True, timeout=3600)
            logs = sorted((d / "output").glob("*.log"))
            ev = tail(logs[0], 60) if logs else ""
            return False, f"kernel {s}\n{ev}"
        time.sleep(600)
    out = d / "output"
    r = subprocess.run(["bash", DH / "kaggle_gate/pull_filtered.sh", k["kernel"].split("/")[1], out, "PULLED"],
                       capture_output=True, text=True, timeout=7200)
    v = subprocess.run(["python3", DH / "kaggle_gate/validity_check.py", out, str(expected_runs), "XGPT LORA ACTIVE: True"],
                       capture_output=True, text=True)
    k["validity"] = v.stdout.strip().splitlines()[-1] if v.stdout.strip() else "?"; save()
    if "VALID" == k["validity"]:
        return True, {"output": str(out), "validity": v.stdout[-800:]}
    return False, f"validity failed:\n{v.stdout[-1500:]}\n{r.stdout[-500:]}"


def st_analyze():
    r = subprocess.run(["python3", CODE / "analyze.py", ROOT / "eval_A/output", ROOT / "eval_B/output"],
                       capture_output=True, text=True, timeout=7200)
    if r.returncode != 0 or not (ROOT / "results.json").exists():
        return False, r.stdout[-1000:] + r.stderr[-2000:]
    res = json.loads((ROOT / "results.json").read_text())
    S["verdict"] = res["verdict"]; S["latest_metrics"]["analysis"] = {k: res[k] for k in
        ("S_H", "pS_H", "S_T", "R", "logo_min_S_H", "rho_v1", "control_mean", "heldout_mean", "insample_mean", "verdict", "verdict_reason")}
    save()
    rr = subprocess.run(["python3", CODE / "report.py"], capture_output=True, text=True, timeout=600)
    if rr.returncode != 0:
        return False, "report failed: " + rr.stderr[-1500:]
    return True, {"verdict": res["verdict"], "reason": res["verdict_reason"]}


def st_submit():
    k = S["kaggle"]["SUB"]
    r = subprocess.run(KAGGLE + ["competitions", "submit", "arc-prize-2026-arc-agi-3", "-k", k["kernel"], "-v", str(k["version"]),
                                 "-f", "submission.parquet", "-m", "xgpt union adapter (pre-registered BREAKTHROUGH auto-submit)"],
                       capture_output=True, text=True, timeout=600)
    out = (r.stdout + r.stderr).strip()
    time.sleep(60)
    lst = subprocess.run(KAGGLE + ["competitions", "submissions", "arc-prize-2026-arc-agi-3", "--csv"], capture_output=True, text=True, timeout=300)
    first = lst.stdout.strip().splitlines()[1] if len(lst.stdout.strip().splitlines()) > 1 else ""
    k["submission"] = {"cli": out[-500:], "latest_row": first}; save()
    if "xgpt union adapter" in first:
        return True, k["submission"]
    return False, out[-1500:]


def run_stage(name):
    st = S["stages"][name]
    kind = re.sub(r"_(A|B|ALL|SUB)$", "", name)
    fn = {"wait_base": st_wait_base, "train_A": lambda: st_train("A"), "train_B": lambda: st_train("B"),
          "train_ALL": lambda: st_train("ALL"), "smoke_A": lambda: st_smoke("A"), "smoke_B": lambda: st_smoke("B"),
          "smoke_ALL": lambda: st_smoke("ALL"), "upload_A": lambda: st_upload("A"), "upload_B": lambda: st_upload("B"),
          "upload_ALL": lambda: st_upload("ALL"), "push_A": lambda: st_push("A", "A", "eval"),
          "push_B": lambda: st_push("B", "B", "eval"), "push_SUB": lambda: st_push("SUB", "ALL", "submit"),
          "await_A": lambda: st_await("A", 75), "await_B": lambda: st_await("B", 75),
          "await_SUB": lambda: st_await("SUB", 25), "analyze": st_analyze, "submit": st_submit}[name]
    while st["attempts"] < LIMIT[kind]:
        st["attempts"] += 1; st["status"] = "running"; st["started"] = now(); S["current_stage"] = name; save()
        log(f"stage {name} attempt {st['attempts']}")
        try:
            ok, info = fn()
        except Exception:
            ok, info = False, traceback.format_exc()
        st["ended"] = now()
        if ok:
            st["status"] = "done"; st["info"] = info; save(); log(f"done {name}: {str(info)[:300]}"); return True
        fail(name, str(info))
        if kind == "await":            # kernel failed or invalid -> re-push once (infra) under the same frozen notebook
            key = name.split("_")[1]
            ps = S["stages"][f"push_{key}"]
            if ps["attempts"] < LIMIT["push"]:
                ps["status"] = "pending"; save()
                okp = run_stage(f"push_{key}")
                if not okp:
                    break
                continue
        time.sleep(min(3600, 300 * st["attempts"]))
    st["status"] = "failed"; save(); return False


def branch_of(name):
    m = re.search(r"_(A|B|ALL|SUB)$", name)
    b = m.group(1) if m else None
    return "SUB" if b == "ALL" else b


def main():
    if PIDF.exists() and alive(PIDF.read_text().strip()) and int(PIDF.read_text().strip()) != os.getpid():
        print("pipeline already running", PIDF.read_text()); return
    PIDF.write_text(str(os.getpid()))
    load()
    assert FROZEN.exists(), "pre-registration not frozen (frozen_config.json missing)"
    S["frozen"] = json.loads(FROZEN.read_text())
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(CODE.glob("*.py")) + sorted(CODE.glob("*.sh"))}
    changed = {k: v for k, v in hashes.items() if S["frozen"]["code_sha256"].get(k) != v}
    if changed:
        S.setdefault("code_changes_after_freeze", {}).update({k: {"sha256": v, "seen": now()} for k, v in changed.items()})
        log(f"NOTE code changed after freeze (must be infra-only, see infra_fixes.log): {list(changed)}")
    S["running"]["pipeline"] = {"pid": os.getpid(), "started": now()}; save()
    for name in MAIN:
        st = S["stages"][name]
        if st["status"] in ("done", "skipped"):
            continue
        b = branch_of(name)
        if b and S["branch_stopped"].get(b):
            st["status"] = "skipped"; save(); continue
        if name == "analyze" and not (S["stages"]["await_A"]["status"] == "done" and S["stages"]["await_B"]["status"] == "done"):
            st["status"] = "skipped"; S["verdict"] = "INCOMPLETE"; save(); break
        if not run_stage(name) and b:
            S["branch_stopped"][b] = f"{name} failed repeatedly; evidence in failures[]"; save()
    if S.get("verdict") == "BREAKTHROUGH":
        for name in SUB:
            if S["stages"][name]["status"] in ("done", "skipped"):
                continue
            if S["branch_stopped"].get("SUB"):
                S["stages"][name]["status"] = "skipped"; continue
            if not run_stage(name):
                S["branch_stopped"]["SUB"] = f"{name} failed repeatedly"
    S["current_stage"] = "finished"; S["running"].pop("pipeline", None)
    S["final_state"] = S.get("verdict") or "INCOMPLETE"; save()
    FINISHED.write_text(S["final_state"]); log(f"PIPELINE FINISHED: {S['final_state']}")
    PIDF.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
