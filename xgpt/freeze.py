"""Freeze the xgpt pre-registration BEFORE training: config, hashes, git state, rule text, repro commands.
usage: freeze.py DRY_LOG_JSONL   (the dry-run speed measurement; sets epochs by the pre-declared rule)
Epoch rule (declared before measuring): epochs = 2 if 2*(tokens_A + tokens_B)/tok_per_s <= 12 h, else 1.
"""
import hashlib, json, re, subprocess, sys, time
from pathlib import Path

XG = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/xgpt"); CODE = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/xgpt")
DH = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/duck-harness"); REPO = Path("/home/raoulbia/projects-misc/kaggle-arc-agi")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(repo):
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    por = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True).stdout
    return {"head": head, "dirty_entries": len(por.splitlines()), "porcelain_sha256": hashlib.sha256(por.encode()).hexdigest()}


def main(dry):
    d = [json.loads(l) for l in open(dry) if '"event": "dry"' in l][-1]
    tau = d["tok_per_s"]
    man = json.loads((XG / "data/manifest.json").read_text())
    tok_A = sum(len(l) for l in [])  # placeholder replaced below
    # token totals per fold under the frozen max_len come from the dry-run data event of each fold
    dataev = {json.loads(l)["train_fold"]: json.loads(l) for l in open(dry) if '"event": "data"' in l}
    tA, tB = dataev["A"]["tokens"], dataev["B"]["tokens"]
    hours2 = 2 * (tA + tB) / tau / 3600
    epochs = 2 if hours2 <= 12 else 1
    src = (CODE / "train_lora.py").read_text()
    src = re.sub(r"epochs=\d+", f"epochs={epochs}", src, count=1)
    (CODE / "train_lora.py").write_text(src)
    folds = json.loads((XG / "data/folds.json").read_text())
    base = sorted((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.6-27B/snapshots").glob("*"))[-1]
    code_files = sorted(CODE.glob("*.py")) + sorted(CODE.glob("*.sh"))
    fz = {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "experiment": "xgpt-2026-09-10",
          "max_len": 8192, "epochs": epochs, "epoch_rule": "2 if 2*(tokens_A+tokens_B)/tok_per_s <= 12h else 1",
          "dry_run": {"tok_per_s": tau, "peak_mem_gb": d.get("peak_mem_gb"), "tokens_A": tA, "tokens_B": tB, "est_hours_2ep": round(hours2, 2)},
          "train_cfg": re.search(r"CFG = dict\((.*?)\)\n", src, re.S).group(1).replace("\n", " "),
          "folds": {"A": folds["A"], "B": folds["B"]},
          "data_sha256": {f: sha(XG / "data" / f) for f in ("examples.jsonl", "folds.json", "system_prompt.txt", "tools.json")},
          "code_sha256": {p.name: sha(p) for p in code_files},
          "harness_tools_sha256": {f: sha(DH / "kaggle_gate" / f) for f in ("validity_check.py", "pull_filtered.sh")},
          "base_model": {"repo": "Qwen/Qwen3.6-27B", "snapshot": base.name, "index_sha256": sha(base / "model.safetensors.index.json")},
          "deploy_model": {"repo": "vrfai/Qwen3.6-27B-FP8", "snapshot": "70462b01826175b3f45fa80065184167ddc973fb",
                           "kaggle_dataset": "driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot"},
          "kaggle": {"adapters": {"A": "raoulbiagioni/xgpt-lora-tra", "B": "raoulbiagioni/xgpt-lora-trb", "ALL": "raoulbiagioni/xgpt-lora-all"},
                     "kernels": {"A": "raoulbiagioni/taaf-duck-xgpt-tra", "B": "raoulbiagioni/taaf-duck-xgpt-trb", "SUB": "raoulbiagioni/taaf-duck-xgpt-submit"},
                     "bundle": "jeroencottaar/taaf-kaggle-source-share (v4)", "control_kernels": ["raoulbiagioni/taaf-duck-gate v1", "raoulbiagioni/taaf-duck-ctrl3 v1"]},
          "git": {"kaggle-arc-agi": git(REPO), "duck-harness": git(DH)},
          "dataset_stats": man["stats"]}
    (XG / "frozen_config.json").write_text(json.dumps(fz, indent=1))
    prereg = (CODE / "PREREG.md").read_text()
    fz["prereg_sha256"] = sha(CODE / "PREREG.md")
    (XG / "frozen_config.json").write_text(json.dumps(fz, indent=1))
    print(json.dumps({"epochs": epochs, "tok_per_s": tau, "est_hours_2ep": round(hours2, 2), "prereg_sha256": fz["prereg_sha256"]}))


if __name__ == "__main__":
    main(sys.argv[1])
