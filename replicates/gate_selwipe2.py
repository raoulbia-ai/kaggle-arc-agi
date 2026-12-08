"""PREREG gate for the selective-wipe cell (selwipe/PREREG.md), evaluated once the save-run is DONE. Writes GATE_OK or
GATE_FAIL next to the runner state and journals the readout. Deaths/run from analysis/perseveration.py logic."""
import json, re, subprocess, sys, datetime
from pathlib import Path
G = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/replicates/selwipe2"); OUT = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/kaggle-runs/selwipe_kaggle/saverun_output_v2"); J = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/docs/journal.md")
if (G / "GATE_OK").exists() or (G / "GATE_FAIL").exists(): sys.exit(0)
st = json.loads((G / "status.json").read_text()) if (G / "status.json").exists() else {}
if st.get("stage") != "DONE": sys.exit(0)
b = json.load(open(OUT / "benchmark.json")); grs = b["game_runs"]; tx = list((OUT / "transcripts").glob("*_p*.txt")); logtxt = "\n".join(p.read_text(errors="replace") for p in OUT.glob("*.log"))
sc = [float(g.get("final_score") or 0) for g in grs]; bundle = sum(sc) / len(sc)
crashed = sum(1 for g in grs if any(k in str(g.get("state", "")).lower() for k in ("crash", "error", "fail")))
pers = subprocess.run([sys.executable, "/home/raoulbia/projects-misc/kaggle-arc-agi/analysis/perseveration.py", f"selwipe={OUT}"], capture_output=True, text=True, timeout=900).stdout.strip()
m = re.search(r"deaths\s+(\d+) \(([\d.]+)/run", pers); dpr = float(m.group(2)) if m else 9.9; m2 = re.search(r"within 3 (\d+)%", pers); rep3 = int(m2.group(1)) if m2 else 999; m1 = re.search(r"repeated in next seq (\d+)%", pers); rep1 = int(m1.group(1)) if m1 else 999
notes = subprocess.run([sys.executable, "/home/raoulbia/projects-misc/kaggle-arc-agi/analysis/death_wipe_replay.py", str(OUT)], capture_output=True, text=True, timeout=900).stdout.splitlines()[:1]
gates = {"runs == 25": len(grs) == 25, "transcripts == 25": len(tx) == 25, "no crashed runs": crashed == 0, "Flash-Next named in kernel log": bool(re.search(r"Flash[- ]?Next|RadixArk", logtxt)),
         "SELWIPE ACTIVE banner": "SELWIPE ACTIVE: True" in logtxt, f"bundle {bundle:.3f} >= 3.87 (lowest base cell)": bundle >= 3.87,
         f"deaths/run {dpr:.2f} <= 1.0 (base 0.76-0.88, trio selwipe 1.00)": dpr <= 1.0, f"next-seq fatal repeat {rep1}% <= 36 (control)": rep1 <= 36}
ok = all(gates.values()); (G / ("GATE_OK" if ok else "GATE_FAIL")).write_text(json.dumps(gates, indent=1))
txt = "\n".join(("  OK   " if v else "  FAIL ") + k for k, v in gates.items())
with open(J, "a") as f: f.write(f"\n## {datetime.date.today()} — Selective-wipe cell (ours) save-run: PREREG gate {'PASSED' if ok else 'FAILED'}\n\n```\n{txt}\n```\n{pers}\nfatal-action repeat within 3: {rep3}% (base 47-55%, no-wipe 66%)\n{notes[0] if notes else ''}\nSubmission {'scheduled 18 Sep 01:05' if ok else 'BLOCKED by the pre-registered gate'}.\n")
print("gate", "OK" if ok else "FAIL"); print(txt)
