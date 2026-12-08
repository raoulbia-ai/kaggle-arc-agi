"""Build the GPU-probe kernel: visible save-run that times the real loop on Kaggle's GPU."""
import json, pathlib
HERE = pathlib.Path(__file__).parent
DATASET = "arc-action-economy-assets"; IN = f"/kaggle/input/datasets/raoulbiagioni/{DATASET}"   # Kaggle mounts datasets under /kaggle/input/datasets/<user>/<slug>
agent_play = (HERE.parent / "src/arc_action_economy/agent_play.py").read_text()
probe = (HERE / "gpu_probe.py").read_text()
cells = [
    f"""!pip install --no-index --find-links /kaggle/input/competitions/arc-prize-2026-arc-agi-3/arc_agi_3_wheels arc-agi python-dotenv
!pip uninstall -y torchao   # Kaggle's torchao 0.10 makes transformers 5.0 refuse to load any model
!cp -r {IN}/pkg /kaggle/working/pkg""",
    "%%writefile /kaggle/working/pkg/arc_action_economy/agent_play.py\n" + agent_play,
    "%%writefile /kaggle/working/gpu_probe.py\n" + probe,
    f"""import os
os.environ['ARC_AE_PKG'] = '/kaggle/working/pkg'
os.environ['ARC_BUDGET_S'] = '295'
if not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    !cd /kaggle/working && OPERATION_MODE=OFFLINE python gpu_probe.py""",
]
def cell(src): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}
nb = {"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 4}
out = HERE / "probe"; out.mkdir(exist_ok=True)
(out / "arc-action-economy-gpu-probe.ipynb").write_text(json.dumps(nb, indent=1))
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": "raoulbiagioni/arc-action-economy-gpu-probe", "title": "arc-action-economy-gpu-probe",
    "code_file": "arc-action-economy-gpu-probe.ipynb", "language": "python", "kernel_type": "notebook",
    "is_private": "true", "enable_gpu": "true", "enable_internet": "false",
    "competition_sources": ["arc-prize-2026-arc-agi-3"], "dataset_sources": [f"raoulbiagioni/{DATASET}"], "kernel_sources": []}, indent=1))
print("wrote", out)
