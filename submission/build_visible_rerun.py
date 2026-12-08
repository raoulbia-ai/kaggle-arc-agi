"""Build the 'visible rerun' kernel: the EXACT competition execution (framework copy,
main.py, gateway) inside Kaggle's visible save-run, on the public games, with logs
we can read. No submission slot; GPU quota only. ARC_MODEL_SLOTS is a parameter."""
import json, pathlib, sys
HERE = pathlib.Path(__file__).parent
DATASET = "arc-action-economy-assets"; IN = f"/kaggle/input/datasets/raoulbiagioni/{DATASET}"   # Kaggle mounts datasets under /kaggle/input/datasets/<user>/<slug>
COMP = "/kaggle/input/competitions/arc-prize-2026-arc-agi-3"
SLOTS = sys.argv[1] if len(sys.argv) > 1 else "1"
agent_play = (HERE.parent / "src/arc_action_economy/agent_play.py").read_text()
gateway = (HERE.parent / "scripts/local_gateway.py").read_text()
cells = [
    f"""!pip install --no-index --find-links {COMP}/arc_agi_3_wheels arc-agi python-dotenv
!pip uninstall -y torchao   # Kaggle's torchao 0.10 makes transformers 5.0 refuse to load any model
!cp -r {IN}/pkg /kaggle/working/pkg
!cp -r {COMP}/ARC-AGI-3-Agents /kaggle/working/ARC-AGI-3-Agents""",
    "%%writefile /kaggle/working/pkg/arc_action_economy/agent_play.py\n" + agent_play,
    "%%writefile /kaggle/working/my_agent_v0.py\n" + (HERE / "my_agent_v0.py").read_text(),
    "%%writefile /kaggle/working/my_agent.py\n" + (HERE / "my_agent.py").read_text(),
    "%%writefile /kaggle/working/local_gateway.py\n" + gateway,
    f"""import os, subprocess, time, urllib.request
os.environ['ARC_AE_PKG'] = '/kaggle/working/pkg'
os.environ['ARC_MODEL_PATH'] = '{IN}/qwen2.5-3b'
os.environ['ARC_BUDGET_S'] = '295'
os.environ['ARC_MODEL_SLOTS'] = '{SLOTS}'
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
A = '/kaggle/working/ARC-AGI-3-Agents'
!cp /kaggle/working/my_agent.py /kaggle/working/my_agent_v0.py {{A}}/agents/templates/
with open(f'{{A}}/agents/__init__.py', 'w') as f:
    f.write('''from typing import Type, cast
from dotenv import load_dotenv
from .agent import Agent, Playback
from .swarm import Swarm
from .templates.random_agent import Random
from .templates.my_agent import MyAgent

load_dotenv()

AVAILABLE_AGENTS: dict[str, Type[Agent]] = {{
    "random": Random,
    "myagent": MyAgent,
}}
''')
with open(f'{{A}}/.env', 'w') as f:
    f.write('''SCHEME=http
HOST=127.0.0.1
PORT=8001
ARC_API_KEY=test-key-123
ARC_BASE_URL=http://127.0.0.1:8001/
OPERATION_MODE=online
ENVIRONMENTS_DIR=
RECORDINGS_DIR=/kaggle/working/recordings
''')
if not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    gw = subprocess.Popen(['python', '/kaggle/working/local_gateway.py'],
                          env={{**os.environ, 'OPERATION_MODE': 'OFFLINE', 'ENVIRONMENTS_DIR': '{COMP}/environment_files'}},
                          stdout=open('/kaggle/working/gateway.log', 'w'), stderr=subprocess.STDOUT)
    for _ in range(60):
        try:
            req = urllib.request.Request('http://127.0.0.1:8001/api/games', headers={{'X-API-Key': 'test-key-123'}})
            if b'game_id' in urllib.request.urlopen(req, timeout=2).read(): break
        except Exception: time.sleep(2)
    print('gateway up; model slots =', os.environ['ARC_MODEL_SLOTS'], flush=True)
    t0 = time.time()
    !cd {{A}} && MPLBACKEND=agg python main.py --agent myagent
    print(f'VISIBLE RERUN DONE in {{time.time()-t0:.0f}}s', flush=True)
    gw.terminate()""",
]
def cell(src): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}
nb = {"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 4}
out = HERE / "visible_rerun"; out.mkdir(exist_ok=True)
(out / "arc-action-economy-visible-rerun.ipynb").write_text(json.dumps(nb, indent=1))
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": "raoulbiagioni/arc-action-economy-visible-rerun", "title": "arc-action-economy-visible-rerun",
    "code_file": "arc-action-economy-visible-rerun.ipynb", "language": "python", "kernel_type": "notebook",
    "is_private": "true", "enable_gpu": "true", "enable_internet": "false",
    "competition_sources": ["arc-prize-2026-arc-agi-3"], "dataset_sources": [f"raoulbiagioni/{DATASET}"], "kernel_sources": []}, indent=1))
print("wrote", out, "slots", SLOTS)
