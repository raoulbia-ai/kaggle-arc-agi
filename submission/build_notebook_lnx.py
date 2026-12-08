"""Generate the Kaggle submission notebook v13: LNX5 + ACTIVE gpt-oss-120b.

GPU kernel (NvidiaRtxPro6000, 96GB).  Attachments (all public, zero uploads):
  - model:     danielhanchen/gpt-oss-120b/Transformers/default/1  (65GB MXFP4)
  - wheels:    driessmit1/arc3-vllm-h100-wheelhouse-v3  (vllm 0.19 + torch 2.10 +
               triton 3.6 + openai_harmony; LB-9-proven on RtxPro6000 in THIS comp)
  - the competition (arc-agi wheel + framework + environment_files)

The kernel starts a local vLLM OpenAI server, verifies one inference, then:
  - competition rerun: framework + main.py with the LNX5 agent (ARC_LNX_API=openai)
  - save-run: packaged-path smoke on an OFFLINE public game with the LLM ACTIVE,
    printing consults + timing — the hardware/deps/causality gate before submitting.

Usage: python submission/build_notebook_lnx.py
   -> submission/notebook_lnx/arc-action-economy-v13.ipynb
"""

import json
import pathlib

HERE = pathlib.Path(__file__).parent
SRC = HERE.parent / "src" / "arc_action_economy"

PKG_MODULES = ["__init__.py", "nav_agent.py", "click_control.py", "program_control.py",
               "goal_agent.py", "lnx_agent.py", "lnx5_agent.py"]

CELL0 = """!pip install --no-index --no-warn-conflicts --find-links \\
    /kaggle/input/competitions/arc-prize-2026-arc-agi-3/arc_agi_3_wheels \\
    arc-agi python-dotenv
!mkdir -p /kaggle/working/pkg/arc_action_economy"""

CELL_VLLM = """import glob, json, os, subprocess, sys, time

WHEELS = None
for cand in ("/kaggle/input/datasets/driessmit1/arc3-vllm-h100-wheelhouse-v3",
             "/kaggle/input/arc3-vllm-h100-wheelhouse-v3"):
    if os.path.isdir(cand):
        WHEELS = cand
        break
print("wheelhouse:", WHEELS)
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index",
                       "--no-warn-conflicts", "--disable-pip-version-check",
                       "--find-links", WHEELS, "vllm", "openai_harmony"])

MODEL = None
for pat in ("/kaggle/input/models/*/gpt-oss-120b*/transformers/*/*",
            "/kaggle/input/gpt-oss-120b*/transformers/*/*",
            "/kaggle/input/models/*/gpt-oss-120b*/pytorch/*/*"):
    for cand in glob.glob(pat):
        if os.path.isfile(os.path.join(cand, "config.json")):
            MODEL = cand
            break
    if MODEL:
        break
print("model path:", MODEL)
assert MODEL, "gpt-oss-120b model not attached"

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# openai_harmony must not download its tiktoken vocab (internet off): ship the encodings
# from the public aimo-3-utils bundle and point TIKTOKEN_ENCODINGS_BASE at them.
import tarfile
enc_dir = None
for tarpath in ("/kaggle/input/aimo-3-utils/wheels.tar.gz",
                "/kaggle/usr/lib/notebooks/andreasbis/aimo-3-utils/wheels.tar.gz"):
    if os.path.isfile(tarpath):
        with tarfile.open(tarpath) as t:
            members = [m for m in t.getmembers() if "tiktoken_encodings" in m.name]
            t.extractall("/kaggle/tmp/aimoutils", members=members)
        for root, _dirs, fs in os.walk("/kaggle/tmp/aimoutils"):
            if any(f.endswith(".tiktoken") for f in fs):
                enc_dir = root
                break
        break
assert enc_dir, "tiktoken encodings not found (aimo-3-utils attached?)"
os.environ["TIKTOKEN_ENCODINGS_BASE"] = enc_dir
print("tiktoken encodings:", enc_dir, os.listdir(enc_dir))

# preload weights into page cache (parallel read)
from concurrent.futures import ThreadPoolExecutor
t0 = time.time()
files = [os.path.join(r, f) for r, _, fs in os.walk(MODEL) for f in fs]
def _rd(p):
    with open(p, "rb") as fh:
        while fh.read(1 << 30):
            pass
with ThreadPoolExecutor(max_workers=8) as ex:
    list(ex.map(_rd, files))
print(f"preloaded {len(files)} files in {time.time() - t0:.0f}s")

server = subprocess.Popen(
    [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
     "--model", MODEL, "--served-model-name", "gpt-oss-120b",
     "--gpu-memory-utilization", "0.92", "--max-model-len", "32768",
     "--max-num-seqs", "4", "--host", "127.0.0.1", "--port", "8000",
     "--disable-log-stats", "--enable-prefix-caching"],
    stdout=open("/kaggle/working/vllm.log", "w"), stderr=subprocess.STDOUT)

import urllib.request
up = False
t0 = time.time()
while time.time() - t0 < 1800:
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5)
        up = True
        break
    except Exception:
        if server.poll() is not None:
            break
        time.sleep(10)
print(f"vLLM up={up} after {time.time() - t0:.0f}s")
if not up:
    print("!!!!!! vLLM SERVER FAILED TO START — LLM consults will fail (deterministic "
          "layer continues); see /kaggle/working/vllm.log tail:")
    print(open("/kaggle/working/vllm.log").read()[-3000:])
else:
    t0 = time.time()
    body = json.dumps({"model": "gpt-oss-120b",
                       "messages": [{"role": "user", "content":
                                     "Reply with exactly the JSON {\\"ok\\": true}"}],
                       "temperature": 0, "max_tokens": 2000}).encode()
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req, timeout=300).read())
    print(f"verification inference {time.time() - t0:.1f}s:",
          out["choices"][0]["message"]["content"][:200])"""

pkg_cells = []
for mod in PKG_MODULES:
    body = (SRC / mod).read_text()
    pkg_cells.append(f"%%writefile /kaggle/working/pkg/arc_action_economy/{mod}\n"
                     + (body or "# package\n"))

CELL_V0 = "%%writefile /kaggle/working/my_agent_v0.py\n" + (HERE / "my_agent_v0.py").read_text()
CELL_AGENT = "%%writefile /kaggle/working/my_agent.py\n" + (HERE / "my_agent_lnx.py").read_text()

ENV_BLOCK = """os.environ['ARC_AE_PKG'] = '/kaggle/working/pkg'
os.environ['ARC_LNX_MODE'] = 'llm'
os.environ['ARC_LNX5_SEL'] = 'llm'
os.environ['ARC_LNX5_CADENCE'] = '1'
os.environ['ARC_LNX_API'] = 'openai'
os.environ['ARC_LNX_URL'] = 'http://127.0.0.1:8000/v1'
os.environ['ARC_LNX_MODEL'] = 'gpt-oss-120b'
os.environ['ARC_LNX_MAX'] = '8'"""

CELL_RUN = f"""import os

{ENV_BLOCK}

if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    !curl --fail --retry 999 --retry-all-errors --retry-delay 5 \\
          --retry-max-time 600 http://gateway:8001/api/games

    !cp -r /kaggle/input/competitions/arc-prize-2026-arc-agi-3/ARC-AGI-3-Agents \\
           /kaggle/working/ARC-AGI-3-Agents
    !cp /kaggle/working/my_agent.py /kaggle/working/my_agent_v0.py \\
        /kaggle/working/ARC-AGI-3-Agents/agents/templates/

    with open('/kaggle/working/ARC-AGI-3-Agents/agents/__init__.py', 'w') as f:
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

    with open('/kaggle/working/ARC-AGI-3-Agents/.env', 'w') as f:
        f.write('''SCHEME=http
HOST=gateway
PORT=8001
ARC_API_KEY=test-key-123
ARC_BASE_URL=http://gateway:8001/
OPERATION_MODE=online
ENVIRONMENTS_DIR=
RECORDINGS_DIR=/kaggle/working/server_recording
''')

    !cd /kaggle/working/ARC-AGI-3-Agents && \\
        MPLBACKEND=agg ARC_AE_PKG=/kaggle/working/pkg ARC_LNX_MODE=llm \\
        ARC_LNX5_SEL=llm ARC_LNX5_CADENCE=1 ARC_LNX_API=openai \\
        ARC_LNX_URL=http://127.0.0.1:8000/v1 ARC_LNX_MODEL=gpt-oss-120b \\
        ARC_LNX_MAX=8 python main.py --agent myagent"""

CELL_SMOKE = f"""# Save-run mode: packaged-path smoke with the LLM ACTIVE on a public game.
import os, sys, time, types

if not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
{chr(10).join('    ' + l for l in ENV_BLOCK.splitlines())}
    !cp -r /kaggle/input/competitions/arc-prize-2026-arc-agi-3/environment_files \\
        /kaggle/working/environment_files 2>/dev/null || true
    os.chdir('/kaggle/working')
    sys.path.insert(0, '/kaggle/working/pkg')
    sys.path.insert(0, '/kaggle/working')
    _agents = types.ModuleType('agents'); _am = types.ModuleType('agents.agent')
    class Agent:
        def __init__(self, *a, **k):
            self.game_id = k.get('game_id', a[1] if len(a) > 1 else None)
    _am.Agent = Agent; _agents.agent = _am
    sys.modules['agents'] = _agents; sys.modules['agents.agent'] = _am
    import importlib
    my_agent = importlib.import_module('my_agent')
    from arc_agi import Arcade, OperationMode
    from arcengine import GameAction
    arc = Arcade(operation_mode=OperationMode.OFFLINE)
    env = arc.make('r11l', scorecard_id=arc.open_scorecard(tags=['v13-smoke']))
    ag = my_agent.MyAgent(None, game_id='r11l')
    assert ag.fallback is None, 'v0 fallback engaged — package import failed'
    fr = env.reset(); frames = [fr]
    t0 = time.time(); consults0 = None
    for i in range(400):
        if 'WIN' in str(fr.state):
            break
        act = ag.choose_action(frames, fr)
        fr = env.reset() if act is GameAction.RESET else env.step(act)
        frames.append(fr)
    inner = ag.inner
    print(f'SMOKE: {{i + 1}} actions in {{time.time() - t0:.0f}}s, '
          f'levels={{fr.levels_completed}}, LLM consults={{len(getattr(inner, "lnx_log", []))}}')
    for r in getattr(inner, 'lnx_log', [])[:4]:
        print('  consult @', r['step'], '->', r.get('directive'),
              '|', str(r.get('interpretation', r.get('error', '')))[:90])
    n_ok = sum(1 for r in getattr(inner, 'lnx_log', []) if 'error' not in r)
    print('LLM ACTIVE:', n_ok > 0, f'({{n_ok}} successful consults)')
    assert n_ok > 0, 'NO successful LLM consult — packaging gate FAILED'"""

CELL_DUMMY = """# Non-rerun mode: produce a dummy submission
import pandas as pd, os

if not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    submission = pd.DataFrame(
        data=[['1_0', '1', True, 1]],
        columns=['row_id', 'game_id', 'end_of_game', 'score'])
    submission.to_parquet('/kaggle/working/submission.parquet', index=False)"""


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


cells = [CELL0] + pkg_cells + [CELL_V0, CELL_AGENT, CELL_VLLM, CELL_RUN,
                               CELL_SMOKE, CELL_DUMMY]
nb = {"cells": [code_cell(c) for c in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.12"}},
      "nbformat": 4, "nbformat_minor": 4}

out = HERE / "notebook_lnx"
out.mkdir(exist_ok=True)
(out / "arc-action-economy-v13.ipynb").write_text(json.dumps(nb, indent=1))

meta = {
    "id": "raoulbiagioni/arc-action-economy-v13",
    "title": "arc-action-economy-v13",
    "code_file": "arc-action-economy-v13.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_internet": "false",
    "machine_shape": "NvidiaRtxPro6000",
    "competition_sources": ["arc-prize-2026-arc-agi-3"],
    "dataset_sources": ["driessmit1/arc3-vllm-h100-wheelhouse-v3"],
    "model_sources": ["danielhanchen/gpt-oss-120b/Transformers/default/1"],
    "kernel_sources": ["andreasbis/aimo-3-utils"],
}
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print("wrote", out / "arc-action-economy-v13.ipynb",
      f"({sum(len(c) for c in cells) // 1024} KB of cells)")
