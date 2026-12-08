"""Generate the Kaggle submission notebook (v5: the explicit GoalAgent, model-free).

The v5 agent is CPU-only (numpy + the competition arc-agi wheel); it needs NO model, NO GPU
and NO private dataset.  The whole arc_action_economy playing package (five modules, ~185 KB)
ships inline as %%writefile cells, so the notebook is fully self-contained and auditable.

Cells:
  0: offline install -- competition wheels (arc-agi + python-dotenv)
  1..n: %%writefile the package modules into /kaggle/working/pkg/arc_action_economy/
  n+1: %%writefile my_agent_v0.py  (model-free fallback clicker)
  n+2: %%writefile my_agent.py    (v5 GoalAgent wrapper)
  n+3: competition-rerun block: gateway wait, framework copy, agent registration, run
  n+4: non-rerun dummy submission.parquet

Usage: python submission/build_notebook.py -> submission/notebook/arc-action-economy-v1.ipynb
"""

import json
import pathlib

HERE = pathlib.Path(__file__).parent
SRC = HERE.parent / "src" / "arc_action_economy"

PKG_MODULES = ["__init__.py", "nav_agent.py", "click_control.py", "program_control.py", "goal_agent.py"]

CELL0 = """!pip install --no-index --find-links \\
    /kaggle/input/competitions/arc-prize-2026-arc-agi-3/arc_agi_3_wheels \\
    arc-agi python-dotenv
!mkdir -p /kaggle/working/pkg/arc_action_economy"""

pkg_cells = []
for mod in PKG_MODULES:
    body = (SRC / mod).read_text()
    pkg_cells.append(f"%%writefile /kaggle/working/pkg/arc_action_economy/{mod}\n" + (body or "# package\n"))

CELL_V0 = "%%writefile /kaggle/working/my_agent_v0.py\n" + (HERE / "my_agent_v0.py").read_text()
CELL_AGENT = "%%writefile /kaggle/working/my_agent.py\n" + (HERE / "my_agent.py").read_text()

CELL_RUN = """import os

os.environ['ARC_AE_PKG'] = '/kaggle/working/pkg'
os.environ['ARC_GOAL_EXPLORE_FIRST'] = '1'   # v11: F61 breadth prelude, first external measurement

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

AVAILABLE_AGENTS: dict[str, Type[Agent]] = {
    "random": Random,
    "myagent": MyAgent,
}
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
        MPLBACKEND=agg ARC_AE_PKG=/kaggle/working/pkg \\
        python main.py --agent myagent"""

CELL_DUMMY = """# Non-rerun mode: produce a dummy submission
import pandas as pd

if not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    submission = pd.DataFrame(
        data=[['1_0', '1', True, 1]],
        columns=['row_id', 'game_id', 'end_of_game', 'score'])
    submission.to_parquet('/kaggle/working/submission.parquet', index=False)"""


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


nb = {
    "cells": [code_cell(c) for c in ([CELL0] + pkg_cells + [CELL_V0, CELL_AGENT, CELL_RUN, CELL_DUMMY])],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

out = HERE / "notebook"
out.mkdir(exist_ok=True)
(out / "arc-action-economy-v1.ipynb").write_text(json.dumps(nb, indent=1))

meta = {
    "id": "raoulbiagioni/arc-action-economy-v1",
    "title": "arc-action-economy-v1",
    "code_file": "arc-action-economy-v1.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "true",
    "enable_gpu": "false",
    "enable_internet": "false",
    "competition_sources": ["arc-prize-2026-arc-agi-3"],
    "dataset_sources": [],
    "kernel_sources": [],
}
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print("wrote", out / "arc-action-economy-v1.ipynb",
      f"({sum(len(c) for c in [CELL0] + pkg_cells + [CELL_V0, CELL_AGENT, CELL_RUN, CELL_DUMMY]) // 1024} KB of cells)")
