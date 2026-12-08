"""Kaggle GPU probe (runs in the visible save-run, no submission slot).
Loads the model from the dataset, plays one game offline with the real
explore -> train -> play loop and prints phase timings + device info."""
import os, sys, time
IN = os.getenv("ARC_IN", "/kaggle/input/datasets/raoulbiagioni/arc-action-economy-assets")
COMP = os.getenv("ARC_COMP", "/kaggle/input/competitions/arc-prize-2026-arc-agi-3")
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["ENVIRONMENTS_DIR"] = f"{COMP}/environment_files"
sys.path.insert(0, os.getenv("ARC_AE_PKG", "/kaggle/working/pkg"))
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE",
      "| torch", torch.__version__, flush=True)
from arc_agi import Arcade, OperationMode
from arc_action_economy.agent_play import PlayAgent
GAMES = os.getenv("ARC_PROBE_GAMES", "re86,ar25").split(",")
BUDGET = float(os.getenv("ARC_BUDGET_S", "295"))
arc = Arcade(operation_mode=OperationMode.OFFLINE)
pre = PlayAgent.load_base(f"{IN}/qwen2.5-3b")          # once, like the submission does at import
print("GPU mem after load (GB):", round(torch.cuda.memory_allocated() / 1e9, 2), flush=True)
agent = PlayAgent(budget_s=BUDGET, model_name=f"{IN}/qwen2.5-3b", preloaded=pre)
for g in GAMES:
    card = arc.open_scorecard(tags=["gpu-probe"])
    env = arc.make(g, scorecard_id=card)          # short id works offline (play_eval does the same)
    frame = env.reset(); frames = [frame]
    agent.reset(g)
    t0 = time.monotonic(); n = 0
    while n < 1000 and time.monotonic() - t0 < BUDGET and "WIN" not in str(frame.state):
        if "GAME_OVER" in str(frame.state):
            frame = env.reset(); frames.append(frame); n += 1; continue
        action, data = agent.choose_action(frames, frame)
        frame = env.step(action, data=data); frames.append(frame); n += 1
    print(f"PROBE {g}: levels {frame.levels_completed} actions {n} secs {time.monotonic()-t0:.0f} "
          f"model_loaded {agent.model is not None} gen_cost {getattr(agent,'gen_cost',None)} "
          f"peak_mem_GB {torch.cuda.max_memory_allocated()/1e9:.1f}", flush=True)
    arc.close_scorecard(card)
print("PROBE DONE", flush=True)
