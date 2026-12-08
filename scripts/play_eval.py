"""Local play evaluation with the official scorer (step 2d, gate G6).

Drives the offline engine directly (the starter kit's Agent/Swarm classes only
exist inside the Kaggle template) and scores each game with the engine's own
scorecard -- the same EnvironmentScoreCalculator the competition uses
(verify_scorer.py checks its semantics).

An agent is any object with:
    reset(game_id)                                   -> None
    choose_action(frames, latest_frame) -> (GameAction, data_dict_or_None)
    is_done(frames, latest_frame)                     -> bool

Usage:
  python scripts/play_eval.py --agent baseline|play [--games all|re86,ar25] [--max-actions 1000] [--tag x]
Writes results/play/<tag>.json and prints per-game levels, actions, score, seconds.
"""

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, "src")
sys.path.insert(0, "submission")

from arc_agi import Arcade, OperationMode

ap = argparse.ArgumentParser()
ap.add_argument("--agent", default="baseline")
ap.add_argument("--games", default="all")
ap.add_argument("--max-actions", type=int, default=1000)
ap.add_argument("--budget-s", type=float, default=None, help="wall-clock cap per game; exceeding it ends the game")
ap.add_argument("--tag", default=None)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
import os as _os
DUMP = _os.getenv("ARC_DUMP_LEVELUPS")   # directory: dump frames around every level-up

PUBLIC = "ar25 bp35 cd82 cn04 dc22 ft09 g50t ka59 lf52 lp85 ls20 m0r0 r11l re86 s5i5 sb26 sc25 sk48 sp80 su15 tn36 tr87 tu93 vc33 wa30".split()
games = PUBLIC if a.games == "all" else a.games.split(",")


def make_agent(name):
    if name == "baseline":
        from baseline_agent_adapter import BaselineAgent
        return BaselineAgent()
    if name == "play":
        from arc_action_economy.agent_play import PlayAgent
        return PlayAgent(budget_s=a.budget_s)
    if name == "nav":
        from arc_action_economy.nav_agent import NavAgent
        return NavAgent(seed=a.seed)
    if name == "goal":
        from arc_action_economy.goal_agent import GoalAgent
        return GoalAgent(seed=a.seed)
    if name == "lnx":
        from arc_action_economy.lnx_agent import LNXAgent
        return LNXAgent(seed=a.seed)
    if name == "lnx5":
        from arc_action_economy.lnx5_agent import LNX5Agent
        return LNX5Agent(seed=a.seed)
    raise SystemExit(f"unknown agent {name}")


arc = Arcade(operation_mode=OperationMode.OFFLINE)
agent = make_agent(a.agent)
rows = {}
print(f"{'game':6} {'levels':>7} {'actions':>8} {'score':>7} {'secs':>6}  state")
for g in games:
    card_id = arc.open_scorecard(tags=[f"play_eval-{a.agent}"])
    env = arc.make(g, scorecard_id=card_id)
    frame = env.reset()
    frames = [frame]
    agent.reset(g)
    t0 = time.monotonic()
    n = 0
    while n < a.max_actions:
        if a.budget_s and time.monotonic() - t0 > a.budget_s:
            break
        state = str(frame.state)
        if "WIN" in state:
            break
        if "GAME_OVER" in state:
            frame = env.reset()
            frames.append(frame)
            n += 1
            continue
        if agent.is_done(frames, frame):
            break
        action, data = agent.choose_action(frames, frame)
        frame = env.step(action, data=data)
        frames.append(frame)
        n += 1
        if DUMP and frame.levels_completed > frames[-2].levels_completed:
            # 2026-08-30 goal probe: what did the board look like right before a level completed?
            from arc_action_economy.probe_dump import dump_levelup
            dump_levelup(g, frames[-6:], action, n, DUMP)
    secs = time.monotonic() - t0
    if getattr(agent, "lnx_log", None) is not None and a.agent in ("lnx", "lnx5"):
        import json as _json
        pathlib.Path("results/lnx").mkdir(parents=True, exist_ok=True)
        pathlib.Path(f"results/lnx/{a.tag or 'lnx'}_{g}.json").write_text(_json.dumps(
            {"log": agent.lnx_log, "actions": agent.lnx_actions,
             "levelups": getattr(agent, "lnx_levelups", []),
             "consults_deferred": getattr(agent, "lnx_deferred", 0),
             "replays_rejected": getattr(agent, "lnx_rejected", 0)}))
    if getattr(agent, "trace", None) and a.agent in ("nav", "goal", "lnx", "lnx5"):
        import json as _json
        pathlib.Path("results/nav").mkdir(exist_ok=True)
        pathlib.Path(f"results/nav/{a.tag or 'nav'}_{g}_s{a.seed}.json").write_text(_json.dumps(agent.trace))
    if getattr(getattr(agent, "fit", None), "trace", None):
        import json as _json
        pathlib.Path(f"results/goal_probe/trace_{g}.json").write_text(_json.dumps(agent.fit.trace))
        print(f"[trace] {len(agent.fit.trace)} click transitions -> results/goal_probe/trace_{g}.json", flush=True)
    card = arc.close_scorecard(card_id)
    score, baseline_actions, level_actions = None, None, None
    try:
        d = card.model_dump() if hasattr(card, "model_dump") else card
        runs = [r for e in d.get("environments", []) if g in str(e.get("id")) for r in e.get("runs", [])]
        if runs:
            last = runs[-1]
            score = last.get("score")
            baseline_actions = last.get("level_baseline_actions")
            level_actions = last.get("level_actions")
    except Exception as e:                                   # noqa: BLE001
        print(f"  (scorecard parse failed: {e})")
    rows[g] = {"levels": frame.levels_completed, "win_levels": getattr(frame, "win_levels", None),
               "actions": n, "score": score, "seconds": secs, "state": str(frame.state),
               "level_actions": level_actions, "human_baseline_actions": baseline_actions}
    print(f"{g:6} {frame.levels_completed:>3}/{getattr(frame, 'win_levels', '?'):<3} {n:8d} "
          f"{(score if score is not None else float('nan')):7.2f} {secs:6.1f}  {str(frame.state).split('.')[-1]}")

out = pathlib.Path(f"results/play/{a.tag or a.agent}.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows, indent=1))
scores = [r["score"] for r in rows.values() if r["score"] is not None]
print(f"\nmean score over {len(scores)} games: {sum(scores)/len(scores) if scores else float('nan'):.2f} | "
      f"levels {sum(r['levels'] for r in rows.values())} | written to {out}")
