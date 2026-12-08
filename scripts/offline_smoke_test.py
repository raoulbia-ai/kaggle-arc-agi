"""Gate 1 smoke test: run a random agent fully offline on one game.

Must be run with OPERATION_MODE=OFFLINE. Proves episodes run with zero
network dependency and that recordings + scorecards work locally.
"""

import random

from arc_agi import Arcade, OperationMode
from arcengine.enums import GameAction

GAME = "ls20"
MAX_ACTIONS = 200

arc = Arcade(operation_mode=OperationMode.OFFLINE)
envs = arc.get_environments()
print(f"offline environments found: {len(envs)}")

scorecard_id = arc.open_scorecard(tags=["gate1-smoke"])
env = arc.make(GAME, scorecard_id=scorecard_id, save_recording=True)
frame = env.reset()
print(f"game={frame.game_id} state={frame.state} available={frame.available_actions}")

rng = random.Random(0)
actions_taken = 0
for _ in range(MAX_ACTIONS):
    candidates = [a for a in frame.available_actions if a != GameAction.RESET] or [
        GameAction.ACTION1
    ]
    action = rng.choice(candidates)
    data = (
        {"x": rng.randrange(64), "y": rng.randrange(64)}
        if action == GameAction.ACTION6
        else None
    )
    frame = env.step(action, data=data)
    actions_taken += 1
    if str(frame.state) not in ("GameState.NOT_FINISHED", "NOT_FINISHED"):
        break

print(
    f"actions={actions_taken} final_state={frame.state} "
    f"levels_completed={frame.levels_completed}/{frame.win_levels}"
)

card = arc.close_scorecard(scorecard_id)
print(f"scorecard: {card}")
