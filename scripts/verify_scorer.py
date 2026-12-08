"""Verify the official scorer against hand-computed values (Gate 1, D1).

Checks the exact v0.9.9 semantics:
  per level : min(100 * (baseline/actions)^2, 115) if completed, else 0
  per game  : level-index-weighted (1-indexed) average,
              capped at (weighted fraction of completed levels) * 100
"""

from arc_agi.scorecard import EnvironmentScoreCalculator


def hand_game_score(levels: list[tuple[bool, int, int]]) -> float:
    total = weights = max_w = 0.0
    for i, (completed, actions, baseline) in enumerate(levels, start=1):
        s = min(100 * (baseline / actions) ** 2, 115.0) if completed and actions else 0.0
        total += s * i
        weights += i
        if s > 0:
            max_w += i
    return min(total / weights, max_w / weights * 100)


CASES = {
    "matches human exactly": [(True, 22, 22), (True, 123, 123)],
    "2x human actions -> 25 per level": [(True, 44, 22), (True, 246, 123)],
    "beats human (cap 115 applies)": [(True, 11, 22), (True, 61, 123)],
    "partial completion": [(True, 22, 22), (False, 500, 123), (True, 73, 73)],
    "all failed": [(False, 135, 22), (False, 0, 123)],
}

all_ok = True
for name, levels in CASES.items():
    calc = EnvironmentScoreCalculator(id="test")
    for i, (completed, actions, baseline) in enumerate(levels, start=1):
        calc.add_level(i, completed, actions, baseline)
    official = calc.to_score().score
    expected = hand_game_score(levels)
    ok = abs(official - expected) < 1e-9
    all_ok &= ok
    print(f"{'OK ' if ok else 'FAIL'} {name}: official={official:.4f} hand={expected:.4f}")

print("\nScorer verification:", "PASSED" if all_ok else "FAILED")
