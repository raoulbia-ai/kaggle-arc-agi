"""Download all public ARC-AGI-3 game sources into ./environment_files/.

Run once in NORMAL mode (network required); afterwards everything runs
with OPERATION_MODE=OFFLINE.
"""

from arc_agi import Arcade

arc = Arcade()
envs = arc.get_environments()
print(f"{len(envs)} environments listed by API")

ok, failed = [], []
for e in envs:
    try:
        arc.make(e.game_id)  # side effect: downloads game source if not cached
        ok.append(e.game_id)
        print(f"  downloaded {e.game_id}")
    except Exception as exc:
        failed.append((e.game_id, exc))
        print(f"  FAILED {e.game_id}: {exc}")

print(f"\n{len(ok)} downloaded, {len(failed)} failed")
