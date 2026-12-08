# F53 generalisation-audit frozen game list (2026-08-31)

Frozen BEFORE any run results were read. Selection rule (pre-declared):

- all 5 public games never loaded by any line of work in this project
  (not GoalAgent dev, not F49 dynamics screen, not sweep lanes, not the
  2026-08 prediction line): **cd82, lf52, sb26, sc25, sp80**
- plus the first two F49-screen-only games alphabetically that were never
  sweep lanes (screened observationally for determinism only; no mechanisms
  banked from them): **dc22, ft09**

Full ids: cd82-fb555c5d, dc22-fdcac232, ft09-0d8bbf25, lf52-271a04aa,
sb26-7fbdac44, sc25-635fd71a, sp80-589a99af

Subjects:
- A = frozen v5 GoalAgent (ae778c2 lineage, adapter 0023858, seed 0,
  MAX_ACTIONS=1000), unmodified, through the real ARC-AGI-3-Agents framework
  + competition-mode offline gateway (same harness as the F52 equivalence).
- B = frozen v0 clicker (my_agent_v0.py, byte-identical), capped at
  MAX_ACTIONS=1000 via a harness-registry subclass (the scored 0.09 v0 ran
  uncapped under the Kaggle swarm wall-clock — recorded difference).

No game may be replaced after seeing outcomes. No agent modification.
