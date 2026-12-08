"""Aggregate results/*.json experiment cells into the H1 comparison report.

Usage: uv run python scripts/analyze_cells.py [glob_filter]

Reports probe-step fidelity via the shared metrics module (F3: raw accuracy
is uninterpretable without the base rate), plus the disagreement the policy
actually acted on and the board-change rate.
"""

import json
import pathlib
import sys
from collections import defaultdict

sys.path.insert(0, "src")

from arc_action_economy.metrics import direction_metrics

pattern = sys.argv[1] if len(sys.argv) > 1 else "*.json"
cells = [json.loads(p.read_text()) for p in sorted(pathlib.Path("results").glob(pattern))]
if not cells:
    sys.exit("no cells found")

groups: dict[tuple, list[dict]] = defaultdict(list)
for c in cells:
    groups[(c["game"], c["model"], c["k"], c["policy"])].append(c)


def probe_pairs(cell):
    return [
        (t["predicted_changed"], t["actual_changed"])
        for t in cell["trace"]
        if t.get("probe_step") and t["direction_correct"] is not None
    ]


def policy_disagreement(cell):
    vals = [
        t["chosen_disagreement"]
        for t in cell["trace"]
        if not t.get("probe_step") and t["chosen_disagreement"] is not None
    ]
    return sum(vals) / len(vals) if vals else None


summary: dict[tuple, dict] = {}

for key, group in sorted(groups.items()):
    game, model, k, policy = key
    print(f"\n=== {game} | {model} | K={k} | {policy} | seeds={len(group)} ===")
    pooled: list[tuple[bool, bool]] = []
    per_seed_lift, per_seed_dis = [], []
    for c in sorted(group, key=lambda c: c["seed"]):
        pairs = probe_pairs(c)
        pooled += pairs
        m = direction_metrics(pairs)
        dis = policy_disagreement(c)
        per_seed_lift.append(m.get("lift"))
        per_seed_dis.append(dis)
        print(
            f"  seed={c['seed']}: probe n={m['n']} acc={m.get('accuracy')} "
            f"(trivial={m.get('trivial_baseline')}, lift={m.get('lift'):+.3f}) "
            f"bal_acc={m.get('balanced_accuracy')} mcc={m.get('mcc')} | "
            f"policy_disagreement={dis and round(dis, 3)} levels={c['levels_completed']}"
        )
    pm = direction_metrics(pooled)
    lifts = [v for v in per_seed_lift if v is not None]
    mean_lift = sum(lifts) / len(lifts) if lifts else None
    sd = (sum((v - mean_lift) ** 2 for v in lifts) / len(lifts)) ** 0.5 if lifts else None
    diss = [v for v in per_seed_dis if v is not None]
    summary[key] = {
        "pooled": pm,
        "mean_lift": mean_lift,
        "sd_lift": sd,
        "mean_disagreement": sum(diss) / len(diss) if diss else None,
    }
    print(
        f"  -> POOLED n={pm['n']} acc={pm['accuracy']} trivial={pm['trivial_baseline']} "
        f"lift={pm['lift']:+.3f} bal_acc={pm['balanced_accuracy']} mcc={pm['mcc']} "
        f"| per-seed lift {mean_lift:+.3f} ± {sd:.3f}"
    )
    print(f"     confusion={pm['confusion']}")

# --- capability ladder view (H1 axis): fidelity per rung ---
print("\n=== capability ladder (pooled probe-step fidelity per model) ===")
by_model: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
for (game, model, k, policy), group in groups.items():
    for c in group:
        by_model[model] += probe_pairs(c)
for model, pairs in sorted(by_model.items(), key=lambda kv: -direction_metrics(kv[1])["mcc"]):
    m = direction_metrics(pairs)
    print(
        f"  {model:16s} n={m['n']:3d} acc={m['accuracy']:.3f} trivial={m['trivial_baseline']:.3f} "
        f"lift={m['lift']:+.3f} bal_acc={m['balanced_accuracy']} mcc={m['mcc']:+.3f}"
    )

# --- policy comparison per (game, model, k) ---
print("\n=== policy comparison (pooled probe-step lift over trivial baseline) ===")
by_cfg: dict[tuple, dict[str, float]] = defaultdict(dict)
for (game, model, k, policy), s in summary.items():
    if s["pooled"].get("n"):
        by_cfg[(game, model, k)][policy] = s["pooled"]["lift"]
for cfg, pol in sorted(by_cfg.items()):
    if {"infogain", "heuristic"} <= pol.keys():
        print(
            f"  {cfg}: infogain={pol['infogain']:+.3f} heuristic={pol['heuristic']:+.3f} "
            f"delta={pol['infogain'] - pol['heuristic']:+.3f}"
        )
    else:
        print(f"  {cfg}: incomplete pair {dict(pol)}")
