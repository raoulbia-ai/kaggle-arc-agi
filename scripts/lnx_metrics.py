"""Behavioural metrics for the LNX A/B arms (2026-09-05 mandate).

Reads results/lnx/<tag>_<game>.json dumps (per-action [step, sig, grid_hash,
level] + consult log) and prints per-arm, per-game:
  uniq100     unique action signatures in the first 100 actions
  H(chan)     Shannon entropy (bits) over action channels, whole run
  cover       unique grid hashes seen (state coverage)
  trans       unique (hash, sig, hash') transitions
  rep%        fraction of actions repeating the previous (state, action) pair
  revisit%    fraction of steps landing on an already-seen grid hash
  lvl@        step of first level-up (- if none)
  consults    LLM consultations (executed directive actions)

Usage: python scripts/lnx_metrics.py <tag> [tag...]   (games inferred)
"""
import collections
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent / "results" / "lnx"


def metrics(d):
    acts = d["actions"]
    sigs = [tuple(a[1]) for a in acts]
    hashes = [a[2] for a in acts]
    levels = [a[3] for a in acts]
    uniq100 = len(set(sigs[:100]))
    chan = collections.Counter("c" if s[0] == "c" else s[1] for s in sigs)
    n = sum(chan.values())
    H = -sum(c / n * math.log2(c / n) for c in chan.values()) if n else 0.0
    cover = len(set(hashes))
    trans = len(set(zip(hashes, sigs, hashes[1:] + [None])))
    rep = sum(1 for i in range(1, len(acts))
              if sigs[i] == sigs[i - 1] and hashes[i] == hashes[i - 1]) / max(1, len(acts) - 1)
    seen, revis = set(), 0
    for h in hashes:
        revis += h in seen
        seen.add(h)
    lvl_at = next((acts[i][0] for i in range(1, len(levels)) if levels[i] > levels[i - 1]), None)
    log = d.get("log", [])
    executed = sum(len(r.get("outcomes", [])) for r in log)
    return dict(uniq100=uniq100, H=H, cover=cover, trans=trans, rep=rep,
                revisit=revis / max(1, len(hashes)), lvl_at=lvl_at,
                consults=len(log), executed=executed, n=len(acts))


print(f"{'arm':22} {'game':6} {'n':>5} {'uniq100':>7} {'H(chan)':>7} {'cover':>6} {'trans':>6} "
      f"{'rep%':>5} {'revisit%':>8} {'lvl@':>6} {'consults':>8}")
for tag in sys.argv[1:]:
    for f in sorted(ROOT.glob(f"{tag}_*.json")):
        game = f.stem[len(tag) + 1:]
        m = metrics(json.loads(f.read_text()))
        print(f"{tag:22} {game:6} {m['n']:>5} {m['uniq100']:>7} {m['H']:>7.2f} {m['cover']:>6} "
              f"{m['trans']:>6} {m['rep'] * 100:>4.1f} {m['revisit'] * 100:>7.1f} "
              f"{str(m['lvl_at'] or '-'):>6} {m['consults']:>4}/{m['executed']:>3}")
