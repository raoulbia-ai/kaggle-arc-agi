"""Levels won per game across play runs -- the 'are we making inroads on winning levels' view.

Usage: python scripts/levels_table.py [--games ar25,lf52,...] [--runs play_nomodel,play_v3,...]
Reads results/play/<run>.json (per game: levels = completed, win_levels, actions, score).
Partial results of stopped runs can be read from a log with --log name=path.
"""
import argparse, json, os, re

DEFAULT_GAMES = "ar25,lf52,lp85,r11l,tn36,vc33"
DEFAULT_RUNS = "play_nomodel,play_v3,play_v4,goal0,goal1,fit_v2,play_v5_small"
ROW = re.compile(r"^([a-z0-9]{4})\s+(\d+)/(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)")

def from_json(path):
    d = json.load(open(path))
    return {g: (r["levels"], r["win_levels"], r["actions"], r["score"]) for g, r in d.items()}

def from_log(path):
    out = {}
    for line in open(path, errors="replace"):
        m = ROW.match(line)
        if m:
            out[m.group(1)] = (int(m.group(2)), int(m.group(3)), int(m.group(4)), float(m.group(5)))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default=DEFAULT_GAMES)
    ap.add_argument("--runs", default=DEFAULT_RUNS)
    ap.add_argument("--log", action="append", default=[], help="name=path of a (partial) run log")
    a = ap.parse_args()
    games = a.games.split(",")
    runs = []
    for r in a.runs.split(","):
        p = f"results/play/{r}.json"
        if os.path.exists(p):
            runs.append((r, from_json(p)))
    for spec in a.log:
        name, path = spec.split("=", 1)
        runs.append((name, from_log(path)))
    w = max(len(r) for r, _ in runs)
    print("levels completed (score) per game; '-' = game not in run")
    print(f"{'run':<{w}} " + " ".join(f"{g:>12}" for g in games) + "   total  score")
    for name, res in runs:
        cells, tot, sc = [], 0, 0.0
        for g in games:
            if g in res:
                lv, wl, ac, s = res[g]
                cells.append(f"{lv}/{wl} ({s:.2f})".rjust(12)); tot += lv; sc += s
            else:
                cells.append("-".rjust(12))
        print(f"{name:<{w}} " + " ".join(cells) + f"   {tot:>5}  {sc:.2f}")

if __name__ == "__main__":
    main()
