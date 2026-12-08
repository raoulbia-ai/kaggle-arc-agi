"""xgpt pre-registered analysis (frozen 2026-09-10 before training). Mechanical verdict.

Adapter trA is trained on fold-A games: its fold-B runs are HELD-OUT, its fold-A runs IN-SAMPLE.
Adapter trB symmetric. Control = 4 faithful passes (gate p0, ctrl3 p0-p2).
S_H = mean over 25 games of (mean held-out score - mean control score); S_T same for in-sample.
Test: within-game permutation (held-out 3 vs control 4), 20,000 Monte-Carlo permutations.
"""
import json, random, re, sys
from pathlib import Path
from statistics import mean

DH = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/duck-harness")
XG = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/xgpt")
CONTROL = [(DH / "kaggle_gate/output", {0}), (DH / "kaggle_ctrl3/output", {0, 1, 2})]
V1 = DH / "kaggle_treat/output"
FOLDS = json.loads((XG / "data/folds.json").read_text())
N_PERM = 20000


def runs(d, passes=None):
    b = json.load(open(Path(d) / "benchmark.json")); out = []
    for gr in b["game_runs"]:
        k = int(re.search(r"_p(\d+)\.html$", gr["solver_analysis_html"]).group(1))
        if passes is None or k in passes:
            t = Path(d) / "transcripts" / f"{gr['game_id']}_p{k}.txt"
            txt = t.read_text(encoding="utf-8", errors="replace") if t.exists() else ""
            fmt = (txt.count("tool_calls_recovered_from_markup: yes") + txt.count("malformed_argument_errors")
                   + txt.count("No action(...) call was captured"))
            out.append({"game": gr["game_id"].split("-")[0], "pass": k, "score": float(gr["final_score"] or 0.0),
                        "levels": int(gr["levels_completed"] or 0), "fmt": fmt, "req_err": txt.count("request_error")})
    return out


def by_game(rs):
    d = {}
    for r in rs:
        d.setdefault(r["game"], []).append(r)
    return d


def stat(T, C, key):
    return mean(mean(x[key] for x in T[g]) - mean(x[key] for x in C[g]) for g in C)


def perm(T, C, key, seed=0):
    rnd = random.Random(seed); obs = stat(T, C, key); ge = le = 0
    pools = {g: ([x[key] for x in T[g]] + [x[key] for x in C[g]], len(T[g])) for g in C}
    for _ in range(N_PERM):
        s = []
        for g, (vals, nt) in pools.items():
            v = vals[:]; rnd.shuffle(v); s.append(mean(v[:nt]) - mean(v[nt:]))
        m = mean(s); ge += m >= obs - 1e-12; le += m <= obs + 1e-12
    return obs, (ge + 1) / (N_PERM + 1), (le + 1) / (N_PERM + 1)


def spearman(a, b):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = rank(a), rank(b); ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else 0.0


def verdict(r):
    if r["pS_H_harm"] < 0.05:
        return "KILL", "harm: held-out score significantly below control"
    if r["S_T"] >= 0.75 and (r["S_H"] / r["S_T"]) < 0.2:
        return "KILL", "memorisation signature (S_T >= 0.75, R < 0.2) = old branch 2 failure"
    tc = r["S_H"] >= 0.4 * max(r["S_T"], 0.0)
    if r["S_H"] >= 0.75 and r["pS_H"] < 0.05 and r["logo_min_S_H"] > 0.4 and tc:
        if r["rho_v1"] >= 0.6:
            return "PIVOT", "breakthrough-size effect capped: per-game deltas track v1 prompt redistribution (rho >= 0.6)"
        if r["format_flag"]:
            return "PIVOT", "breakthrough-size effect capped: explained by format-failure reduction"
        return "BREAKTHROUGH", "S_H >= 0.75, p < 0.05, robust to dropping any game, transfer ratio holds"
    if r["S_H"] >= 0.25 and r["pS_H"] < 0.2 and tc:
        return "PIVOT", "positive transfer below breakthrough bar"
    return "KILL", "no held-out gain meeting the PIVOT bar"


NEXT = {"BREAKTHROUGH": "Build the generated-game data loop (programmatic arcengine games -> verified completions -> "
                        "iterated LoRA rounds) and submit the tuned model to Kaggle.",
        "PIVOT": "Re-run this exact protocol with a generated-game corpus added to training (the scaling test); no design changes.",
        "KILL": "Stop capability research; submit the faithful June-Duck notebook as the floor and decide on the programme's endgame."}


def main(eval_A, eval_B):
    C = by_game([x for d, ps in CONTROL for x in runs(d, ps)])
    A = by_game(runs(eval_A)); B = by_game(runs(eval_B))
    games = sorted(C)
    fold = {g: ("A" if g in FOLDS["A"] else "B") for g in games}
    H = {g: (B[g] if fold[g] == "A" else A[g]) for g in games}
    T = {g: (A[g] if fold[g] == "A" else B[g]) for g in games}
    S_H, pH, pHh = perm(H, C, "score"); S_T, pT, _ = perm(T, C, "score", seed=1)
    L_H, pLH, _ = perm(H, C, "levels", seed=2); L_T = stat(T, C, "levels")
    d_H = {g: mean(x["score"] for x in H[g]) - mean(x["score"] for x in C[g]) for g in games}
    d_T = {g: mean(x["score"] for x in T[g]) - mean(x["score"] for x in C[g]) for g in games}
    logo = min(mean(d_H[h] for h in games if h != g) for g in games)
    v1 = by_game(runs(V1))
    d_v1 = {g: mean(x["score"] for x in v1[g]) - mean(x["score"] for x in C[g]) for g in games}
    rho = spearman([d_H[g] for g in games], [d_v1[g] for g in games])
    fmt_c = mean(x["fmt"] for g in games for x in C[g]); fmt_t = mean(x["fmt"] for g in games for x in H[g] + T[g])
    r = {"S_H": S_H, "pS_H": pH, "pS_H_harm": pHh, "S_T": S_T, "pS_T": pT, "R": (S_H / S_T) if S_T else None,
         "L_H_levels_per_pass": L_H * 25, "pL_H": pLH, "L_T_levels_per_pass": L_T * 25, "logo_min_S_H": logo,
         "rho_v1": rho, "format_events_per_run_control": fmt_c, "format_events_per_run_treatment": fmt_t,
         "format_flag": (fmt_c - fmt_t) >= 1.0,
         "req_err_per_run_control": mean(x["req_err"] for g in games for x in C[g]),
         "req_err_per_run_treatment": mean(x["req_err"] for g in games for x in H[g] + T[g]),
         "control_mean": mean(x["score"] for g in games for x in C[g]),
         "heldout_mean": mean(x["score"] for g in games for x in H[g]),
         "insample_mean": mean(x["score"] for g in games for x in T[g]),
         "per_game": {g: {"fold": fold[g], "control": [x["score"] for x in C[g]], "heldout": [x["score"] for x in H[g]],
                          "insample": [x["score"] for x in T[g]], "d_H": d_H[g], "d_T": d_T[g],
                          "lv_control": [x["levels"] for x in C[g]], "lv_heldout": [x["levels"] for x in H[g]],
                          "lv_insample": [x["levels"] for x in T[g]]} for g in games},
         "n_runs": {"control": sum(len(C[g]) for g in games), "heldout": sum(len(H[g]) for g in games),
                    "insample": sum(len(T[g]) for g in games)}}
    v, why = verdict(r); r["verdict"] = v; r["verdict_reason"] = why; r["next_action"] = NEXT[v]
    (XG / "results.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "per_game"}, indent=1))
    return r


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
