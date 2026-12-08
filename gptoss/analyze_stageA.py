"""Step 2 Stage A analysis - mechanical implementation of gptoss/PREREG.md + PREREG_v2_amendment.md + PREREG_v3_amendment.md
(written before any data from the amended arm).

T = gpt-oss eval run (25 public games x 3 passes). C = the 4 faithful-Duck control passes (gate p0, ctrl3 p0-p2).
S = mean over the 25 games of (mean T score - mean C score). Within-game permutation, 20,000 draws, seed 0 -
the identical test used in xgpt/analyze.py (loader, statistic and permutation copied verbatim).

Verdict, in order:
  INVALID  if any validity gate fails (fix infrastructure only, re-push the same frozen notebook)
  HARM     if S <= -0.62 and harm-tail p < 0.05  -> STOP, no submission
  PROCEED  otherwise -> Stage B (hidden leaderboard). Stage A alone is never a demonstrated improvement.
usage: analyze_stageA.py TREATMENT_OUTPUT_DIR [--no-banner-check] [--json OUT]
"""
import json, random, re, sys
from collections import Counter
from pathlib import Path
from statistics import mean

DH = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/duck-harness")
CONTROL = [(DH / "kaggle_gate/output", {0}), (DH / "kaggle_ctrl3/output", {0, 1, 2})]
N_PERM = 20000
HARM_BAR = -0.62
BANNERS = ("STEP2 GPTOSS ACTIVE: True", "STEP2 TEXT-ONLY: True")
QWEN_TEXT_ONLY_STOP_RATE = 0.009  # Kaggle ctrl3, recorded before Stage A
# AMENDMENT v3: a timeout is model behaviour under Duck's 900 s deadline; only non-timeout failures are
# infrastructure rejecting the agent. Control server-side rate is 0.00/run, so the operative bound is 0.5.
TIMEOUT_ERR = re.compile(r"request_error: [^\n]*(?:Read timed out|HTTPConnectionPool)")
SERVER_ERR_FLOOR = 0.5


# ---- copied verbatim from xgpt/analyze.py (identical loader, statistic, permutation) ----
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
                        "levels": int(gr["levels_completed"] or 0), "fmt": fmt, "req_err": txt.count("request_error"),
                        "timeout_err": len(TIMEOUT_ERR.findall(txt)),
                        "server_err": txt.count("request_error") - len(TIMEOUT_ERR.findall(txt))})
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
# ---- end verbatim ----


def transcript_metrics(d):
    """Pre-declared, non-gating diagnostics per run directory."""
    tot = stop0 = unknown = empty_code = 0; tokens = []
    for f in sorted((Path(d) / "transcripts").glob("*_p*.txt")):
        t = f.read_text(encoding="utf-8", errors="replace")
        metas = re.findall(r"\[MODEL RESPONSE META\]\n(.*?)(?=\n\[[A-Z])", t, flags=re.S)
        tot += len(metas)
        stop0 += sum(1 for m in metas if "finish_reason: stop" in m and re.search(r"tool_call_count: 0", m))
        unknown += t.count("Unknown tool")
        empty_code += t.count("python requires a non-empty `code` string")
    for gr in json.load(open(Path(d) / "benchmark.json"))["game_runs"]:
        m = re.search(r"tokens=(\d+)", gr.get("solver_note") or "")
        if m:
            tokens.append(int(m.group(1)))
    return {"responses": tot, "text_only_stop_rate": (stop0 / tot) if tot else None, "unknown_tool": unknown,
            "empty_code_calls": empty_code, "tokens_per_run": mean(tokens) if tokens else None}


def validity(d, banner_check=True):
    b = json.load(open(Path(d) / "benchmark.json")); grs = b["game_runs"]
    passes = Counter(int(re.search(r"_p(\d+)\.html$", g["solver_analysis_html"]).group(1)) for g in grs)
    per_game = Counter(g["game_id"].split("-")[0] for g in grs)
    states = Counter(g.get("state") for g in grs)
    crashed = sum(v for s, v in states.items() if s and any(k in str(s).lower() for k in ("crash", "error", "fail")))
    tx = list((Path(d) / "transcripts").glob("*_p*.txt"))
    log = next(iter(sorted(Path(d).glob("taaf-*.log"))), None)
    logtxt = log.read_text(encoding="utf-8", errors="replace") if log else ""
    gates = {
        "runs == 75": len(grs) == 75,
        "passes {0,1,2} x 25": dict(passes) == {0: 25, 1: 25, 2: 25},
        "every game has 3 passes": len(per_game) == 25 and set(per_game.values()) == {3},
        "no crashed runs": crashed == 0,
        "transcripts == 75": len(tx) == 75,
    }
    if banner_check:
        for bn in BANNERS:
            gates[f"banner '{bn}'"] = bn in logtxt
        gates["banner 'VLLM HARMONY TOLERANCE ACTIVE'"] = "VLLM HARMONY TOLERANCE ACTIVE" in logtxt
    normalised = len(re.findall(r"normalized \d+ tool-call name", logtxt))
    return gates, {"states": dict(states), "adapter_normalisation_events": normalised, "log": log.name if log else None}


def main():
    args = sys.argv[1:]
    tdir = Path(args[0]); banner_check = "--no-banner-check" not in args
    out_json = args[args.index("--json") + 1] if "--json" in args else None
    gates, vinfo = validity(tdir, banner_check)
    T = by_game(runs(tdir)); C = by_game([r for d, ps in CONTROL for r in runs(d, ps)])
    # AMENDMENT v3 gate: server-side rejections only (timeouts are model behaviour: reported, not gated).
    t_srv = mean(x["server_err"] for g in T for x in T[g]); c_srv = mean(x["server_err"] for g in C for x in C[g])
    bound = max(SERVER_ERR_FLOOR, 3 * c_srv)
    gates[f"server-side rejections/run {t_srv:.2f} <= {bound:.2f} (control {c_srv:.2f})"] = t_srv <= bound
    valid = all(gates.values())
    res = {"validity_gates": gates, "validity_info": vinfo, "valid": valid}
    if set(T) != set(C):
        res["valid"] = False; gates["treatment games == control games"] = False
    if res["valid"] or not banner_check:
        S, p_improve, p_harm = perm(T, C, "score")
        deltas = {g: mean(x["score"] for x in T[g]) - mean(x["score"] for x in C[g]) for g in C}
        logo = min(mean(deltas[h] for h in C if h != g) for g in C)
        L, pL, _ = perm(T, C, "levels")
        res.update({"S": S, "p_improve": p_improve, "p_harm": p_harm, "logo_min_S": logo,
                    "levels_per_pass_delta": L * 25, "p_levels": pL,
                    "T_bundle": mean(mean(x["score"] for x in T[g]) for g in C),
                    "C_bundle": mean(mean(x["score"] for x in C[g]) for g in C),
                    "per_game_delta": dict(sorted(deltas.items(), key=lambda kv: -kv[1])),
                    "req_err_per_run": {"T": mean(x["req_err"] for g in T for x in T[g]), "C": mean(x["req_err"] for g in C for x in C[g])},
                    "timeouts_per_run": {"T": mean(x["timeout_err"] for g in T for x in T[g]), "C": mean(x["timeout_err"] for g in C for x in C[g])},
                    "server_err_per_run": {"T": t_srv, "C": c_srv},
                    "fmt_per_run": {"T": mean(x["fmt"] for g in T for x in T[g]), "C": mean(x["fmt"] for g in C for x in C[g])},
                    "diagnostics_T": transcript_metrics(tdir),
                    "qwen_text_only_stop_rate_reference": QWEN_TEXT_ONLY_STOP_RATE})
    if not res["valid"]:
        verdict = "INVALID"
    elif res["S"] <= HARM_BAR and res["p_harm"] < 0.05:
        verdict = "HARM"
    else:
        verdict = "PROCEED"
    res["verdict"] = verdict
    for k, v in gates.items():
        print(("  OK   " if v else "  FAIL ") + k)
    if "S" in res:
        print(f"T bundle {res['T_bundle']:.3f} vs C bundle {res['C_bundle']:.3f} | S={res['S']:+.3f} p_improve={res['p_improve']:.4f} "
              f"p_harm={res['p_harm']:.4f} LOGO_min_S={res['logo_min_S']:+.3f} | levels/pass delta {res['levels_per_pass_delta']:+.2f}")
        dT = res["diagnostics_T"]
        print(f"diagnostics T: text-only stop rate {dT['text_only_stop_rate']} (Qwen ref {QWEN_TEXT_ONLY_STOP_RATE}) | unknown_tool {dT['unknown_tool']} "
              f"| empty_code {dT['empty_code_calls']} | tokens/run {dT['tokens_per_run']} | req_err/run {res['req_err_per_run']} | fmt/run {res['fmt_per_run']}")
    print(f"VERDICT: {verdict}")
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
