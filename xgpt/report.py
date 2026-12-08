"""xgpt final report: FINAL_REPORT.md + journal append (the 11 pre-agreed items)."""
import hashlib, json
from pathlib import Path
from statistics import mean

XG = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/xgpt")
JOURNAL = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/docs/journal.md")


def jl(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip().startswith("{")] if p.exists() else []


def main():
    r = json.loads((XG / "results.json").read_text())
    fz = json.loads((XG / "frozen_config.json").read_text())
    man = json.loads((XG / "data/manifest.json").read_text())
    st = json.loads((XG / "overnight_status.json").read_text())
    ok_hash = {f: hashlib.sha256((XG / "data" / f).read_bytes()).hexdigest() == fz["data_sha256"][f] for f in fz["data_sha256"]}
    L = []
    L.append(f"## {st.get('updated', '')[:10]} — xgpt RESULT (cross-game post-training): {r['verdict']}")
    L.append("1. Dataset/fold integrity: " + f"{man['stats']['examples']} examples from {man['stats']['completed_levels']} completed levels "
             f"(fold A {man['stats'].get('examples_foldA')} ex / B {man['stats'].get('examples_foldB')} ex); hashes match freeze: {ok_hash}; "
             f"folds A={fz['folds']['A']} B={fz['folds']['B']} (game-disjoint).")
    for f in ("A", "B"):
        lg = jl(XG / f"train_{f}/train_log.jsonl")
        d = next((x for x in lg if x.get("event") == "data"), {}); steps = [x for x in lg if x.get("event") == "step"]
        L.append(f"2{f}. Training trained-on-{f}: {d.get('examples')} examples, {d.get('tokens')} tokens, {d.get('loss_tokens')} loss tokens; "
                 f"loss {steps[0]['loss'] if steps else '?'} -> {steps[-1]['loss'] if steps else '?'} over {steps[-1]['step'] if steps else '?'} steps, "
                 f"{steps[-1]['elapsed_s'] if steps else '?'} s, {steps[-1]['tok_per_s'] if steps else '?'} tok/s.")
    L.append(f"3. Held-out gain S_H = {r['S_H']:+.3f} (one-sided p = {r['pS_H']:.4f}; harm-tail p = {r['pS_H_harm']:.4f}); "
             f"held-out levels/pass delta {r['L_H_levels_per_pass']:+.2f} (p = {r['pL_H']:.4f}).")
    L.append(f"4. In-sample gain S_T = {r['S_T']:+.3f} (p = {r['pS_T']:.4f}); in-sample levels/pass delta {r['L_T_levels_per_pass']:+.2f}.")
    L.append(f"5. Transfer ratio R = {r['R'] if r['R'] is None else round(r['R'], 3)} (condition S_H >= 0.4*max(S_T,0): "
             f"{r['S_H'] >= 0.4 * max(r['S_T'], 0)}).")
    L.append(f"6. Statistics: within-game permutation, 20,000 draws, held-out 3 vs control 4 per game; LOGO minimum S_H = {r['logo_min_S_H']:+.3f}; "
             f"runs: {r['n_runs']}.")
    rows = sorted(r["per_game"].items(), key=lambda kv: -kv[1]["d_H"])
    L.append("7. Per-game (fold, d_H held-out, d_T in-sample): " + "; ".join(f"{g} {v['fold']} {v['d_H']:+.2f}/{v['d_T']:+.2f}" for g, v in rows))
    L.append(f"8. Memorisation vs transfer: S_T {r['S_T']:+.3f} vs S_H {r['S_H']:+.3f}; per-game rho with v1 prompt redistribution = {r['rho_v1']:+.2f}; "
             f"format events/run control {r['format_events_per_run_control']:.2f} vs treatment {r['format_events_per_run_treatment']:.2f} "
             f"(flag {r['format_flag']}); request errors/run {r['req_err_per_run_control']:.2f} vs {r['req_err_per_run_treatment']:.2f}.")
    L.append(f"9. Versus faithful Duck (4 control passes): mean score control {r['control_mean']:.3f}, held-out {r['heldout_mean']:.3f}, "
             f"in-sample {r['insample_mean']:.3f}.")
    L.append(f"10. Verdict under the pre-frozen rule: **{r['verdict']}** — {r['verdict_reason']}.")
    L.append(f"11. Single highest-value next action: {r['next_action']}")
    L.append("Kaggle: " + json.dumps({k: {kk: v.get(kk) for kk in ('kernel', 'version', 'state', 'validity')} for k, v in st.get("kaggle", {}).items()}))
    txt = "\n".join(L) + "\n"
    (XG / "FINAL_REPORT.md").write_text(txt)
    with open(JOURNAL, "a") as f:
        f.write("\n" + txt)
    print(txt)


if __name__ == "__main__":
    main()
