"""Level-up recipe reuse: for each level-up in a run, take the executed sequence that produced it (action families, from the
level-up prompt's "Executed actions" line) and measure how much the FIRST 3 executed sequences on the next level reuse it
(family overlap), whether the next level was completed, and how many prompts that took. usage: recipe_reuse.py LABEL=DIR ..."""
import json, re, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from stall_inventory import parse_turns
fam = lambda names: [n.split("(", 1)[0] for n in names]

def main():
    for arg in sys.argv[1:]:
        label, d = arg.split("=", 1); b = json.load(open(Path(d) / "benchmark.json")); ov, nxt, gaps, n_lu = [], [], [], 0
        for gr in b["game_runs"]:
            k = int(re.search(r"_p(\d+)\.html$", gr["solver_analysis_html"]).group(1)); tx = Path(d) / "transcripts" / f"{gr['game_id']}_p{k}.txt"
            if not tx.exists(): continue
            turns = parse_turns(tx.read_text(errors="replace")); first = next((x for x in turns if x["step"] is not None), None)
            if not first: continue
            maxlv = first["level"] or 0; prev = first["step"] or 0; lus = []
            for i, x in enumerate(turns[1:], start=1):
                step = x["step"] if x["step"] is not None else prev; fresh = step > prev; lvl = x["level"] or 0
                if lvl > maxlv: maxlv = lvl; lus.append((i, fam(x["names"])))
                prev = step
            exec_idx = [i for i, x in enumerate(turns) if x["names"] and (x["step"] or 0) > 0]
            for j, (i, recipe) in enumerate(lus):
                if not recipe: continue
                n_lu += 1; after = [turns[t]["names"] for t in exec_idx if t > i][:3]; rec = set(recipe)
                o = max((len(rec & set(fam(a))) / len(rec) for a in after), default=0.0); ov.append(o)
                done = j + 1 < len(lus); nxt.append(done)
                if done: gaps.append(lus[j + 1][0] - i)
        f = lambda xs: f"{st.mean(xs):.2f}" if xs else "n/a"
        print(f"{label}: level-ups with a recipe {n_lu} | mean family overlap of the next 3 sequences with the recipe {f(ov)} | next level completed {sum(nxt)}/{len(nxt)} | prompts to next level median {st.median(gaps) if gaps else 'n/a'}")

if __name__ == "__main__": main()
