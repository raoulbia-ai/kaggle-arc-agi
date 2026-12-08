"""For games Duck never completes a level on, extract the agent's own END-OF-RUN world model (the persisted working
world model the harness feeds back each turn) from every pass, plus what it tried: action-name histogram, distinct click
cells, deaths, no-action share. This is the raw material for a per-game failure taxonomy (goal misread / mechanics never
found / perception / loops). usage: never_solved_beliefs.py GAME4 [GAME4...] --dirs OUT_DIR ..."""
import json, re, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from stall_inventory import parse_turns


def last_world_model(t):
    """Prefer the harness-carried block ('Working world model carried from earlier turns:'); fall back to the
    last assistant message that states a world model."""
    blocks = re.findall(r"\[USER PROMPT\]\n(.*?)(?=\n\[[A-Z])", t, flags=re.S)
    for body in reversed(blocks):
        m = re.search(r"Working world model carried from earlier turns:\n(.*?)(?:\nend of world model|\Z)", body, flags=re.S)
        if m and len(m.group(1).strip()) > 40:
            return "[carried] " + m.group(1).strip()
    asst = re.findall(r"\[ASSISTANT\]\n(.*?)(?=\n\[[A-Z])", t, flags=re.S)
    for body in reversed(asst):
        if re.search(r"world model|Goal model|Action model|Plan:", body, flags=re.I) and len(body.strip()) > 40:
            return "[assistant] " + body.strip()
    return "(no world model captured)"


def main():
    a = sys.argv[1:]; i = a.index("--dirs"); games, dirs = a[:i], a[i+1:]
    for g in games:
        print(f"\n################ {g}")
        for d in dirs:
            b = json.load(open(Path(d) / "benchmark.json"))
            for gr in b["game_runs"]:
                if not gr["game_id"].startswith(g): continue
                k = int(re.search(r"_p(\d+)\.html$", gr["solver_analysis_html"]).group(1))
                tx = Path(d) / "transcripts" / f"{gr['game_id']}_p{k}.txt"
                if not tx.exists(): continue
                t = tx.read_text(errors="replace"); turns = parse_turns(t)
                names = Counter(nm.split("(")[0] for x in turns for nm in x["names"]); cells = Counter(nm for x in turns for nm in x["names"] if nm.startswith("MOUSE"))
                valid = sorted(set(v for x in turns for v in x["valid"]))
                deaths = sum(1 for x in turns if x["event"] == "game_over")
                print(f"--- {Path(d).parent.name} pass {k}: levels={gr['levels_completed']}/{gr['number_of_levels']} actions={len(gr['history'])} turns={len(turns)} deaths~{deaths} valid={valid}")
                print(f"    actions used: {dict(names.most_common(6))} | distinct click cells: {len(cells)} | top cells: {[c for c,_ in cells.most_common(3)]}")
                wm = last_world_model(t); print("    END-OF-RUN WORLD MODEL: " + wm.replace("\n", " / ")[:1500])
                break


if __name__ == "__main__":
    main()
