"""xgpt: leave-games-out SFT dataset from control-condition Duck Kaggle transcripts.

Frozen design (2026-09-10, pre-registration "xgpt"):
- source runs: 9 control-condition passes (gate p0, ctrl3 p0-p2, v3b p0, v3c p0, treatps3 p0-p2);
  v1/v2 excluded (their prompts changed behaviour).
- unit = one analyzer block (one analyze() call); messages re-rendered under the FAITHFUL system
  prompt (taken from the gate run) and the harness tool spec.
- successful segment = for each completed level L: blocks on level L from the last block that
  reports "The game is over." (inclusive; the fresh board after an auto-reset) or from the first
  level-L block, through the last level-L block (the completing sequence).
- blocks whose code CALLS an injected helper (fit_search / probe_sweep, without defining it) are
  dropped.
- only assistant messages carrying a tool call are trained (loss mask); text-only assistant
  messages stay in context.
- tool messages are reconstructed as the harness JSON payload from the transcript display.
- weight per block = clip(level_score, 0.1, 1.0), level_score = min(1.15, (baseline/actions)^2).
- folds: games ranked by mean faithful-control score (gate p0 + ctrl3 p0-p2), snake-assigned
  A,B,B,A,... (A gets 13, B gets 12).
"""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

DH = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/duck-harness")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/raoulbia/projects-misc/kaggle-arc-agi/local/xgpt/data")
SOURCE = [("gate", DH / "kaggle_gate/output", [0]), ("ctrl3", DH / "kaggle_ctrl3/output", [0, 1, 2]),
          ("v3b", DH / "kaggle_treat3b/output", [0]), ("v3c", DH / "kaggle_treat3c/output", [0]),
          ("treatps3", DH / "kaggle_treat_ps/output", [0, 1, 2])]
CONTROL = {("gate", 0), ("ctrl3", 0), ("ctrl3", 1), ("ctrl3", 2)}
HEADER = re.compile(r"^\[(SYSTEM PROMPT|USER PROMPT|MODEL RESPONSE META|THINKING|ASSISTANT|TOOL CALL: [a-z_]+|TOOL RESULT: [a-z_]+|ANALYZER STATUS)\]$")
BLOCK = re.compile(r"^--- analysis_step=(\d+) \| action=(\d+) \|")
STATE = re.compile(r"^Current state: step (\d+), level (\d+)", re.M)
HELPER_CALL = re.compile(r"\b(fit_search|probe_sweep)\s*\(")
HELPER_DEF = re.compile(r"^\s*def\s+(fit_search|probe_sweep)\s*\(", re.M)
ERR_PREFIX = ("Traceback", "Python syntax error", "Tool timed out", "Sandbox process", "action(actions)",
              "python requires", "Unknown tool")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_blocks(path):
    blocks, cur, label, buf = [], None, None, []

    def close_section():
        if cur is not None and label is not None:
            cur["sections"].append((label, "\n".join(buf).strip()))

    for line in open(path, encoding="utf-8", errors="replace").read().split("\n"):
        m = BLOCK.match(line)
        if m:
            close_section()
            cur = {"step": int(m.group(1)), "action": int(m.group(2)), "sections": []}
            blocks.append(cur); label, buf = None, []
            continue
        h = HEADER.match(line)
        if h and cur is not None:
            close_section(); label, buf = h.group(1), []
            continue
        if label is not None:
            buf.append(line)
    close_section()
    return blocks


def parse_code(text):
    a = text.find("<parameter=code>")
    b = text.rfind("</parameter>")
    if a < 0 or b < 0 or b <= a:
        return None
    return text[a + len("<parameter=code>"):b].strip("\n")


def tool_json(text):
    if text.startswith(ERR_PREFIX):
        return json.dumps({"tool": "python", "error": text}, indent=2)
    return json.dumps({"tool": "python", "returncode": 0, "stdout": text + "\n"}, indent=2)


def block_messages(block):
    msgs, cur, emitted = [], None, False
    meta = {"level": None, "game_over": False, "helper_call": False, "status": ""}

    def flush():
        nonlocal cur, emitted
        if cur is not None and not emitted and (cur["reasoning_content"] or cur["content"]):
            msgs.append(cur)
        cur, emitted = None, False

    for label, text in block["sections"]:
        if label == "SYSTEM PROMPT":
            continue
        if label == "USER PROMPT":
            flush()
            if meta["level"] is None:
                s = STATE.search(text)
                meta["level"] = int(s.group(2)) if s else None
                meta["game_over"] = "\nThe game is over." in "\n" + text
            msgs.append({"role": "user", "content": text})
        elif label == "MODEL RESPONSE META":
            flush()
            cur, emitted = {"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": [], "train": False}, False
        elif label == "THINKING":
            if cur is None:
                cur, emitted = {"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": [], "train": False}, False
            cur["reasoning_content"] = text
        elif label == "ASSISTANT":
            if cur is None:
                cur, emitted = {"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": [], "train": False}, False
            cur["content"] = text
        elif label.startswith("TOOL CALL"):
            code = parse_code(text)
            if code is None:
                continue
            if HELPER_CALL.search(code) and not HELPER_DEF.search(code):
                meta["helper_call"] = True
            call = {"type": "function", "function": {"name": "python", "arguments": {"code": code}}}
            if cur is None or emitted:
                cur = {"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": [call], "train": True}
            else:
                cur["tool_calls"] = [call]; cur["train"] = True
            msgs.append(cur); emitted = True
        elif label.startswith("TOOL RESULT"):
            if msgs and msgs[-1]["role"] == "assistant" and msgs[-1]["tool_calls"]:
                msgs.append({"role": "tool", "content": tool_json(text)})
            cur, emitted = None, False
        elif label == "ANALYZER STATUS":
            flush()
            meta["status"] = text[:200]
    flush()
    # drop a trailing assistant tool call whose result never arrived (request error mid-turn)
    while msgs and msgs[-1]["role"] == "assistant" and msgs[-1]["tool_calls"]:
        msgs.pop()
    return msgs, meta


def level_score(base, acts):
    return min(1.15, (base / acts) ** 2) if acts > 0 else 0.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    system_prompt = None
    runs = []
    for name, d, passes in SOURCE:
        bench = json.load(open(d / "benchmark.json"))
        for gr in bench["game_runs"]:
            k = int(re.search(r"_p(\d+)\.html$", gr["solver_analysis_html"]).group(1))
            if k not in passes:
                continue
            runs.append((name, k, gr, d / "transcripts" / f"{gr['game_id']}_p{k}.txt"))
    # faithful system prompt from the gate run
    for name, k, gr, tpath in runs:
        if name == "gate":
            for label, text in parse_blocks(tpath)[0]["sections"]:
                if label == "SYSTEM PROMPT":
                    system_prompt = text; break
            break
    assert system_prompt and "Preloaded helper" not in system_prompt and "Action economy" not in system_prompt
    # folds from faithful-control mean score
    ctrl_scores = defaultdict(list)
    for name, k, gr, _ in runs:
        if (name, k) in CONTROL:
            ctrl_scores[gr["game_id"].split("-")[0]].append(gr["final_score"] or 0.0)
    games = sorted(ctrl_scores, key=lambda g: (-sum(ctrl_scores[g]) / len(ctrl_scores[g]), g))
    assert len(games) == 25 and all(len(v) == 4 for v in ctrl_scores.values())
    snake = ["A", "B", "B", "A"]
    fold = {g: snake[i % 4] for i, g in enumerate(games)}
    stats = Counter(); per_game = defaultdict(Counter)
    ex_path = OUT / "examples.jsonl"
    with open(ex_path, "w", encoding="utf-8") as fo:
        for name, k, gr, tpath in runs:
            g = gr["game_id"].split("-")[0]
            lc = gr["levels_completed"] or 0
            if lc == 0 or not tpath.exists():
                continue
            blocks = parse_blocks(tpath)
            parsed = [block_messages(b) for b in blocks]
            for L in range(1, lc + 1):
                idxs = [i for i, (_, m) in enumerate(parsed) if m["level"] == L]
                if not idxs:
                    stats["completed_level_without_blocks"] += 1; continue
                go = [i for i in idxs if parsed[i][1]["game_over"]]
                start = max(go) if go else min(idxs)
                seg = [i for i in idxs if i >= start]
                ls = level_score(gr["base_actions_per_level"][L - 1], gr["actions_per_level"][L - 1])
                w = max(0.1, min(1.0, ls))
                stats["completed_levels"] += 1; per_game[g]["completed_levels"] += 1
                for i in seg:
                    msgs, meta = parsed[i]
                    if meta["helper_call"]:
                        stats["blocks_dropped_helper"] += 1; continue
                    n_train = sum(1 for m in msgs if m["role"] == "assistant" and m.get("train"))
                    if n_train == 0:
                        stats["blocks_dropped_no_trainable"] += 1; continue
                    ex = {"id": f"{name}-{g}-p{k}-L{L}-b{i}", "game": g, "run": name, "pass": k, "level": L,
                          "level_score": round(ls, 4), "weight": round(w, 4), "fold": fold[g], "messages": msgs}
                    fo.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    stats["examples"] += 1; stats[f"examples_fold{fold[g]}"] += 1
                    stats["train_msgs"] += n_train
                    per_game[g]["examples"] += 1; per_game[g]["train_msgs"] += n_train
    tools = [{"type": "function", "function": {"name": "python", "description": None, "parameters": {
        "type": "object", "properties": {"code": {"type": "string", "description":
            "Python code to run. The snippet is ephemeral and is not saved across tool calls."}}, "required": ["code"]}}}]
    sys.path.insert(0, str(DH / "ARC3-Inference"))
    from inference.agent.tool_agent import _PYTHON_TOOL_DESCRIPTION  # exact harness tool description
    tools[0]["function"]["description"] = _PYTHON_TOOL_DESCRIPTION
    (OUT / "system_prompt.txt").write_text(system_prompt, encoding="utf-8")
    (OUT / "tools.json").write_text(json.dumps(tools, indent=1), encoding="utf-8")
    folds = {"A": sorted(g for g in games if fold[g] == "A"), "B": sorted(g for g in games if fold[g] == "B"),
             "rank_by_control_score": games,
             "control_mean_score": {g: round(sum(v) / len(v), 4) for g, v in ctrl_scores.items()}}
    (OUT / "folds.json").write_text(json.dumps(folds, indent=1), encoding="utf-8")
    fold_levels = Counter()
    for g, c in per_game.items():
        fold_levels[fold[g]] += c["completed_levels"]
    manifest = {"stats": dict(stats), "per_game": {g: dict(c) for g, c in sorted(per_game.items())},
                "completed_levels_by_fold": dict(fold_levels),
                "sha256": {f: sha256(OUT / f) for f in ("examples.jsonl", "folds.json", "system_prompt.txt", "tools.json")},
                "source_runs": [f"{n}:p{k}" for n, _, ps in SOURCE for k in ps]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps({"stats": manifest["stats"], "completed_levels_by_fold": manifest["completed_levels_by_fold"],
                      "folds": {"A": folds["A"], "B": folds["B"]}, "sha256": manifest["sha256"]}, indent=1))


if __name__ == "__main__":
    main()
