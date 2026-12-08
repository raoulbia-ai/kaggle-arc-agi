"""Build the Kaggle eval notebook for one xgpt adapter (faithful share notebook + 3 asserted edits).

edits: (1) cell 8: vLLM serve args += --enable-lora --lora-modules xgpt=<adapter dataset dir>;
(2) cell 12: every analyzer request routed to model "xgpt" + fail-fast tool-call check through the
adapter (prints "XGPT LORA ACTIVE: True"); (3) cell 14: n_passes = 3.
usage: make_eval_notebook.py TRAIN_FOLD ADAPTER_SLUG OUT_DIR [eval|submit]
(submit mode: n_passes stays 1 - the competition rerun plays each hidden game once)
"""
import json, sys
from pathlib import Path

SHARE = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/duck-harness/taaf-duck-harness-kaggle-share.ipynb")
CELL8_ANCHOR = 'for command in json.loads((BUNDLE_DIR / "setup_commands.json").read_text()):\n'
CELL8_INJECT = r'''# XGPT: locate the LoRA adapter dataset and enable LoRA serving (adapter served as model "xgpt")
XGPT_ADAPTER = next(Path("/kaggle/input").rglob("xgpt_train_meta.json")).parent
print("XGPT adapter:", XGPT_ADAPTER, sorted(p.name for p in XGPT_ADAPTER.iterdir()), flush=True)
_XGPT_ANCHOR = "        str(VLLM_MAX_MODEL_LEN),\n"


def _xgpt_patch(cmd):
    if "vllm.entrypoints.openai.api_server" not in cmd:
        return cmd
    assert cmd.count(_XGPT_ANCHOR) == 1, "XGPT: vLLM serve-args anchor not found exactly once"
    extra = f"        '--enable-lora', '--max-lora-rank', '16', '--max-loras', '1', '--lora-modules', 'xgpt={XGPT_ADAPTER}',\n"
    return cmd.replace(_XGPT_ANCHOR, _XGPT_ANCHOR + extra)


for command in [_xgpt_patch(c) for c in json.loads((BUNDLE_DIR / "setup_commands.json").read_text())]:
'''
CELL12 = r'''# XGPT treatment: route every analyzer request to the LoRA adapter "xgpt"; fail fast if it is not active.
import json as _json
import urllib.request as _ur
import inference.agent.tool_agent as _ta

_xgpt_orig_payload = _ta.build_chat_payload


def _xgpt_payload(**kw):
    p = _xgpt_orig_payload(**kw)
    p["model"] = "xgpt"
    return p


_ta.build_chat_payload = _xgpt_payload
_ids = [m["id"] for m in _json.loads(_ur.urlopen("http://127.0.0.1:1234/v1/models", timeout=60).read())["data"]]
assert "xgpt" in _ids, f"XGPT adapter not served: {_ids}"
_tools = [{"type": "function", "function": {"name": "python", "description": "Run python", "parameters": {
    "type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}]
_req = {"model": "xgpt", "messages": [{"role": "user", "content": "Call the python tool with code print(1). Reply only with the tool call."}],
        "tools": _tools, "tool_choice": "auto", "max_tokens": 300, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
_r = _json.loads(_ur.urlopen(_ur.Request("http://127.0.0.1:1234/v1/chat/completions", data=_json.dumps(_req).encode(),
                                         headers={"Content-Type": "application/json"}), timeout=900).read())
_tc = _r["choices"][0]["message"].get("tool_calls") or []
assert _tc and _tc[0]["function"]["name"] == "python", f"XGPT tool call did not parse through the adapter: {_r['choices'][0]['message']}"
print("XGPT LORA ACTIVE: True |", _tc[0]["function"]["arguments"][:80], flush=True)
bm.label = f"{bm.label}-xgpt-tr__FOLD__"
print("label:", bm.label)
'''


def main(fold, slug, out, mode="eval"):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    nb = json.load(open(SHARE))
    c8 = "".join(nb["cells"][8]["source"])
    assert c8.count(CELL8_ANCHOR) == 1, "cell 8 anchor"
    nb["cells"][8]["source"] = c8.replace(CELL8_ANCHOR, CELL8_INJECT).splitlines(keepends=True)
    nb["cells"][12]["source"] = CELL12.replace("__FOLD__", fold).splitlines(keepends=True)
    c14 = "".join(nb["cells"][14]["source"])
    assert c14.count("bm.n_passes = 1") == 1, "cell 14 anchor"
    if mode == "eval":
        nb["cells"][14]["source"] = c14.replace("bm.n_passes = 1", "bm.n_passes = 3  # xgpt pre-registered 3 passes").splitlines(keepends=True)
    for i in (8, 12, 14):
        compile("".join(nb["cells"][i]["source"]).replace("await bm.run", "bm.run"), f"cell{i}", "exec")
    name = f"taaf-duck-xgpt-tr{fold.lower()}" if mode == "eval" else "taaf-duck-xgpt-submit"
    json.dump(nb, open(out / f"{name}.ipynb", "w"), indent=1)
    meta = {"id": f"raoulbiagioni/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_internet": "false",
            "machine_shape": "NvidiaRtxPro6000", "competition_sources": ["arc-prize-2026-arc-agi-3"],
            "dataset_sources": ["jeroencottaar/taaf-kaggle-source-share", "driessmit1/arc3-vllm-h100-wheelhouse-v3",
                                "driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot", f"raoulbiagioni/{slug}"]}
    json.dump(meta, open(out / "kernel-metadata.json", "w"), indent=1)
    print(f"built {out}/{name}.ipynb")


if __name__ == "__main__":
    main(*sys.argv[1:5])
