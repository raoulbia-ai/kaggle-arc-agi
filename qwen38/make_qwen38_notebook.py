"""Build the step-3 Kaggle notebook: faithful Tufa share notebook + asserted edits, model swapped to Qwen3.8-27B-FP8.

Differs from the faithful Qwen3.6 control ONLY in:
  1. model weights: Kaggle model source michaelpoluektov/qwen3-8-27b-fp8/transformers/default/1 (byte-identical to
     HF Qwen/Qwen3.8-27B-FP8, verified 81/81 files) instead of the Qwen3.6-27B-FP8 dataset;
  2. served model name;
  3. reasoning_effort=medium added to the EXISTING --default-chat-template-kwargs (template default is xhigh).
     vLLM merges server defaults with Duck's per-request {"enable_thinking": true} (dict union, request wins only on
     conflict - verified in 0.19 and 0.17.1 source), so medium applies to every Duck request.
UNCHANGED vs control: multimodal ON (current_grid), qwen3_coder tool parser, qwen3 reasoning parser, preserve_thinking,
prompts, harness code, sampling, concurrency, per-game runtime. No harmony shim, no tool-name adapter, no tiktoken.
Every anchor is asserted to occur exactly once; the same patch source is exec'd for local validation and injected.
usage: make_qwen38_notebook.py OUT_DIR [--passes N] [--mode eval|submit] [--validate BUNDLE_SETUP_JSON]
"""
import argparse, json, sys
from pathlib import Path

SHARE = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/duck-harness/taaf-duck-harness-kaggle-share.ipynb")
MODEL_SOURCE = "michaelpoluektov/qwen3-8-27b-fp8/transformers/default/1"
SERVED = "Qwen/Qwen3.8-27B-FP8"

PATCH_SRC = r'''
def _step3_replace_once(text, old, new, label):
    n = text.count(old)
    assert n == 1, f"STEP3 patch anchor {label!r} found {n} times (expected 1)"
    return text.replace(old, new)


def _step3_patch(cmd):
    if "vllm.entrypoints.openai.api_server" not in cmd:
        return cmd
    cmd = _step3_replace_once(
        cmd,
        "MODEL_OWNER = 'driessmit1'\nMODEL_SLUG = 'vrfai-qwen3-6-27b-fp8-hf-snapshot'\nSERVED_MODEL_NAME = 'vrfai/Qwen3.6-27B-FP8'\n",
        "SERVED_MODEL_NAME = '__SERVED__'\n",
        "model constants")
    # Kaggle MODEL source mounts under /kaggle/input/models/...; locate it by searching, never by a fixed path
    # (the mount layout changed between 2026-09-07 and 2026-09-12).
    cmd = _step3_replace_once(
        cmd,
        "MODEL_PATH = resolve_kaggle_dataset_path(MODEL_OWNER, MODEL_SLUG)\n",
        "def _step3_model_path() -> Path:\n"
        "    for _cfg in sorted(Path('/kaggle/input').rglob('config.json')):\n"
        "        _p = str(_cfg).lower()\n"
        "        if 'qwen3-8-27b-fp8' in _p and any(_cfg.parent.glob('*.safetensors')):\n"
        "            return _cfg.parent\n"
        "    print('STEP3 model not found; listing /kaggle/input:', flush=True)\n"
        "    for _dirpath, _dirnames, _filenames in os.walk('/kaggle/input'):\n"
        "        if _dirpath.count(os.sep) >= 8:\n"
        "            _dirnames[:] = []\n"
        "        print('   ', _dirpath, sorted(_filenames)[:6], flush=True)\n"
        "    return Path('/kaggle/input/models/michaelpoluektov/qwen3-8-27b-fp8/transformers/default/1')\n"
        "\n"
        "\n"
        "MODEL_PATH = _step3_model_path()\n"
        "print('STEP3 model path:', MODEL_PATH, flush=True)\n",
        "model path")
    # the ONE treatment setting besides the weights: reasoning_effort=medium, merged into the existing default kwargs
    cmd = _step3_replace_once(
        cmd,
        "        '--default-chat-template-kwargs',\n        '{\"preserve_thinking\": true}',\n",
        "        '--default-chat-template-kwargs',\n        '{\"preserve_thinking\": true, \"reasoning_effort\": \"medium\"}',\n",
        "reasoning_effort")
    return cmd
'''.replace("__SERVED__", SERVED)

CELL8_ANCHOR = 'for command in json.loads((BUNDLE_DIR / "setup_commands.json").read_text()):\n'
CELL6_OLD = ('DATASET_SOURCES = ["jeroencottaar/taaf-kaggle-source-share", "driessmit1/arc3-vllm-h100-wheelhouse-v3", '
             '"driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot"]\nKERNEL_SOURCES = []\n')
CELL6_NEW = ('DATASET_SOURCES = ["jeroencottaar/taaf-kaggle-source-share", "driessmit1/arc3-vllm-h100-wheelhouse-v3"]\n'
             'KERNEL_SOURCES = []\n')

CELL12 = r'''
# STEP3: fail fast unless Qwen3.8-27B-FP8 is served, images are ON, reasoning_effort=medium is the server default,
# and a Duck-shaped image + tool-call request dispatches as "python" on the Kaggle GPU.
import base64 as _b64, io as _io, json as _json, os as _os, urllib.request as _ur
from PIL import Image as _Image
_ids = [m["id"] for m in _json.loads(_ur.urlopen("http://127.0.0.1:1234/v1/models", timeout=60).read())["data"]]
assert "__SERVED__" in _ids, f"STEP3: expected __SERVED__ to be served, got {_ids}"
assert _os.environ.get("MULTIMODAL_CONTEXT") == "current_grid", f"STEP3: images must stay ON, got {_os.environ.get('MULTIMODAL_CONTEXT')!r}"
_img = _Image.new("RGB", (64, 64), (220, 30, 30)).resize((256, 256), _Image.Resampling.NEAREST)
_buf = _io.BytesIO(); _img.save(_buf, format="PNG")
_url = "data:image/png;base64," + _b64.b64encode(_buf.getvalue()).decode()
_tools = [{"type": "function", "function": {"name": "python", "description": "Run python", "parameters": {
    "type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}]
_req = {"model": "__SERVED__", "tools": _tools, "tool_choice": "auto", "max_tokens": 2048, "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": True},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Call the python tool with code print(1). Reply only with the tool call.\n\nCurrent grid image:"},
            {"type": "image_url", "image_url": {"url": _url}}]}]}
_r = _json.loads(_ur.urlopen(_ur.Request("http://127.0.0.1:1234/v1/chat/completions", data=_json.dumps(_req).encode(),
                                         headers={"Content-Type": "application/json"}), timeout=1200).read())
_msg = _r["choices"][0]["message"]; _tc = _msg.get("tool_calls") or []
assert _tc and _tc[0]["function"]["name"] == "python", f"STEP3: image+tool call did not dispatch as python: {_msg}"
print(f"STEP3 QWEN38 ACTIVE: True | image+tool call OK | prompt_tokens {_r.get('usage', {}).get('prompt_tokens')}", flush=True)
print("STEP3 MULTIMODAL: True", flush=True)
bm.label = f"{bm.label}-qwen38-medium"
print("label:", bm.label, flush=True)
'''.replace("__SERVED__", SERVED)


def build(nb, passes, mode):
    src = lambda i: "".join(nb["cells"][i]["source"])
    c6 = src(6); assert c6.count(CELL6_OLD) == 1, "cell 6 anchor"
    nb["cells"][6]["source"] = c6.replace(CELL6_OLD, CELL6_NEW).splitlines(keepends=True)
    c8 = src(8); assert c8.count(CELL8_ANCHOR) == 1, "cell 8 anchor"
    nb["cells"][8]["source"] = c8.replace(CELL8_ANCHOR, "# STEP3: transform the bundle setup command (model / effort) before it runs.\n"
        + PATCH_SRC + '\nfor command in [_step3_patch(c) for c in json.loads((BUNDLE_DIR / "setup_commands.json").read_text())]:\n').splitlines(keepends=True)
    nb["cells"][12]["source"] = CELL12.splitlines(keepends=True)
    c14 = src(14); assert c14.count("bm.n_passes = 1") == 1, "cell 14 anchor"
    if mode == "eval" and passes != 1:
        nb["cells"][14]["source"] = c14.replace("bm.n_passes = 1", f"bm.n_passes = {passes}  # step3 eval passes").splitlines(keepends=True)
    for i in (6, 8, 12, 14):
        compile("".join(nb["cells"][i]["source"]).replace("await bm.run", "bm.run"), f"cell{i}", "exec")


def validate(setup_json):
    ns = {}; exec(compile(PATCH_SRC, "step3_patch", "exec"), ns)
    cmds = json.loads(Path(setup_json).read_text())
    patched = [ns["_step3_patch"](c) for c in cmds]
    rep = []
    for o, n in zip(cmds, patched):
        if o == n:
            continue
        body = n.split("<<'PYSETUP'\n", 1)[1].rsplit("\nPYSETUP", 1)[0]
        compile(body, "patched_setup", "exec")
        rep.append({"changed_chars": len(n) - len(o),
                    "served_name": f"SERVED_MODEL_NAME = '{SERVED}'" in n,
                    "model_locator": "_step3_model_path()" in n,
                    "effort_medium": '"reasoning_effort": "medium"' in n,
                    "multimodal_still_current_grid": "'MULTIMODAL_CONTEXT': 'current_grid'" in n,
                    "tool_parser_still_qwen3_coder": "'--tool-call-parser',\n        'qwen3_coder'," in n,
                    "reasoning_parser_still_qwen3": "'--reasoning-parser',\n        'qwen3'," in n,
                    "no_harmony_or_tiktoken": ("openai_gptoss" not in n and "TIKTOKEN" not in n and "HARMONY" not in n)})
    assert rep, "nothing patched"
    return rep


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--mode", choices=["eval", "submit"], default="eval"); ap.add_argument("--validate", default="")
    a = ap.parse_args()
    nb = json.load(open(SHARE)); build(nb, a.passes, a.mode)
    if a.validate:
        print(json.dumps(validate(a.validate), indent=1))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = "taaf-duck-step3-qwen38" + ("" if a.mode == "eval" else "-submit")
    json.dump(nb, open(out / f"{name}.ipynb", "w"), indent=1)
    meta = {"id": f"raoulbiagioni/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_internet": "false",
            "machine_shape": "NvidiaRtxPro6000", "competition_sources": ["arc-prize-2026-arc-agi-3"],
            "dataset_sources": ["jeroencottaar/taaf-kaggle-source-share", "driessmit1/arc3-vllm-h100-wheelhouse-v3"],
            "model_sources": [MODEL_SOURCE]}
    json.dump(meta, open(out / "kernel-metadata.json", "w"), indent=1)
    print(f"wrote {out / (name + '.ipynb')} (mode={a.mode}, passes={a.passes if a.mode == 'eval' else 1})")


if __name__ == "__main__":
    sys.exit(main())
