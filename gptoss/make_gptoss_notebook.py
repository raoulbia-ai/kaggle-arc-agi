"""Build a Kaggle notebook: faithful Tufa share notebook + asserted edits, for step 2.

Arms
  gptoss        : model swapped to gpt-oss-120b (Kaggle model source, vLLM 0.19 wheelhouse proven by v13),
                  harmony parsers, text-only (gpt-oss has no vision), tool-name compatibility adapter.
  qwen_textonly : UNCHANGED model (Qwen3.6-27B-FP8) with MULTIMODAL_CONTEXT='' only - the confound arm
                  that separates "better model" from "lost the grid image".

Edits (every anchor asserted to occur exactly once; the SAME patch source is exec'd here for local
validation and injected into cell 8 for the Kaggle run, so they cannot diverge):
  cell 6  : DATASET_SOURCES / KERNEL_SOURCES updated (gptoss: drop Qwen dataset, add aimo-3-utils).
  cell 8  : each bundle setup command string is transformed before it runs.
  cell 12 : (gptoss) inline tool-name adapter + fail-fast activation checks; (both) text-only check.
  cell 14 : bm.n_passes = N in eval mode (submit mode keeps 1).
usage: make_gptoss_notebook.py ARM OUT_DIR [--passes N] [--mode eval|submit] [--validate BUNDLE_SETUP_JSON]
"""
import argparse
import json
import sys
from pathlib import Path

SHARE = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/duck-harness/taaf-duck-harness-kaggle-share.ipynb")
ADAPTER_SRC = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/duck-harness/gptoss/pypatch/duck_toolname_normalize.py")
VLLM_TOL_SRC = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/duck-harness/gptoss/vllmpatch/vllm_harmony_tolerance.py")
VLLM_SITE_SRC = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/duck-harness/gptoss/vllmpatch/sitecustomize.py")
GPTOSS_MODEL_SOURCE = "danielhanchen/gpt-oss-120b/Transformers/default/1"
AIMO_UTILS = "andreasbis/aimo-3-utils"

# ---------------------------------------------------------------------------------------------------
# Transform applied to each bundle setup command. Plain Python source so it can run both here and in
# the notebook. ARM is substituted before exec/injection.
PATCH_SRC = r'''
_STEP2_ARM = "__ARM__"
_STEP2_TOL_SRC = __VLLM_TOL_SRC__
_STEP2_SITE_SRC = __VLLM_SITE_SRC__


def _step2_replace_once(text, old, new, label):
    n = text.count(old)
    assert n == 1, f"STEP2 patch anchor {label!r} found {n} times (expected 1)"
    return text.replace(old, new)


def _step2_patch(cmd):
    if "vllm.entrypoints.openai.api_server" not in cmd:
        return cmd
    # Text-only in both arms: Duck's native switch; drops the grid image and its prompt addendum.
    cmd = _step2_replace_once(cmd, "    'MULTIMODAL_CONTEXT': 'current_grid',\n",
                              "    'MULTIMODAL_CONTEXT': '',\n", "multimodal")
    if _STEP2_ARM != "gptoss":
        return cmd
    # 1) model: Kaggle MODEL source. INFRA FIX v2 (2026-09-12): no fixed mount paths - Kaggle's layout moved
    #    (datasets now under /kaggle/input/datasets/<owner>/<slug>); search for the gpt-oss config instead.
    cmd = _step2_replace_once(
        cmd,
        "MODEL_OWNER = 'driessmit1'\nMODEL_SLUG = 'vrfai-qwen3-6-27b-fp8-hf-snapshot'\nSERVED_MODEL_NAME = 'vrfai/Qwen3.6-27B-FP8'\n",
        "SERVED_MODEL_NAME = 'gpt-oss-120b'\n",
        "model constants")
    cmd = _step2_replace_once(
        cmd,
        "MODEL_PATH = resolve_kaggle_dataset_path(MODEL_OWNER, MODEL_SLUG)\n",
        "def _gptoss_model_path() -> Path:\n"
        "    for _cfg in sorted(Path(_STEP2_MODEL_ROOT).rglob('config.json')):\n"
        "        if 'gpt-oss-120b' in str(_cfg).lower() and any(_cfg.parent.glob('*.safetensors')):\n"
        "            return _cfg.parent\n"
        "    _step2_listing(max_depth=6)\n"
        "    return Path(_STEP2_MODEL_ROOT) / 'models/danielhanchen/gpt-oss-120b/transformers/default/1'\n"
        "\n"
        "\n"
        "MODEL_PATH = _gptoss_model_path()\n"
        "print('STEP2 gpt-oss model path:', MODEL_PATH, flush=True)\n",
        "model path")
    # 2) harmony needs its tiktoken vocab offline (internet off). INFRA FIX v2: search for the encodings (or an
    #    aimo-3-utils wheels.tar.gz) under all mount roots instead of two fixed paths; list the mounts on failure.
    cmd = _step2_replace_once(
        cmd,
        "\nWHEELHOUSE_OWNER = 'driessmit1'\n",
        "\n"
        "import tarfile\n"
        "os.environ['HF_HUB_OFFLINE'] = '1'\n"
        "os.environ['TRANSFORMERS_OFFLINE'] = '1'\n"
        "_STEP2_ROOTS = ('/kaggle/input', '/kaggle/usr/lib')\n"
        "_STEP2_MODEL_ROOT = '/kaggle/input'\n"
        "_STEP2_EXTRACT_DIR = '/tmp/step2_aimoutils'\n"
        "\n"
        "\n"
        "def _step2_listing(max_depth=4):\n"
        "    for _root in _STEP2_ROOTS:\n"
        "        print('STEP2 listing', _root, 'exists=', os.path.isdir(_root), flush=True)\n"
        "        for _dirpath, _dirnames, _filenames in os.walk(_root):\n"
        "            if _dirpath[len(_root):].count(os.sep) >= max_depth:\n"
        "                _dirnames[:] = []\n"
        "            print('   ', _dirpath, sorted(_filenames)[:6], flush=True)\n"
        "\n"
        "\n"
        "def _step2_find_tiktoken_dir():\n"
        "    for _root in _STEP2_ROOTS:\n"
        "        if os.path.isdir(_root):\n"
        "            for _p in Path(_root).rglob('o200k_base.tiktoken'):\n"
        "                return str(_p.parent)\n"
        "    for _root in _STEP2_ROOTS:\n"
        "        if os.path.isdir(_root):\n"
        "            for _tar in Path(_root).rglob('wheels.tar.gz'):\n"
        "                if 'aimo-3-utils' not in str(_tar):\n"
        "                    continue\n"
        "                with tarfile.open(_tar) as _t:\n"
        "                    _t.extractall(_STEP2_EXTRACT_DIR, members=[m for m in _t.getmembers() if 'tiktoken_encodings' in m.name])\n"
        "                for _r, _d, _fs in os.walk(_STEP2_EXTRACT_DIR):\n"
        "                    if any(f.endswith('.tiktoken') for f in _fs):\n"
        "                        return _r\n"
        "    return None\n"
        "\n"
        "\n"
        "_enc_dir = _step2_find_tiktoken_dir()\n"
        "if not _enc_dir:\n"
        "    _step2_listing()\n"
        "assert _enc_dir, 'STEP2: tiktoken encodings not found (attach andreasbis/aimo-3-utils)'\n"
        "os.environ['TIKTOKEN_ENCODINGS_BASE'] = _enc_dir\n"
        "print('STEP2 tiktoken encodings:', _enc_dir, flush=True)\n"
        "\n"
        "WHEELHOUSE_OWNER = 'driessmit1'\n",
        "tiktoken")
    # 3) harmony parsers; Qwen-only preserve_thinking template kwarg removed
    cmd = _step2_replace_once(cmd, "        '--tool-call-parser',\n        'qwen3_coder',\n",
                              "        '--tool-call-parser',\n        'openai',\n", "tool parser")
    cmd = _step2_replace_once(cmd, "        '--reasoning-parser',\n        'qwen3',\n",
                              "        '--reasoning-parser',\n        'openai_gptoss',\n", "reasoning parser")
    cmd = _step2_replace_once(cmd, "        '--default-chat-template-kwargs',\n        '{\"preserve_thinking\": true}',\n",
                              "", "preserve_thinking")
    # 4) AMENDMENT v2: serving-stack shim. vLLM 0.19 raises HarmonyError on gpt-oss output that continues
    #    past a message terminator and 500s (1,426/1,717 failures in Stage A v2). Write the tolerance shim
    #    into the server's site-packages, enable it, and fail fast if its banner is absent.
    cmd = _step2_replace_once(
        cmd,
        "            'VLLM_NO_USAGE_STATS': '1',\n",
        "            'VLLM_NO_USAGE_STATS': '1',\n            'VLLM_HARMONY_TOLERANT': '1',\n",
        "tolerance env")
    cmd = _step2_replace_once(
        cmd,
        "def start_vllm_server() -> None:\n    install_vllm_wheelhouse()\n",
        "_STEP2_TOLERANCE_SOURCE = " + repr(_STEP2_TOL_SRC) + "\n"
        "_STEP2_SITECUSTOMIZE_SOURCE = " + repr(_STEP2_SITE_SRC) + "\n"
        "\n"
        "\n"
        "def _step2_write_vllm_shim() -> None:\n"
        "    SITE_PACKAGES.mkdir(parents=True, exist_ok=True)\n"
        "    (SITE_PACKAGES / 'vllm_harmony_tolerance.py').write_text(_STEP2_TOLERANCE_SOURCE, encoding='utf-8')\n"
        "    (SITE_PACKAGES / 'sitecustomize.py').write_text(_STEP2_SITECUSTOMIZE_SOURCE, encoding='utf-8')\n"
        "    print('STEP2 wrote harmony tolerance shim into', SITE_PACKAGES, flush=True)\n"
        "\n"
        "\n"
        "def start_vllm_server() -> None:\n"
        "    install_vllm_wheelhouse()\n"
        "    _step2_write_vllm_shim()\n",
        "shim writer")
    cmd = _step2_replace_once(
        cmd,
        "    VLLM_SERVER_PID.write_text(str(process.pid), encoding='utf-8')\n    wait_for_vllm_server()\n",
        "    VLLM_SERVER_PID.write_text(str(process.pid), encoding='utf-8')\n"
        "    wait_for_vllm_server()\n"
        "    for _ in range(30):\n"
        "        if 'VLLM HARMONY TOLERANCE ACTIVE' in VLLM_SERVER_LOG.read_text(encoding='utf-8', errors='replace'):\n"
        "            break\n"
        "        time.sleep(2)\n"
        "    assert 'VLLM HARMONY TOLERANCE ACTIVE' in VLLM_SERVER_LOG.read_text(encoding='utf-8', errors='replace'), \\\n"
        "        'STEP2: harmony tolerance shim did not load in the vLLM server'\n"
        "    print('STEP2 harmony tolerance shim active in server', flush=True)\n",
        "shim banner assert")
    return cmd
'''

CELL8_ANCHOR = 'for command in json.loads((BUNDLE_DIR / "setup_commands.json").read_text()):\n'
CELL8_REPLACEMENT = (
    "# STEP2: transform the bundle's setup commands (model / parsers / text-only) before they run.\n"
    "__PATCH_SRC__\n"
    'for command in [_step2_patch(c) for c in json.loads((BUNDLE_DIR / "setup_commands.json").read_text())]:\n'
)

CELL6_OLD_DATASETS = ('DATASET_SOURCES = ["jeroencottaar/taaf-kaggle-source-share", "driessmit1/arc3-vllm-h100-wheelhouse-v3", '
                      '"driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot"]\nKERNEL_SOURCES = []\n')
CELL6_NEW_DATASETS = ('DATASET_SOURCES = ["jeroencottaar/taaf-kaggle-source-share", "driessmit1/arc3-vllm-h100-wheelhouse-v3"]\n'
                      'KERNEL_SOURCES = ["andreasbis/aimo-3-utils"]\n')

CELL12_TEXTONLY = r'''
assert os.environ.get("MULTIMODAL_CONTEXT", "") == "", f"STEP2: expected text-only, got MULTIMODAL_CONTEXT={os.environ.get('MULTIMODAL_CONTEXT')!r}"
print("STEP2 TEXT-ONLY: True", flush=True)
bm.label = f"{bm.label}-__ARM__"
print("label:", bm.label, flush=True)
'''

CELL12_GPTOSS = r'''
# STEP2 gpt-oss arm: install the disclosed tool-name compatibility adapter, then fail fast unless the
# served model is gpt-oss-120b and a Duck-shaped non-streaming tool call dispatches as "python".
import json as _json
import sys as _sys
import types as _types
import urllib.request as _ur
import inference.agent.tool_agent as _ta

_ADAPTER_SRC = __ADAPTER_SRC__
_adapter = _types.ModuleType("duck_toolname_normalize")
exec(compile(_ADAPTER_SRC, "duck_toolname_normalize.py", "exec"), _adapter.__dict__)
_sys.modules["duck_toolname_normalize"] = _adapter
_adapter.patch_module(_ta)
assert getattr(_ta, "_DUCK_TOOLNAME_NORMALIZE_PATCHED", False), "STEP2: tool-name adapter not installed"

_ids = [m["id"] for m in _json.loads(_ur.urlopen("http://127.0.0.1:1234/v1/models", timeout=60).read())["data"]]
assert "gpt-oss-120b" in _ids, f"STEP2: gpt-oss-120b not served: {_ids}"
_tools = [{"type": "function", "function": {"name": "python", "description": "Run python", "parameters": {
    "type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}]
_req = {"model": "gpt-oss-120b", "stream": False, "temperature": 0.0, "max_tokens": 600, "tools": _tools, "tool_choice": "auto",
        "chat_template_kwargs": {"enable_thinking": True},
        "messages": [{"role": "user", "content": "Call the python tool with code print(1). Reply only with the tool call."}]}
_r = _json.loads(_ur.urlopen(_ur.Request("http://127.0.0.1:1234/v1/chat/completions", data=_json.dumps(_req).encode(),
                                         headers={"Content-Type": "application/json"}), timeout=900).read())
_msg = _r["choices"][0]["message"]
_tc = _msg.get("tool_calls") or []
assert _tc, f"STEP2: no tool call parsed from gpt-oss: {_msg}"
_raw_name = _tc[0]["function"]["name"]
assert _adapter.clean_name(_raw_name) == "python", f"STEP2: tool name does not normalise to python: {_raw_name!r}"
print(f"STEP2 GPTOSS ACTIVE: True | raw tool name {_raw_name!r} | reasoning chars {len(_msg.get('reasoning') or '')}", flush=True)
''' + CELL12_TEXTONLY


def build_cells(nb, arm, passes, mode):
    src = lambda i: "".join(nb["cells"][i]["source"])
    patch_src = (PATCH_SRC.replace("__ARM__", arm)
                 .replace("__VLLM_TOL_SRC__", repr(VLLM_TOL_SRC.read_text()))
                 .replace("__VLLM_SITE_SRC__", repr(VLLM_SITE_SRC.read_text())))
    if arm == "gptoss":
        c6 = src(6)
        assert c6.count(CELL6_OLD_DATASETS) == 1, "cell 6 anchor"
        nb["cells"][6]["source"] = c6.replace(CELL6_OLD_DATASETS, CELL6_NEW_DATASETS).splitlines(keepends=True)
    c8 = src(8)
    assert c8.count(CELL8_ANCHOR) == 1, "cell 8 anchor"
    nb["cells"][8]["source"] = c8.replace(CELL8_ANCHOR, CELL8_REPLACEMENT.replace("__PATCH_SRC__", patch_src)).splitlines(keepends=True)
    if arm == "gptoss":
        c12 = CELL12_GPTOSS.replace("__ADAPTER_SRC__", repr(ADAPTER_SRC.read_text()))
    else:
        c12 = "import os\n" + CELL12_TEXTONLY
    nb["cells"][12]["source"] = c12.replace("__ARM__", arm).splitlines(keepends=True)
    c14 = src(14)
    assert c14.count("bm.n_passes = 1") == 1, "cell 14 anchor"
    if mode == "eval" and passes != 1:
        nb["cells"][14]["source"] = c14.replace("bm.n_passes = 1", f"bm.n_passes = {passes}  # step2 eval passes").splitlines(keepends=True)
    for i in (6, 8, 12, 14):
        compile("".join(nb["cells"][i]["source"]).replace("await bm.run", "bm.run"), f"cell{i}", "exec")
    return patch_src


def validate(patch_src, setup_json):
    """Apply the exact transform to the real bundle setup commands and compile the patched Python."""
    ns = {}
    exec(compile(patch_src, "step2_patch", "exec"), ns)
    commands = json.loads(Path(setup_json).read_text())
    patched = [ns["_step2_patch"](c) for c in commands]
    report = []
    for original, new in zip(commands, patched):
        if original == new:
            continue
        body = new.split("<<'PYSETUP'\n", 1)[1].rsplit("\nPYSETUP", 1)[0]
        compile(body, "patched_setup_command", "exec")
        report.append({"changed_chars": len(new) - len(original),
                       "has_openai_parser": "'openai',\n" in new, "has_gptoss_reasoning": "'openai_gptoss'" in new,
                       "text_only": "'MULTIMODAL_CONTEXT': '',\n" in new, "preserve_thinking_removed": "preserve_thinking" not in new,
                       "model_glob": "_gptoss_model_path()" in new, "tiktoken": "TIKTOKEN_ENCODINGS_BASE" in new})
    assert report, "no setup command was patched"
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["gptoss", "qwen_textonly"])
    ap.add_argument("out")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--mode", choices=["eval", "submit"], default="eval")
    ap.add_argument("--validate", default="")
    a = ap.parse_args()
    nb = json.load(open(SHARE))
    patch_src = build_cells(nb, a.arm, a.passes, a.mode)
    if a.validate:
        print(json.dumps(validate(patch_src, a.validate), indent=1))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = f"taaf-duck-step2-{a.arm.replace('_', '-')}" + ("" if a.mode == "eval" else "-submit")
    json.dump(nb, open(out / f"{name}.ipynb", "w"), indent=1)
    datasets = ["jeroencottaar/taaf-kaggle-source-share", "driessmit1/arc3-vllm-h100-wheelhouse-v3"]
    meta = {"id": f"raoulbiagioni/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_internet": "false",
            "machine_shape": "NvidiaRtxPro6000", "competition_sources": ["arc-prize-2026-arc-agi-3"],
            "dataset_sources": datasets + ([] if a.arm == "gptoss" else ["driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot"])}
    if a.arm == "gptoss":
        meta["model_sources"] = [GPTOSS_MODEL_SOURCE]
        meta["kernel_sources"] = [AIMO_UTILS]
    json.dump(meta, open(out / "kernel-metadata.json", "w"), indent=1)
    print(f"wrote {out / (name + '.ipynb')} (arm={a.arm}, mode={a.mode}, passes={a.passes if a.mode == 'eval' else 1})")


if __name__ == "__main__":
    sys.exit(main())
