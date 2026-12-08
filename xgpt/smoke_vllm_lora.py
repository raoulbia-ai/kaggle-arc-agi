"""Local vLLM LoRA smoke test (must pass before an adapter is uploaded).

Serves the FP8 deployment base with --enable-lora + the adapter as model "xgpt", then asserts:
(1) /v1/models lists xgpt; (2) a tool call parses through the adapter (qwen3_coder parser);
(3) greedy continuations of a real Duck turn differ between base and xgpt (adapter is applied).
usage: smoke_vllm_lora.py ADAPTER_DIR LOGFILE
"""
import json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path

FP8 = "/home/raoulbia/.cache/huggingface/hub/models--vrfai--Qwen3.6-27B-FP8/snapshots/70462b01826175b3f45fa80065184167ddc973fb"
VLLM = "/home/raoulbia/.python-vllm-custom/bin/vllm"
PORT = 1239
URL = f"http://127.0.0.1:{PORT}/v1"


def req(path, payload=None, timeout=900):
    data = None if payload is None else json.dumps(payload).encode()
    r = urllib.request.Request(URL + path, data=data, headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())


def main(adapter, logfile):
    env = dict(os.environ, PATH="/home/raoulbia/.python-vllm-custom/bin:" + os.environ.get("PATH", ""))
    cmd = [VLLM, "serve", FP8, "--served-model-name", "base", "--port", str(PORT), "--host", "127.0.0.1",
           "--max-model-len", "16384", "--gpu-memory-utilization", "0.85", "--enforce-eager",
           "--enable-lora", "--max-lora-rank", "16", "--max-loras", "1", "--lora-modules", f"xgpt={adapter}",
           "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
           "--default-chat-template-kwargs", '{"preserve_thinking": true}']
    lf = open(logfile, "w")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None:
                raise RuntimeError("vLLM exited during startup; see " + logfile)
            try:
                ids = [m["id"] for m in req("/models", timeout=10)["data"]]; break
            except Exception:
                if time.time() - t0 > 2400:
                    raise TimeoutError("vLLM startup timeout")
                time.sleep(15)
        assert "xgpt" in ids, f"adapter not listed: {ids}"
        tools = [{"type": "function", "function": {"name": "python", "description": "Run python",
                  "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}]
        r = req("/chat/completions", {"model": "xgpt", "messages": [{"role": "user", "content":
                "Call the python tool with code print(1). Reply only with the tool call."}], "tools": tools,
                "tool_choice": "auto", "max_tokens": 200, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
        tc = r["choices"][0]["message"].get("tool_calls") or []
        assert tc and tc[0]["function"]["name"] == "python", f"tool call did not parse: {r['choices'][0]['message']}"
        ex = json.loads(open("/home/raoulbia/projects-misc/kaggle-arc-agi/local/xgpt/data/examples.jsonl").readline())
        sysp = open("/home/raoulbia/projects-misc/kaggle-arc-agi/local/xgpt/data/system_prompt.txt").read()
        msgs = [{"role": "system", "content": sysp}, {"role": "user", "content": ex["messages"][0]["content"]}]
        outs = {}
        for m in ("base", "xgpt"):
            rr = req("/chat/completions", {"model": m, "messages": msgs, "max_tokens": 48, "temperature": 0.0,
                                           "chat_template_kwargs": {"enable_thinking": True}})
            msg = rr["choices"][0]["message"]
            outs[m] = (msg.get("reasoning_content") or msg.get("reasoning") or "") + (msg.get("content") or "")
        differ = outs["base"] != outs["xgpt"]
        print(json.dumps({"smoke": "PASS" if differ else "FAIL", "models": ids, "tool_call": tc[0]["function"]["arguments"],
                          "base_48": outs["base"][:160], "xgpt_48": outs["xgpt"][:160], "adapter_changes_output": differ}))
        return 0 if differ else 3
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=60)
        except Exception:
            try: os.killpg(p.pid, signal.SIGKILL)
            except Exception: pass


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
