"""Diagnostic ONLY (no bearing on the frozen xgpt analysis).

Question: arm A generated 29% fewer tokens than the control in the same wall-clock,
with the same number of turns and 2.8x the analyzer read-timeouts. Two explanations:
  (H1) LoRA-enabled serving is slower  -> infrastructure confound, biases against treatment
  (H2) the adapter has a tail of non-terminating generations -> a real property of the treatment

Design (same prompts throughout, greedy decoding so output length is controlled):
  cond lora_xgpt : server with --enable-lora, request model "xgpt"
  cond lora_base : same server,               request model "base"
  cond plain_base: server WITHOUT --enable-lora, request model "base"
H1 magnitude = lora_base vs plain_base (identical outputs, latency difference = pure overhead).
H2 magnitude = lora_xgpt vs lora_base (finish_reason=="length" rate, completion-token tail).

usage: serving_diag.py ADAPTER_DIR OUT_JSON
"""
import json, os, subprocess, sys, time, urllib.request, statistics as st
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FP8 = "/home/raoulbia/.cache/huggingface/hub/models--vrfai--Qwen3.6-27B-FP8/snapshots/70462b01826175b3f45fa80065184167ddc973fb"
VLLM = "/home/raoulbia/.python-vllm-custom/bin/vllm"
DATA = Path("/home/raoulbia/projects-misc/kaggle-arc-agi/local/xgpt/data")
PORT = 1241
URL = f"http://127.0.0.1:{PORT}/v1"
N_PROMPTS = 24
CONC = 6
MAX_TOKENS = 8192
REQ_TIMEOUT = 900          # same read timeout as the Kaggle deployment


def req(path, payload=None, timeout=900):
    data = None if payload is None else json.dumps(payload).encode()
    r = urllib.request.Request(URL + path, data=data, headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())


def build_prompts():
    """Realistic mid-game contexts from fold-B games (held out for adapter A)."""
    SYS = (DATA / "system_prompt.txt").read_text()
    TOOLS = json.loads((DATA / "tools.json").read_text())
    cands = []
    for line in open(DATA / "examples.jsonl"):
        ex = json.loads(line)
        if ex["fold"] != "B":
            continue
        idx = [i for i, m in enumerate(ex["messages"]) if m.get("train")]
        if not idx:
            continue
        cut = idx[-1]                      # longest realistic prefix in this example
        msgs = [{"role": "system", "content": SYS}] + [
            {k: v for k, v in m.items() if k != "train"} for m in ex["messages"][:cut]
        ]
        cands.append({"id": ex["id"], "game": ex["game"], "n_msgs": len(msgs),
                      "chars": sum(len(str(m.get("content") or "")) for m in msgs), "messages": msgs})
    cands.sort(key=lambda c: c["chars"])
    step = max(1, len(cands) // N_PROMPTS)   # spread over the length range, deterministic
    picked = cands[::step][:N_PROMPTS]
    return picked, TOOLS


def serve(with_lora, adapter, logfile):
    env = dict(os.environ, PATH="/home/raoulbia/.python-vllm-custom/bin:" + os.environ.get("PATH", ""))
    cmd = [VLLM, "serve", FP8, "--served-model-name", "base", "--port", str(PORT), "--host", "127.0.0.1",
           "--max-model-len", "16384", "--gpu-memory-utilization", "0.85", "--enforce-eager",
           "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
           "--default-chat-template-kwargs", '{"preserve_thinking": true}']
    if with_lora:
        cmd += ["--enable-lora", "--max-lora-rank", "16", "--max-loras", "1",
                "--lora-modules", f"xgpt={adapter}"]
    lf = open(logfile, "w")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t0 = time.time()
    while True:
        if p.poll() is not None:
            raise RuntimeError(f"vLLM exited during startup; see {logfile}")
        try:
            ids = [m["id"] for m in req("/models", timeout=10)["data"]]
            break
        except Exception:
            if time.time() - t0 > 2400:
                raise TimeoutError("vLLM startup timeout")
            time.sleep(15)
    if with_lora:
        assert "xgpt" in ids, f"adapter not listed: {ids}"
    print(f"  server up ({time.time()-t0:.0f}s), models={ids}", flush=True)
    return p


def stop(p):
    try:
        os.killpg(os.getpgid(p.pid), 15)
    except Exception:
        pass
    for _ in range(60):
        if p.poll() is not None:
            return
        time.sleep(2)
    try:
        os.killpg(os.getpgid(p.pid), 9)
    except Exception:
        pass


def one(model, prompt, tools):
    payload = {"model": model, "messages": prompt["messages"], "tools": tools,
               "temperature": 0, "max_tokens": MAX_TOKENS}
    t0 = time.time()
    try:
        r = req("/chat/completions", payload, timeout=REQ_TIMEOUT)
    except Exception as exc:
        return {"id": prompt["id"], "game": prompt["game"], "latency": time.time() - t0,
                "error": type(exc).__name__ + ": " + str(exc)[:120]}
    ch = r["choices"][0]
    u = r.get("usage", {})
    return {"id": prompt["id"], "game": prompt["game"], "latency": time.time() - t0,
            "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "finish_reason": ch.get("finish_reason"),
            "tool_call": bool((ch.get("message") or {}).get("tool_calls"))}


def run_condition(name, model, prompts, tools, out):
    print(f"[{name}] {len(prompts)} prompts, concurrency {CONC}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=CONC) as ex:
        rows = list(ex.map(lambda p: one(model, p, tools), prompts))
    out[name] = {"rows": rows, "wall": time.time() - t0}
    ok = [r for r in rows if "error" not in r]
    print(f"[{name}] done in {time.time()-t0:.0f}s  ok={len(ok)}/{len(rows)}", flush=True)
    if ok:
        ct = [r["completion_tokens"] for r in ok]
        lat = [r["latency"] for r in ok]
        print(f"[{name}]   completion_tokens median={st.median(ct):.0f} mean={st.mean(ct):.0f} max={max(ct)}"
              f"   latency median={st.median(lat):.0f}s"
              f"   finish=length: {sum(1 for r in ok if r['finish_reason']=='length')}/{len(ok)}"
              f"   tool_call: {sum(1 for r in ok if r['tool_call'])}/{len(ok)}", flush=True)


def main(adapter, outpath):
    prompts, tools = build_prompts()
    print(f"prompts: {len(prompts)} from fold-B games "
          f"({len(set(p['game'] for p in prompts))} games), "
          f"chars {min(p['chars'] for p in prompts)}..{max(p['chars'] for p in prompts)}", flush=True)
    out = {"config": {"n_prompts": len(prompts), "concurrency": CONC, "max_tokens": MAX_TOKENS,
                      "temperature": 0, "adapter": str(adapter), "req_timeout": REQ_TIMEOUT},
           "prompts": [{k: v for k, v in p.items() if k != "messages"} for p in prompts]}
    print("== phase 1: server WITH --enable-lora", flush=True)
    p = serve(True, adapter, outpath + ".vllm_lora.log")
    try:
        run_condition("lora_xgpt", "xgpt", prompts, tools, out)
        run_condition("lora_base", "base", prompts, tools, out)
    finally:
        stop(p)
    json.dump(out, open(outpath, "w"), indent=1)
    print("== phase 2: server WITHOUT --enable-lora", flush=True)
    p = serve(False, adapter, outpath + ".vllm_plain.log")
    try:
        run_condition("plain_base", "base", prompts, tools, out)
    finally:
        stop(p)
    json.dump(out, open(outpath, "w"), indent=1)
    print("WROTE " + outpath, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
