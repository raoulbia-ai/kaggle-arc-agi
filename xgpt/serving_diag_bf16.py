"""Diagnostic ONLY. Does the bf16-train / FP8-serve mismatch cause the adapter's verbosity?

The adapter was trained against Qwen/Qwen3.6-27B (bf16) but served on an FP8 checkpoint.
On FP8 we measured the adapter emitting +33% tokens at the median / +52% at the mean vs base,
with a heavy tail and a request that never terminated.

Here we serve the SAME adapter on the bf16 base it was actually trained against, with the SAME
24 held-out fold-B prompts and the same greedy settings, and compare adapter vs base again.
  ratio ~= 1.0  -> the verbosity was an artefact of the precision mismatch
  ratio ~= FP8  -> the adapter is genuinely verbose; the mismatch is not the cause

Does NOT establish whether a correctly-trained adapter would score better: it addresses one of
seven identified defects.

usage: serving_diag_bf16.py ADAPTER_DIR OUT_JSON
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serving_diag as sd

BF16 = "/home/raoulbia/.cache/huggingface/hub/models--Qwen--Qwen3.6-27B/snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
sd.PORT = 1242
sd.URL = f"http://127.0.0.1:{sd.PORT}/v1"


def serve_bf16(adapter, logfile):
    env = dict(os.environ, PATH="/home/raoulbia/.python-vllm-custom/bin:" + os.environ.get("PATH", ""))
    cmd = [sd.VLLM, "serve", BF16, "--served-model-name", "base", "--port", str(sd.PORT),
           "--host", "127.0.0.1", "--max-model-len", "32768", "--gpu-memory-utilization", "0.80",
           "--enforce-eager", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
           "--reasoning-parser", "qwen3", "--default-chat-template-kwargs", '{"preserve_thinking": true}',
           "--enable-lora", "--max-lora-rank", "16", "--max-loras", "1",
           "--lora-modules", f"xgpt={adapter}"]
    import subprocess
    lf = open(logfile, "w")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t0 = time.time()
    while True:
        if p.poll() is not None:
            raise RuntimeError(f"vLLM exited during startup; see {logfile}")
        try:
            ids = [m["id"] for m in sd.req("/models", timeout=10)["data"]]
            break
        except Exception:
            if time.time() - t0 > 3600:
                raise TimeoutError("vLLM startup timeout")
            time.sleep(20)
    assert "xgpt" in ids, f"adapter not listed: {ids}"
    print(f"  bf16 server up ({time.time()-t0:.0f}s), models={ids}", flush=True)
    return p


def main(adapter, outpath):
    prompts, tools = sd.build_prompts()
    print(f"prompts: {len(prompts)} (same fold-B set as the FP8 run)", flush=True)
    out = {"config": {"base": "bf16", "n_prompts": len(prompts), "concurrency": sd.CONC,
                      "max_tokens": sd.MAX_TOKENS, "temperature": 0, "adapter": str(adapter),
                      "max_model_len": 32768}}
    p = serve_bf16(adapter, outpath + ".vllm_bf16.log")
    try:
        sd.run_condition("bf16_xgpt", "xgpt", prompts, tools, out)
        json.dump(out, open(outpath, "w"), indent=1)
        sd.run_condition("bf16_base", "base", prompts, tools, out)
    finally:
        sd.stop(p)
    json.dump(out, open(outpath, "w"), indent=1)
    print("WROTE " + outpath, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
