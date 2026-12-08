"""Adaptive-behaviour check (2026-09-05 mandate): same current observation +
different interaction history -> does the LLM's directive change?

Takes a real consult packet from an LNX run, strips its history section, and
appends two synthetic histories that differ ONLY in measured outcomes:
  H1: previous click directives changed nothing (null history)
  H2: clicking colour 4 changed 60 px and was VERIFIED (positive history)
Queries the model at temperature 0 with the identical observation block and
compares directives.  PASS = the directives differ in type or content.

Usage: python scripts/lnx_adaptive_check.py [dump.json] [model]
"""
import json
import re
import sys
import urllib.request

sys.path.insert(0, "src")
from arc_action_economy.lnx_agent import _SCHEMA, LNX_MODEL, LNX_URL  # noqa: E402

dump = sys.argv[1] if len(sys.argv) > 1 else "results/lnx/lnx_ab1_llm_cd82.json"
model = sys.argv[2] if len(sys.argv) > 2 else LNX_MODEL
d = json.load(open(dump))
packet = next(r["packet"] for r in d["log"] if "packet" in r)
obs = packet.split("YOUR PREVIOUS CONSULTATIONS")[0].rstrip()

H1 = ("YOUR PREVIOUS CONSULTATIONS AND MEASURED OUTCOMES:\n"
      "- consult 1 (step 150, level 0): directive {\"type\": \"click_colours\", \"colours\": "
      "[1,2,3,4,5]}; outcome: 0/5 actions changed the board; levels gained since: 0.\n"
      "- consult 2 (step 300, level 0): directive {\"type\": \"clicks\", \"cells\": [[10,10],[30,30]]}; "
      "outcome: 0/2 actions changed the board; levels gained since: 0.")
H2 = ("YOUR PREVIOUS CONSULTATIONS AND MEASURED OUTCOMES:\n"
      "- consult 1 (step 150, level 0): directive {\"type\": \"click_colours\", \"colours\": "
      "[1,2,3,4,5]}; outcome: 1/5 actions changed the board; strongest: click colour 4 (60 px), "
      "VERIFIED; levels gained since: 0.\n"
      "- consult 2 (step 300, level 0): directive {\"type\": \"press\", \"sequence\": [5,5]}; "
      "outcome: 0/2 actions changed the board; levels gained since: 0.")


def ask(history):
    prompt = _SCHEMA + "\n\n" + obs + "\n\n" + history + "\n\nJSON:"
    payload = {"model": model, "prompt": prompt, "stream": False,
               "options": {"temperature": 0, "num_predict": 3000}}
    if model.startswith("qwen"):
        payload["format"] = "json"
        payload["think"] = False
    req = urllib.request.Request(LNX_URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        text = json.loads(r.read()).get("response", "")
    try:
        return json.loads(text)
    except ValueError:
        return json.loads(re.search(r"\{.*\}", text, re.S).group(0))


a, b = ask(H1), ask(H2)
print(f"model: {model}")
print(f"H1 (null history)     -> {json.dumps(a.get('directive'))[:160]}")
print(f"   interpretation: {a.get('interpretation', '')[:200]}")
print(f"H2 (colour-4 VERIFIED)-> {json.dumps(b.get('directive'))[:160]}")
print(f"   interpretation: {b.get('interpretation', '')[:200]}")
same = json.dumps(a.get("directive"), sort_keys=True) == json.dumps(b.get("directive"), sort_keys=True)
print("ADAPTIVE CHECK:", "FAIL (identical directives)" if same else "PASS (history changed the decision)")
