"""Minimal OpenRouter client with retries (stdlib only)."""
import json, os, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _l in (ROOT / ".env").read_text().splitlines():
    if "=" in _l and not _l.startswith("#"):
        _k, _v = _l.split("=", 1); os.environ.setdefault(_k.strip(), _v.strip())


def chat(model, messages, max_tokens=6000, reasoning="low", json_mode=False, tries=6, **extra):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "usage": {"include": True}, **extra}
    if reasoning:
        body["reasoning"] = {"effort": reasoning}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    err = None
    for attempt in range(tries):
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
              headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
                       "Content-Type": "application/json", "X-Title": "bombadil"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.load(r)
            if "error" in d:
                raise RuntimeError(str(d["error"])[:300])
            c = d["choices"][0]
            return {"text": c["message"].get("content") or "", "finish": c.get("native_finish_reason"),
                    "cost": (d.get("usage") or {}).get("cost", 0) or 0, "provider": d.get("provider")}
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:200]!r}"
            if e.code in (400, 401, 402, 403, 404):
                break
        except Exception as e:  # network, timeout, provider error
            err = str(e)[:300]
        time.sleep(min(60, 5 * 2 ** attempt))
    return {"text": "", "error": err, "cost": 0}


def credits_left():
    req = urllib.request.Request("https://openrouter.ai/api/v1/credits",
          headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]})
    d = json.load(urllib.request.urlopen(req, timeout=30))["data"]
    return d["total_credits"] - d["total_usage"]
