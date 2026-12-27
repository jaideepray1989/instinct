"""Model access. Keys are read from the environment and never written anywhere.

openai:MODEL      OpenAI Responses API          OPENAI_API_KEY, OPENAI_BASE_URL
chat:MODEL        any OpenAI-compatible chat API OPENAI_API_KEY, OPENAI_BASE_URL
anthropic:MODEL   Anthropic Messages API        ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL
copilot:MODEL     GitHub Copilot CLI            whatever `copilot login` set up
replay:FILE       replies made elsewhere        JSONL rows: case_id, sample, text
"""
import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

MAX_TOKENS = 64000
TIMEOUT = 1800


def _post(url, headers, body, tries=5):
    data = json.dumps(body).encode()
    for attempt in range(tries):
        req = urllib.request.Request(url, data, {"content-type": "application/json", **headers})
        try:
            return urllib.request.urlopen(req, timeout=TIMEOUT)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code not in (408, 409, 429, 500, 502, 503, 504, 529) or attempt == tries - 1:
                raise RuntimeError(f"HTTP {e.code} from {url}: {detail}") from None
        except urllib.error.URLError as e:
            if attempt == tries - 1:
                raise RuntimeError(f"cannot reach {url}: {e.reason}") from None
        time.sleep(2 ** attempt)


def _events(response):
    """Yield the JSON payloads of a server-sent event stream."""
    for raw in response:
        line = raw.decode("utf-8", "replace").strip()
        if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
            yield json.loads(line[5:])


def _key(name):
    if not os.environ.get(name):
        raise RuntimeError(f"set {name} first")
    return os.environ[name]


def _openai(model, prompt, effort):
    body = {"model": model, "input": prompt, "stream": True, "max_output_tokens": MAX_TOKENS}
    if effort:
        body["reasoning"] = {"effort": effort}
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    text, usage = "", {}
    with _post(base + "/responses", {"authorization": "Bearer " + _key("OPENAI_API_KEY")}, body) as r:
        for e in _events(r):
            if e.get("type") == "response.output_text.delta":
                text += e["delta"]
            elif e.get("type") in ("response.completed", "response.incomplete"):
                usage = e["response"].get("usage") or {}
            elif e.get("type") in ("error", "response.failed"):
                raise RuntimeError("OpenAI error: " + json.dumps(e)[:300])
    return text, usage


def _chat(model, prompt, effort):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if effort:
        body["reasoning_effort"] = effort
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    with _post(base + "/chat/completions", {"authorization": "Bearer " + _key("OPENAI_API_KEY")}, body) as r:
        reply = json.load(r)
    return reply["choices"][0]["message"]["content"], reply.get("usage") or {}


def _anthropic(model, prompt, effort):
    body = {"model": model, "max_tokens": MAX_TOKENS, "stream": True, "messages": [{"role": "user", "content": prompt}]}
    if effort:
        body["output_config"] = {"effort": effort}
    base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
    headers = {"x-api-key": _key("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01"}
    text, usage = "", {}
    with _post(base + "/v1/messages", headers, body) as r:
        for e in _events(r):
            if e.get("type") == "content_block_delta" and e["delta"].get("type") == "text_delta":
                text += e["delta"]["text"]
            elif e.get("type") in ("message_start", "message_delta"):
                usage.update(e.get("usage") or e.get("message", {}).get("usage") or {})
            elif e.get("type") == "error":
                raise RuntimeError("Anthropic error: " + json.dumps(e)[:300])
    return text, usage


def copilot_command(model, prompt, effort):
    """Closed book: every tool kind is denied and no MCP server or instruction file is loaded."""
    cmd = ["copilot", "-p", prompt, "--model", model, "-s", "--no-color", "--stream", "off", "--no-ask-user",
           "--no-custom-instructions", "--disable-builtin-mcps"]
    cmd += ["--excluded-tools=web_fetch,web_search"] + [f"--deny-tool={kind}" for kind in ("shell", "write", "read", "url", "memory")]
    return cmd + (["--reasoning-effort", effort] if effort else [])


def _copilot(model, prompt, effort):
    with tempfile.TemporaryDirectory() as empty:
        p = subprocess.run(copilot_command(model, prompt, effort), cwd=empty, capture_output=True, text=True, timeout=TIMEOUT)
    if p.returncode:
        raise RuntimeError(f"copilot exited {p.returncode}: {(p.stderr or p.stdout).strip()[:300]}")
    return p.stdout, {}


BACKENDS = {"openai": _openai, "chat": _chat, "anthropic": _anthropic, "copilot": _copilot}


def call(spec, prompt, effort=None):
    """Return (text, usage, seconds) for one prompt."""
    kind, _, model = spec.partition(":")
    if kind not in BACKENDS or not model:
        raise SystemExit(f"unknown model '{spec}'; use one of {', '.join(BACKENDS)} followed by :MODEL")
    start = time.time()
    text, usage = BACKENDS[kind](model, prompt, effort)
    if not (text or "").strip():
        raise RuntimeError("empty reply")  # an outage, not a wrong answer: leave it for the next run
    return text, usage, round(time.time() - start, 1)
