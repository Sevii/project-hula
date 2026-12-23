"""Shared OpenCode chat transport for Hula's SFT generators."""

import http.client
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "deepseek-v4.1-flash"
HOST = "opencode.ai"
ENDPOINT = "/inference/openai/v1/chat/completions"


def api_key():
    try:
        lines = (ROOT / "secrets.env").read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        lines = []
    for line in lines:
        m = re.fullmatch(
            r"""\s*(?:export\s+)?OPENCODE_API_KEY\s*=\s*(["']?)([^\s"']+)\1\s*(?:#.*)?""",
            line,
        )
        if m:
            return m[2]
    key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not key:
        raise ValueError("Missing OPENCODE_API_KEY in secrets.env or environment")
    return key


class Retry(Exception):
    """Only safe, local messages may be included in retry logs."""


def chat(token, messages, *, json_mode=False, max_tokens=512):
    options = {"response_format": {"type": "json_object"}} if json_mode else {}
    payload = json.dumps(
        {
            "model": MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.4,
            "stream": False,
            "thinking": {"type": "disabled"},
            **options,
        }
    )
    conn = http.client.HTTPSConnection(HOST, timeout=120)
    try:
        conn.request(
            "POST",
            ENDPOINT,
            body=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + token,
            },
        )
        res = conn.getresponse()
        if res.status in (408, 429) or res.status >= 500:
            raise Retry(f"HTTP {res.status}")
        if res.status != 200:
            raise RuntimeError(f"OpenCode HTTP {res.status}")
        response = json.loads(res.read())
    finally:
        conn.close()
    if response.get("model") and response["model"].split("/")[-1] != MODEL:
        raise RuntimeError("Unexpected model returned by OpenCode")
    choice = response["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise Retry("incomplete generation")
    content = choice["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise Retry("empty generation")
    if token in content:
        raise RuntimeError("Refusing response containing API credential")
    usage = response.get("usage") or {}
    return content, {k: usage.get(k, 0) for k in ("prompt_tokens", "completion_tokens")}
