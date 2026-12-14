import json
import re
import time
import urllib.request
import urllib.error
from typing import Any, Dict, List, Optional, Tuple


class LlamaServerClient:
    """OpenAI-compatible client for llama-server with latency and token tracking."""

    def __init__(self, base_url: str = "http://127.0.0.1:8081/v1", model: str = "local-model", timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 384,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": 42,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code}: {err_body[:400]}") from e
        dt = time.perf_counter() - t0

        choice = body["choices"][0]
        msg = choice.get("message", {})
        content = msg.get("content") or ""
        # Strip any accidental <think>...</think> blocks for Qwen3/3.5 models
        content_clean = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        tool_calls = msg.get("tool_calls") or []
        parsed_calls = normalize_tool_calls(tool_calls, content_clean)
        usage = body.get("usage") or {}
        return {
            "content": content_clean,
            "raw_content": content,
            "tool_calls": parsed_calls,
            "latency_s": dt,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "finish_reason": choice.get("finish_reason", ""),
        }


def normalize_tool_calls(tool_calls: List[Dict[str, Any]], content: str) -> List[Dict[str, Any]]:
    """Extract normalized tool calls from OpenAI tool_calls or fallback text blocks."""
    out: List[Dict[str, Any]] = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                args = {"_raw": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        if name:
            out.append({"name": name, "arguments": args})

    if out:
        return out

    # Fallback 1: <tool_call>{"name": ..., "arguments": ...}</tool_call>
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, flags=re.DOTALL):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and obj.get("name"):
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {"_raw": args}
                out.append({"name": obj["name"], "arguments": args if isinstance(args, dict) else {}})
        except Exception:
            continue
    if out:
        return out

    # Fallback 2: Action: ToolName \n Action Input: {...}
    m_act = re.search(r"Action\s*:\s*([A-Za-z0-9_\-]+)", content)
    if m_act:
        name = m_act.group(1).strip()
        args = {}
        m_inp = re.search(r"Action Input\s*:\s*(\{.*?\})", content, flags=re.DOTALL)
        if m_inp:
            try:
                args = json.loads(m_inp.group(1))
            except Exception:
                args = {"_raw": m_inp.group(1)}
        out.append({"name": name, "arguments": args})
    return out
