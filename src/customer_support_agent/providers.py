from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any

from openai import DefaultHttpxClient, OpenAI

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_MIN_REQUEST_INTERVAL = 4.5


class RequestRateLimiter:
    """Thread-safe minimum interval between outgoing HTTP requests."""

    def __init__(self, interval: float = GEMINI_MIN_REQUEST_INTERVAL) -> None:
        self.interval = interval
        self._lock = threading.Lock()
        self._last_request = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request
            remaining = self.interval - elapsed

            if remaining > 0:
                time.sleep(remaining)

            self._last_request = time.monotonic()


def _to_chat_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not tools:
        return []
    converted: list[dict[str, Any]] = []
    for t in tools:
        if t.get("type") == "function":
            converted.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.get("name", ""),
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
            )
    return converted


def _extract_extra_content(obj: Any) -> dict[str, Any] | None:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get("extra_content")
    extra = getattr(obj, "extra_content", None)
    if isinstance(extra, dict):
        return extra
    model_extra = getattr(obj, "model_extra", None)
    if isinstance(model_extra, dict) and "extra_content" in model_extra:
        return model_extra["extra_content"]
    return None


def _to_chat_messages(
    instructions: str | None,
    input_items: list[dict[str, Any]],
    signature_cache: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if instructions:
        messages.append({"role": "system", "content": instructions})

    pending_tool_calls: list[dict[str, Any]] = []
    call_counter = 0

    def flush_tool_calls() -> None:
        nonlocal pending_tool_calls
        if pending_tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": pending_tool_calls,
                }
            )
            pending_tool_calls = []

    for item in input_items:
        item_type = item.get("type")
        if item_type == "function_call":
            call_counter += 1
            call_id = item.get("call_id") or f"call_{call_counter}"
            tc_payload: dict[str, Any] = {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": item.get("name", ""),
                    "arguments": item.get("arguments", "{}"),
                },
            }
            extra = item.get("extra_content") or (signature_cache or {}).get(call_id)
            if extra:
                tc_payload["extra_content"] = extra
            pending_tool_calls.append(tc_payload)
        elif item_type == "function_call_output":
            flush_tool_calls()
            call_id = item.get("call_id") or (
                messages[-1]["tool_calls"][0]["id"]
                if messages and messages[-1].get("role") == "assistant" and messages[-1].get("tool_calls")
                else f"call_{call_counter}"
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": str(item.get("output", "")),
                }
            )
        elif "role" in item and "content" in item:
            flush_tool_calls()
            messages.append({"role": item["role"], "content": item["content"]})

    flush_tool_calls()
    return messages


class _GeminiResponsesAPI:
    def __init__(self, sdk: OpenAI, default_model: str) -> None:
        self._sdk = sdk
        self._default_model = default_model
        self._signature_cache: dict[str, dict[str, Any]] = {}

    def create(self, **kwargs: Any) -> Any:
        messages = _to_chat_messages(
            kwargs.get("instructions"),
            kwargs.get("input") or [],
            signature_cache=self._signature_cache,
        )
        tools = _to_chat_tools(kwargs.get("tools"))

        req: dict[str, Any] = {
            "model": self._default_model,
            "messages": messages,
        }
        if tools:
            req["tools"] = tools
            req["tool_choice"] = "required" if kwargs.get("tool_choice") == "required" else "auto"

        resp = self._sdk.chat.completions.create(**req)
        msg = resp.choices[0].message
        msg_extra = _extract_extra_content(msg)

        output_items: list[Any] = []
        for idx, tc in enumerate(getattr(msg, "tool_calls", None) or []):
            call_id = tc.id or f"call_{idx}"
            extra = _extract_extra_content(tc) or msg_extra
            if extra:
                self._signature_cache[call_id] = extra
            output_items.append(
                SimpleNamespace(
                    type="function_call",
                    call_id=call_id,
                    name=tc.function.name,
                    arguments=tc.function.arguments,
                    extra_content=extra,
                )
            )

        text = msg.content or ""
        if text:
            output_items.append(
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="output_text", text=text)],
                )
            )

        usage = getattr(resp, "usage", None)
        usage_ns = SimpleNamespace(
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
        )
        return SimpleNamespace(output=output_items, output_text=text, usage=usage_ns)


class GeminiResponsesAdapter:
    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        limiter = RequestRateLimiter()

        http_client = DefaultHttpxClient(
            event_hooks={"request": [lambda request: limiter.wait()]},
        )

        sdk = OpenAI(
            api_key=api_key,
            base_url=GEMINI_BASE_URL,
            max_retries=2,
            timeout=90,
            http_client=http_client,
        )
        self.responses = _GeminiResponsesAPI(sdk, model)
