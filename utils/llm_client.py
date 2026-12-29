import asyncio
import base64
import copy
import hashlib
import hmac
import inspect
import itertools
import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

import httpx
from anthropic import AsyncAnthropic
from openai import APIError, AsyncOpenAI
from openai._streaming import ServerSentEvent, SSEDecoder

from prompts import (
    get_memory_decision_system_prompt,
    get_summary_system_prompt,
    get_summary_user_prompt,
)
from tools.extra_tools import is_understand_image_enabled
from utils.tool_validation import (
    format_tool_content,
    format_tool_result_text,
    is_tool_result_content_blocks,
    normalize_tool_messages,
)
from utils.vision import SUPPORTED_IMAGE_TYPES, image_data_uri, resolve_image_attachment

_LLM_TIMEOUT = (10.0, 120.0, 120.0, 120.0)
_LLM_MAX_RETRIES = 5
_CLIENT_REQUEST_IDS = itertools.count(1)
_CURRENT_CLIENT_REQUEST_ID: ContextVar[int | None] = ContextVar(
    "current_client_request_id", default=None
)


SourceFormat = Literal["openai_chat", "openai_responses", "anthropic"]


class MessageMetadata(TypedDict, total=False):
    source_format: SourceFormat
    source_model: str
    native_blocks: list[dict[str, Any]]


class LLMMessage(TypedDict, total=False):
    role: Literal["system", "user", "assistant", "tool"]
    content: Any
    reasoning_content: str
    tool_calls: list[dict[str, Any]]
    tool_call_id: str
    name: str
    content_blocks: list[dict[str, Any]]
    message_metadata: MessageMetadata
    stop_reason: str
    usage: dict[str, Any]


@dataclass
class LLMResult:
    text: str = ""
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    assistant_message: LLMMessage = field(
        default_factory=lambda: LLMMessage(role="assistant", content="")
    )
    stop_reason: str | None = None
    usage: dict[str, Any] | None = None


def _normalized_content_blocks(
    text: str,
    reasoning: str,
    tool_calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    if reasoning:
        blocks.append({"type": "reasoning", "text": reasoning})
    if text:
        blocks.append({"type": "text", "text": text})
    for tool_call in tool_calls:
        function = tool_call.get("function", {}) if isinstance(tool_call, dict) else {}
        blocks.append({
            "type": "tool_call",
            "id": tool_call.get("id", ""),
            "name": tool_call.get("name") or function.get("name", ""),
            "arguments": tool_call.get("arguments", function.get("arguments", "")),
        })
    return blocks


def build_assistant_message(
    *,
    text: str = "",
    reasoning: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    content_blocks: list[dict[str, Any]] | None = None,
    source_format: SourceFormat,
    source_model: str,
    native_blocks: list[dict[str, Any]] | None = None,
    stop_reason: str | None = None,
    usage: dict[str, Any] | None = None,
) -> LLMMessage:
    message: LLMMessage = {"role": "assistant", "content": text or None}
    if reasoning:
        message["reasoning_content"] = reasoning
    if tool_calls:
        message["tool_calls"] = copy.deepcopy(tool_calls)
    if content_blocks:
        message["content_blocks"] = copy.deepcopy(content_blocks)

    metadata: MessageMetadata = {
        "source_format": source_format,
        "source_model": source_model,
    }
    if native_blocks:
        metadata["native_blocks"] = copy.deepcopy(native_blocks)
    message["message_metadata"] = metadata
    if stop_reason is not None:
        message["stop_reason"] = stop_reason
    if usage is not None:
        message["usage"] = copy.deepcopy(usage)
    return message


def build_llm_result(
    *,
    text: str = "",
    reasoning: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    assistant_tool_calls: list[dict[str, Any]] | None = None,
    content_blocks: list[dict[str, Any]] | None = None,
    source_format: SourceFormat,
    source_model: str,
    native_blocks: list[dict[str, Any]] | None = None,
    stop_reason: str | None = None,
    usage: dict[str, Any] | None = None,
) -> LLMResult:
    normalized_tool_calls = copy.deepcopy(tool_calls or [])
    normalized_assistant_tool_calls = copy.deepcopy(
        assistant_tool_calls if assistant_tool_calls is not None else normalized_tool_calls
    )
    normalized_blocks = copy.deepcopy(content_blocks) if content_blocks is not None else _normalized_content_blocks(
        text,
        reasoning,
        normalized_tool_calls,
    )
    return LLMResult(
        text=text,
        reasoning=reasoning,
        tool_calls=normalized_tool_calls,
        assistant_message=build_assistant_message(
            text=text,
            reasoning=reasoning,
            tool_calls=normalized_assistant_tool_calls,
            content_blocks=normalized_blocks,
            source_format=source_format,
            source_model=source_model,
            native_blocks=native_blocks,
            stop_reason=stop_reason,
            usage=usage,
        ),
        stop_reason=stop_reason,
        usage=copy.deepcopy(usage),
    )


def normalize_usage_tokens(usage: Any) -> dict[str, int]:
    """Normalize provider usage dicts into comparable token counters."""
    if not isinstance(usage, dict):
        return {}
    cached_tokens = None
    for key in ("input_tokens_details", "prompt_tokens_details"):
        details = usage.get(key)
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            cached_tokens = details.get("cached_tokens")
            break
    if cached_tokens is None:
        cached_tokens = usage.get("cache_read_input_tokens")
    input_tokens = usage.get("input_tokens")
    if input_tokens is None:
        input_tokens = usage.get("prompt_tokens")
    output_tokens = usage.get("output_tokens")
    if output_tokens is None:
        output_tokens = usage.get("completion_tokens")
    creation_tokens = int(usage.get("cache_creation_input_tokens") or 0)
    cached_tokens = int(cached_tokens or 0)
    # Anthropic reports only uncached input in ``input_tokens`` while OpenAI
    # reports the whole prompt. Normalize both to total prompt tokens so cache
    # hit ratios are comparable across protocols.
    if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
        total_input_tokens = int(input_tokens or 0) + cached_tokens + creation_tokens
    else:
        total_input_tokens = int(input_tokens or 0)
    return {
        "input_tokens": total_input_tokens,
        "cached_tokens": cached_tokens,
        "cache_creation_tokens": creation_tokens,
        "uncached_input_tokens": max(
            total_input_tokens - cached_tokens - creation_tokens,
            0,
        ),
        "output_tokens": int(output_tokens or 0),
    }


def strip_native_message_payloads(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sanitized = copy.deepcopy(messages)
    for message in sanitized:
        metadata = message.get("message_metadata")
        if isinstance(metadata, dict):
            metadata.pop("native_blocks", None)

        content_blocks = message.get("content_blocks")
        if isinstance(content_blocks, list):
            message["content_blocks"] = [
                block
                for block in content_blocks
                if not isinstance(block, dict) or block.get("type") != "native"
            ]

        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for tool_call in tool_calls:
                if isinstance(tool_call, dict):
                    tool_call.pop("raw", None)
    return sanitized


def _set_client_request_retry(
    retry_count: int,
    max_retries: int,
    response: httpx.Response | None,
    reason: str | None = None,
) -> None:
    request_id = _CURRENT_CLIENT_REQUEST_ID.get()
    if request_id is None:
        return
    try:
        from system.tui_proxies import post_tui, set_client_request_retry
        from system.tui_types import TuiRegion

        set_client_request_retry(request_id, retry_count, max_retries)
        reason_text = reason or (
            f"HTTP {response.status_code}" if response is not None else "连接或超时错误"
        )
        post_tui(
            TuiRegion.BACKGROUND,
            f"[#aaaaaa]🌐 LLM 请求失败（{reason_text}），正在重试 {retry_count}/{max_retries}。[/#aaaaaa]",
        )
    except Exception:
        pass


class _LLMRequestCancelled(Exception):
    pass


def _is_response_cancelled() -> bool:
    from system.stream_cancel import is_cancelled

    return is_cancelled()


def _raise_if_response_cancelled() -> None:
    if _is_response_cancelled():
        raise _LLMRequestCancelled()


class _TolerantSSEDecoder(SSEDecoder):
    """跳过中转网关发出的空 data 帧。

    网关的心跳帧（只有 event 没有 data、data 值为空）以及发过 id 字段后多出的空行，
    都会被 SDK 解析成 data 为空串的事件，随后在 sse.json() 处抛 JSONDecodeError；
    SDK 会在异常传播时关闭整条响应，已生成的正文和 tool_calls 全部丢弃。
    这类帧不可能携带 choices 或 usage，直接丢弃不损失信息。
    """

    def decode(self, line: str) -> ServerSentEvent | None:
        sse = super().decode(line)
        if sse is not None and not sse.data.strip():
            return None
        return sse


class _TrackedAsyncOpenAI(AsyncOpenAI):
    def _make_sse_decoder(self) -> SSEDecoder:
        return _TolerantSSEDecoder()

    def _should_retry(self, response: httpx.Response) -> bool:
        # 中转场景下 404 多为上游瞬时路由失败（部分渠道缺模型），计入重试
        if response.status_code == 404 and response.headers.get("x-should-retry") is None:
            return True
        return super()._should_retry(response)

    async def _sleep_for_retry(self, *, retries_taken, max_retries, options, response) -> None:
        _raise_if_response_cancelled()
        _set_client_request_retry(retries_taken + 1, max_retries, response)
        await super()._sleep_for_retry(
            retries_taken=retries_taken,
            max_retries=max_retries,
            options=options,
            response=response,
        )
        _raise_if_response_cancelled()


class _TrackedAsyncAnthropic(AsyncAnthropic):
    def _should_retry(self, response: httpx.Response) -> bool:
        # 中转场景下 404 多为上游瞬时路由失败（部分渠道缺模型），计入重试
        if response.status_code == 404 and response.headers.get("x-should-retry") is None:
            return True
        return super()._should_retry(response)

    async def _sleep_for_retry(self, *, retries_taken, max_retries, options, response) -> None:
        _raise_if_response_cancelled()
        _set_client_request_retry(retries_taken + 1, max_retries, response)
        await super()._sleep_for_retry(
            retries_taken=retries_taken,
            max_retries=max_retries,
            options=options,
            response=response,
        )
        _raise_if_response_cancelled()


@contextmanager
def _client_request_active():
    request_id = next(_CLIENT_REQUEST_IDS)
    request_token = _CURRENT_CLIENT_REQUEST_ID.set(request_id)
    active_started = False
    try:
        from system.tui_proxies import set_client_request_active

        set_client_request_active(True, request_id=request_id)
        active_started = True
    except Exception:
        pass
    try:
        yield
    finally:
        if active_started:
            try:
                from system.tui_proxies import set_client_request_active

                set_client_request_active(False, request_id=request_id)
            except Exception:
                pass
        try:
            _CURRENT_CLIENT_REQUEST_ID.reset(request_token)
        except ValueError:
            _CURRENT_CLIENT_REQUEST_ID.set(None)


async def _tracked_async_stream(create_stream):
    stream = await create_stream()
    try:
        async for chunk in stream:
            yield chunk
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            result = close()
            if inspect.isawaitable(result):
                await result


def _extract_tool_info(raw_tool):
    """
    统一提取器：兼容 pydantic_function_tool 和 MCP 原生 Tool
    返回: (name, description, parameters)
    """
    if "function" in raw_tool:
        func = raw_tool["function"]
        name = func.get("name")
        desc = func.get("description", "")
        params = func.get("parameters", {})
    else:
        name = raw_tool.get("name")
        desc = raw_tool.get("description", "")
        params = raw_tool.get("inputSchema", {})

    return name, desc, params


def _inline_schema_refs(schema):
    schema = copy.deepcopy(schema)
    root = copy.deepcopy(schema)

    def resolve_ref(ref):
        if not isinstance(ref, str) or not ref.startswith("#/"):
            return {"$ref": ref}

        current = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(current, dict) or part not in current:
                return {"$ref": ref}
            current = current[part]
        return walk(copy.deepcopy(current))

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                resolved = resolve_ref(node["$ref"])
                siblings = {k: walk(v) for k, v in node.items() if k != "$ref"}
                if isinstance(resolved, dict):
                    resolved.update(siblings)
                return resolved
            return {
                k: walk(v)
                for k, v in node.items()
                if k not in {"$defs", "definitions"}
            }
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    return walk(schema)


_IMAGE_TOOL_NAMES = frozenset({"UnderstandImage", "ViewImage"})


def _filter_image_tools_for_protocol(
    tools: list[dict[str, Any]],
    message_format: str,
) -> list[dict[str, Any]]:
    if not is_understand_image_enabled():
        allowed_image_tool = None
    elif message_format == "openai_chat":
        allowed_image_tool = "UnderstandImage"
    else:
        allowed_image_tool = "ViewImage"

    def keep(tool: dict[str, Any]) -> bool:
        if not isinstance(tool, dict):
            return True
        name, _, _ = _extract_tool_info(tool)
        return name not in _IMAGE_TOOL_NAMES or name == allowed_image_tool

    filtered: list[dict[str, Any]] = []
    for tool in tools:
        if isinstance(tool, dict) and tool.get("type") == "namespace":
            children = [
                child
                for child in tool.get("tools", [])
                if not isinstance(child, dict) or keep(child)
            ]
            if children:
                copied = dict(tool)
                copied["tools"] = children
                filtered.append(copied)
        elif not isinstance(tool, dict) or keep(tool):
            filtered.append(tool)
    return filtered


def format_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tools = _filter_image_tools_for_protocol(tools, "openai_chat")
    result = []
    for tool in tools:
        source_tools = tool.get("tools", []) if isinstance(tool, dict) and tool.get("type") == "namespace" else [tool]
        for source_tool in source_tools:
            name, desc, params = _extract_tool_info(source_tool)
            function = {
                "name": name,
                "description": desc,
                "parameters": _inline_schema_refs(params),
            }
            if "function" in source_tool:
                function["strict"] = source_tool["function"].get("strict", True)
            result.append({"type": "function", "function": function})
    return sorted(result, key=lambda item: item["function"]["name"] or "")


class AsyncBaseLLMClient(ABC):
    def __init__(
        self,
        client: Any,
        model: str,
        reasoning_effort: str = "medium",
        *,
        conversation_root: Path | None = None,
    ):
        self.client = client
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.conversation_root = conversation_root

    @abstractmethod
    def generate_stream(
        self,
        messages: list,
        tools: list | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yields stream events and ends with a done event containing LLMResult."""
        raise NotImplementedError

    def format_tool_result(
            self,
            tool_call_id: str,
            tool_name: str,
            output: Any,
        is_error: bool = False,
    ) -> dict:
        content = (
            copy.deepcopy(output)
            if is_tool_result_content_blocks(output)
            else format_tool_content(output)
        )
        result: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": content,
        }
        if is_error:
            result["is_error"] = True
        return result

    def append_assistant_message(self, messages: list, raw_message: Any):
        msg_dict = (
            raw_message.model_dump()
            if hasattr(raw_message, "model_dump")
            else dict(raw_message)
        )
        messages.append(msg_dict)

    def format_tools(self, pydantic_tools: list) -> list:
        return format_openai_tools(pydantic_tools)

    async def get_summary(self, conversation_text: str, reason: str) -> str:
        async for event in self.get_summary_stream_events(conversation_text, reason):
            if event.get("type") == "done":
                return event["result"].text
        return ""

    async def get_summary_stream_events(
        self,
        conversation_text: str,
        reason: str,
        tools: list | None = None,
    ):
        messages = [
            {"role": "system", "content": get_summary_system_prompt()},
            {"role": "user", "content": conversation_text},
            {"role": "user", "content": get_summary_user_prompt(reason)},
        ]
        formatted_tools = self.format_tools(tools) if tools else None
        text_parts = []
        last_result = None
        for _ in range(8):
            final_result = None
            async for event in self.generate_stream(messages, formatted_tools):
                if event.get("type") == "done":
                    final_result = event["result"]
                    continue
                if event.get("type") == "text":
                    text_parts.append(event.get("content", ""))
                yield event
            if final_result is None:
                return
            last_result = final_result
            if getattr(final_result, "stop_reason", None) != "pause_turn":
                final_result.text = "".join(text_parts) or final_result.text
                final_result.assistant_message["content"] = final_result.text or None
                yield {"type": "done", "result": final_result}
                return
            messages.append(final_result.assistant_message)
        if last_result is not None:
            last_result.text = "".join(text_parts) or last_result.text
            last_result.assistant_message["content"] = last_result.text or None
            yield {"type": "done", "result": last_result}

    def get_memory_decision_messages(
        self,
        conversation_text: str,
        summary: str,
        reason: str,
        current_memory_content: str,
        mode: str = "compact",
    ) -> list:
        summary_section = f"## Summary\n{summary}\n\n" if summary.strip() else ""
        return [
            {"role": "system", "content": get_memory_decision_system_prompt()},
            {
                "role": "user",
                "content": (
                    f"# Memory Management Request\n\n"
                    f"## Mode\n{mode}\n\n"
                    f"## Reason or User Request\n{reason}\n\n"
                    f"## Current Active Long-Term Memories\n{current_memory_content or '(none)'}\n\n"
                    f"{summary_section}"
                    f"## Conversation Transcript\n{conversation_text}"
                ),
            },
        ]


def _to_plain_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return copy.deepcopy(value)
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    try:
        return {key: copy.deepcopy(item) for key, item in value}
    except (TypeError, ValueError):
        return {
            key: copy.deepcopy(item)
            for key, item in vars(value).items()
            if not key.startswith("_") and item is not None
        }


def _is_retryable_openai_stream_error(exc: Exception) -> bool:
    if not isinstance(exc, APIError):
        return False
    error_text = str(exc).lower()
    return (
        error_text == "upstream http/2 stream failed"
        or "internal error during token generation" in error_text
    )


def _responses_retry_reason(code: object, message: object) -> str | None:
    code_text = str(code or "").lower()
    error_text = f"{code_text} {message or ''}".lower()
    if code_text in {
        "invalid_request", "invalid_request_error", "bad_request", "bad_request_error",
        "authentication_error", "unauthorized", "permission_error", "permission_denied",
        "forbidden", "insufficient_quota", "context_length_exceeded", "model_not_found",
        "not_found",
    }:
        return None
    if "upstream_stream_break" in error_text:
        return "upstream_stream_break"
    if "overload" in error_text:
        return "server overloaded"
    if "internal error during token generation" in error_text:
        return "token generation error"
    if code_text in {
        "server_error", "internal_error", "internal_server_error",
        "service_unavailable", "rate_limit_exceeded", "rate_limit_error",
    }:
        return "server error" if "rate_limit" not in code_text else "rate limited"
    if "an error occurred while processing your request. you can retry your request" in error_text:
        return "server processing error"
    return None


def _responses_api_error_reason(exc: APIError) -> str | None:
    # HTTP status retries are handled by the SDK; do not multiply its attempts.
    if getattr(exc, "status_code", None) is not None:
        return None
    body = getattr(exc, "body", None)
    body_code = body.get("code") if isinstance(body, dict) else None
    body_message = body.get("message") if isinstance(body, dict) else None
    return _responses_retry_reason(
        getattr(exc, "code", None) or body_code,
        body_message or str(exc),
    )


def _openai_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    result = []
    for raw_tool_call in tool_calls or []:
        tool_call = _to_plain_dict(raw_tool_call)
        function = tool_call.get("function")
        if function is not None:
            function = _to_plain_dict(function)
            name = function.get("name", "")
            arguments = function.get("arguments", "")
        else:
            name = tool_call.get("name", "")
            arguments = tool_call.get("arguments", "")
        result.append({
            "id": tool_call.get("id", ""),
            "type": tool_call.get("type") or "function",
            "function": {"name": name, "arguments": arguments},
        })
    return result


def _tool_calls_from_content_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    tool_calls = []
    for block in message.get("content_blocks") or []:
        if not isinstance(block, dict) or block.get("type") != "tool_call":
            continue
        arguments = block.get("arguments", "")
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments, ensure_ascii=False)
        tool_calls.append({
            "id": block.get("id", ""),
            "type": "function",
            "function": {
                "name": block.get("name", ""),
                "arguments": arguments,
            },
        })
    return tool_calls


def _text_from_content_blocks(message: dict[str, Any]) -> str:
    return "".join(
        block.get("text", "")
        for block in message.get("content_blocks") or []
        if isinstance(block, dict) and block.get("type") == "text"
    )


def _inline_image_payload(block: dict[str, Any]) -> tuple[str, bytes] | None:
    data = block.get("data")
    media_type = block.get("media_type")
    if not isinstance(data, bytes) or not data:
        return None
    if media_type not in SUPPORTED_IMAGE_TYPES:
        return None
    return media_type, data


def _openai_image_block(block: dict[str, Any], conversation_root: Path | None) -> dict[str, Any] | None:
    inline = _inline_image_payload(block)
    if inline is not None:
        media_type, data = inline
        encoded = base64.b64encode(data).decode("ascii")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{media_type};base64,{encoded}"},
        }
    if conversation_root is None:
        return None
    return {
        "type": "image_url",
        "image_url": {"url": image_data_uri(conversation_root, block)},
    }


def _anthropic_image_block(block: dict[str, Any], conversation_root: Path | None) -> dict[str, Any] | None:
    inline = _inline_image_payload(block)
    if inline is not None:
        media_type, data = inline
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": base64.b64encode(data).decode("ascii"),
            },
        }
    if conversation_root is None:
        return None
    record, data = resolve_image_attachment(conversation_root, block)
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": record["media_type"],
            "data": base64.b64encode(data).decode("ascii"),
        },
    }


def _openai_content(content: Any, conversation_root: Path | None) -> Any:
    if not isinstance(content, list):
        return content
    result = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "image":
            result.append(copy.deepcopy(block))
            continue
        converted = _openai_image_block(block, conversation_root)
        if converted is not None:
            result.append(converted)
    return result


def sanitize_openai_messages(
    messages: list[dict[str, Any]],
    conversation_root: Path | None = None,
    model: str | None = None,
) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    pending_tool_images: list[tuple[str, dict[str, Any]]] = []

    def flush_pending_tool_images() -> None:
        if not pending_tool_images:
            return
        parts: list[dict[str, Any]] = []
        for tool_name, block in pending_tool_images:
            converted = _openai_image_block(block, conversation_root)
            if converted is None:
                continue
            filename = block.get("filename") or block.get("attachment_id") or "image"
            parts.append({
                "type": "text",
                "text": f"Image returned by tool {tool_name}: {filename}",
            })
            parts.append(converted)
        pending_tool_images.clear()
        if parts:
            sanitized.append({"role": "user", "content": parts})

    for message in _drop_view_image_tool_exchanges(
        normalize_tool_messages(messages)
    ):
        role = message.get("role")
        if role != "tool":
            flush_pending_tool_images()
        clean_message: dict[str, Any] = {"role": role}
        if "content" in message:
            content = message.get("content")
            if role == "user" and isinstance(content, list):
                content = _openai_content(content, conversation_root)
            elif (
                role == "tool"
                and isinstance(content, list)
                and is_tool_result_content_blocks(content)
            ):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "image":
                        pending_tool_images.append(
                            (str(message.get("name") or ""), block)
                        )
                content = format_tool_result_text(content)
            else:
                content = copy.deepcopy(content)
            if role == "assistant" and content is None:
                content = _text_from_content_blocks(message) or None
            clean_message["content"] = content
        elif role == "assistant":
            normalized_text = _text_from_content_blocks(message)
            if normalized_text:
                clean_message["content"] = normalized_text
        if role in {"system", "user", "assistant", "tool"} and message.get("name"):
            clean_message["name"] = message["name"]
        if role == "assistant":
            if reasoning_replay_allowed(message, "openai_chat", model):
                reasoning_content = message_reasoning_text(message)
                if reasoning_content:
                    clean_message["reasoning_content"] = reasoning_content
            tool_calls = message.get("tool_calls") or _tool_calls_from_content_blocks(message)
            if tool_calls:
                clean_message["tool_calls"] = _openai_tool_calls(tool_calls)
        if role == "tool":
            clean_message["tool_call_id"] = message.get("tool_call_id", "")
        sanitized.append(clean_message)
    flush_pending_tool_images()
    return sanitized


def build_openai_prompt_cache_key(
    *,
    api_key: str,
    base_url: str,
    model: str,
    reasoning_effort: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    message_format: SourceFormat = "openai_chat",
    instructions: str | None = None,
) -> str:
    leading_system_messages = []
    if message_format == "openai_responses":
        if instructions:
            leading_system_messages.append({"role": "system", "content": instructions})
    else:
        for message in messages:
            if message.get("role") != "system":
                break
            leading_system_messages.append(message)

    identity = {
        "version": 2,
        "base_url": base_url,
        "message_format": message_format,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "system_messages": leading_system_messages,
        "tools": tools or [],
    }
    canonical = json.dumps(
        identity,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hmac.new(
        api_key.encode("utf-8"),
        b"makecode-prompt-cache-v2\0" + canonical,
        hashlib.sha256,
    ).hexdigest()[:48]
    return f"mc-pc2-{digest}"


class AsyncChatAPIClient(AsyncBaseLLMClient):
    def __init__(
        self,
        client: Any,
        model: str,
        reasoning_effort: str = "medium",
        *,
        base_url: str = "",
        api_key: str = "",
        conversation_root: Path | None = None,
    ):
        super().__init__(client, model, reasoning_effort, conversation_root=conversation_root)
        self.base_url = base_url
        self.api_key = api_key

    async def generate_stream(
        self,
        messages: list,
        tools: list | None = None,
    ):
        with _client_request_active():
            async for event in self._generate_stream(messages, tools):
                yield event

    async def _generate_stream(
        self,
        messages: list,
        tools: list | None = None,
    ):
        request_messages = sanitize_openai_messages(
            messages,
            self.conversation_root,
            model=self.model,
        )
        kwargs = {
            "model": self.model,
            "messages": request_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": self.reasoning_effort,
            "prompt_cache_key": build_openai_prompt_cache_key(
                api_key=self.api_key,
                base_url=self.base_url,
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                messages=request_messages,
                tools=tools,
            ),
            "prompt_cache_retention": "24h",
        }
        if tools:
            kwargs["tools"] = tools

        configured_max_retries = getattr(self.client, "max_retries", 0)
        max_retries = (
            max(0, configured_max_retries)
            if isinstance(configured_max_retries, int)
            else 0
        )
        retries_taken = 0
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        merged_tool_calls: dict[int, dict[str, Any]] = {}
        stop_reason = None
        usage = None
        tool_calls_started = False

        while True:
            if _is_response_cancelled():
                return
            text_parts = []
            reasoning_parts = []
            merged_tool_calls = {}
            stop_reason = None
            usage = None
            tool_calls_started = False
            stream = _tracked_async_stream(
                lambda: self.client.chat.completions.create(**kwargs)
            )
            try:
                async for chunk in stream:
                    chunk_usage = getattr(chunk, "usage", None)
                    if chunk_usage is not None:
                        usage = _to_plain_dict(chunk_usage)
                    if not chunk.choices:
                        continue

                    choice = chunk.choices[0]
                    delta = choice.delta
                    content = getattr(delta, "content", None)
                    if content:
                        text_parts.append(content)
                        yield {"type": "text", "content": content}

                    reasoning = (
                        getattr(delta, "reasoning_content", None)
                        or getattr(delta, "reasoning", None)
                    )
                    if reasoning:
                        reasoning_parts.append(reasoning)
                        yield {"type": "reasoning", "content": reasoning}

                    delta_tool_calls = getattr(delta, "tool_calls", None)
                    if delta_tool_calls:
                        if not tool_calls_started:
                            tool_calls_started = True
                            yield {"type": "tool_calls"}
                        for fallback_index, raw_tool_call in enumerate(delta_tool_calls):
                            tool_call = _to_plain_dict(raw_tool_call)
                            index = tool_call.get("index")
                            if index is None:
                                index = fallback_index
                            merged = merged_tool_calls.setdefault(index, {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            })
                            if tool_call.get("id"):
                                merged["id"] = tool_call["id"]
                            if tool_call.get("type"):
                                merged["type"] = tool_call["type"]
                            function = tool_call.get("function")
                            if function is not None:
                                function = _to_plain_dict(function)
                                if function.get("name"):
                                    merged["function"]["name"] = function["name"]
                                if function.get("arguments"):
                                    merged["function"]["arguments"] += function["arguments"]

                    if choice.finish_reason is not None:
                        stop_reason = choice.finish_reason
                break
            except _LLMRequestCancelled:
                return
            except (json.JSONDecodeError, APIError) as exc:
                if isinstance(exc, APIError) and not _is_retryable_openai_stream_error(exc):
                    raise
                if retries_taken >= max_retries:
                    raise
                retries_taken += 1
                reason = (
                    "流式响应格式错误"
                    if isinstance(exc, json.JSONDecodeError)
                    else str(exc)
                )
                _set_client_request_retry(
                    retries_taken,
                    max_retries,
                    None,
                    reason,
                )
                await asyncio.sleep(min(0.5 * (2 ** (retries_taken - 1)), 8.0))
                if _is_response_cancelled():
                    return
            finally:
                await stream.aclose()

        assistant_tool_calls = [
            merged_tool_calls[index]
            for index in sorted(merged_tool_calls)
            if merged_tool_calls[index]["id"] and merged_tool_calls[index]["function"]["name"]
        ]
        tool_calls = [
            {
                "id": tool_call["id"],
                "name": tool_call["function"]["name"],
                "arguments": tool_call["function"]["arguments"],
                "raw": copy.deepcopy(tool_call),
            }
            for tool_call in assistant_tool_calls
        ]
        result = build_llm_result(
            text="".join(text_parts),
            reasoning="".join(reasoning_parts),
            tool_calls=tool_calls,
            assistant_tool_calls=assistant_tool_calls,
            source_format="openai_chat",
            source_model=self.model,
            stop_reason=stop_reason,
            usage=usage,
        )
        yield {
            "type": "done",
            "result": result,
        }


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    return "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


def _anthropic_tool_input(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return copy.deepcopy(arguments)
    if arguments is None or arguments == "":
        return {}
    parsed = json.loads(arguments)
    if not isinstance(parsed, dict):
        raise ValueError("Anthropic tool input must decode to a JSON object")
    return parsed


def _anthropic_tool_use_block(tool_call: dict[str, Any]) -> dict[str, Any]:
    function = tool_call.get("function", {})
    name = tool_call.get("name") or function.get("name", "")
    arguments = tool_call.get("arguments", function.get("arguments", ""))
    return {
        "type": "tool_use",
        "id": tool_call.get("id", ""),
        "name": name,
        "input": _anthropic_tool_input(arguments),
    }


def _anthropic_user_content(
    content: Any,
    conversation_root: Path | None = None,
) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        return [{"type": "text", "text": "" if content is None else str(content)}]

    blocks = []
    for block in content:
        if isinstance(block, str):
            blocks.append({"type": "text", "text": block})
        elif isinstance(block, dict) and block.get("type") == "image":
            converted = _anthropic_image_block(block, conversation_root)
            if converted is not None:
                blocks.append(converted)
        elif isinstance(block, dict):
            blocks.append(copy.deepcopy(block))
    return blocks


def _anthropic_assistant_content(
    message: dict[str, Any],
    model: str | None = None,
) -> list[dict[str, Any]]:
    metadata = message.get("message_metadata")
    # 同协议回放原始 thinking 块（跨模型也可以）；服务端决定保留还是丢弃。
    native_blocks = metadata.get("native_blocks") if isinstance(metadata, dict) else None
    if (
        isinstance(metadata, dict)
        and metadata.get("source_format") == "anthropic"
        and isinstance(native_blocks, list)
        and native_blocks
    ):
        return copy.deepcopy(native_blocks)

    blocks = []
    # 跨协议但同 MODEL_ID 时复用思维链文本，使用 Anthropic 的 thinking 字段。
    if reasoning_replay_allowed(message, "anthropic", model):
        reasoning_text = message_reasoning_text(message)
        if reasoning_text:
            blocks.append({"type": "thinking", "thinking": reasoning_text})
    content = message.get("content")
    if isinstance(content, str) and content:
        blocks.append({"type": "text", "text": content})
    elif isinstance(content, list):
        blocks.extend(
            copy.deepcopy(block)
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    if not any(block.get("type") == "text" for block in blocks):
        normalized_text = _text_from_content_blocks(message)
        if normalized_text:
            blocks.append({"type": "text", "text": normalized_text})
    tool_calls = message.get("tool_calls") or _tool_calls_from_content_blocks(message)
    for tool_call in tool_calls:
        blocks.append(_anthropic_tool_use_block(tool_call))
    return blocks


def _anthropic_tool_result_content(
    content: Any,
    conversation_root: Path | None,
) -> Any:
    if not is_tool_result_content_blocks(content):
        return content if isinstance(content, str) else format_tool_content(content)
    blocks: list[dict[str, Any]] = []
    for block in content:
        if block.get("type") == "text":
            text = block.get("text", "")
            if isinstance(text, str) and text:
                blocks.append({"type": "text", "text": text})
        elif block.get("type") == "image":
            converted = _anthropic_image_block(block, conversation_root)
            if converted is not None:
                blocks.append(converted)
    return blocks if blocks else ""


def _tool_call_name(tool_call: dict[str, Any]) -> str:
    function = tool_call.get("function")
    if isinstance(function, dict):
        return str(function.get("name") or "")
    return str(tool_call.get("name") or "")


def _tool_call_id(tool_call: dict[str, Any]) -> str:
    return str(tool_call.get("id") or tool_call.get("call_id") or "")


def _parse_tool_call_arguments(tool_call: dict[str, Any]) -> Any:
    function = tool_call.get("function")
    if isinstance(function, dict):
        raw_arguments = function.get("arguments", "")
    else:
        raw_arguments = tool_call.get("arguments", "")
    if isinstance(raw_arguments, dict):
        return raw_arguments
    if isinstance(raw_arguments, str):
        try:
            return json.loads(raw_arguments)
        except (TypeError, ValueError):
            return None
    return None


def _understand_image_image_url(
    tool_call: dict[str, Any],
) -> str | list[str] | None:
    parsed = _parse_tool_call_arguments(tool_call)
    if not isinstance(parsed, dict):
        return None
    image_url = parsed.get("image_url")
    if isinstance(image_url, str) and image_url.strip():
        return image_url
    if isinstance(image_url, list):
        urls = [
            item
            for item in image_url
            if isinstance(item, str) and item.strip()
        ]
        if urls:
            return urls
    return None


def _view_image_arguments(image_url: str | list[str]) -> str:
    return json.dumps(
        {"image_url": image_url},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _view_image_tool_call(
    tool_call: dict[str, Any],
    image_url: str | list[str],
) -> dict[str, Any]:
    rewritten = copy.deepcopy(tool_call)
    arguments = _view_image_arguments(image_url)
    function = rewritten.get("function")
    if isinstance(function, dict):
        function["name"] = "ViewImage"
        function["arguments"] = arguments
    else:
        rewritten["name"] = "ViewImage"
        rewritten["arguments"] = arguments
    return rewritten


def _message_has_text(message: dict[str, Any]) -> bool:
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return True
    if isinstance(content, list) and any(
        isinstance(block, dict)
        and block.get("type") in {"text", "output_text"}
        and block.get("text")
        for block in content
    ):
        return True
    content_blocks = message.get("content_blocks")
    return isinstance(content_blocks, list) and any(
        isinstance(block, dict)
        and block.get("type") == "text"
        and block.get("text")
        for block in content_blocks
    )


def _convert_understand_image_tool_exchanges(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rewrite historical UnderstandImage calls to ViewImage for other protocols."""
    converted: list[dict[str, Any]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.get("role") != "assistant":
            converted.append(message)
            index += 1
            continue

        raw_tool_calls = message.get("tool_calls")
        if not isinstance(raw_tool_calls, list) or not raw_tool_calls:
            raw_tool_calls = _tool_calls_from_content_blocks(message)
        understand_calls = [
            tool_call
            for tool_call in raw_tool_calls
            if isinstance(tool_call, dict)
            and _tool_call_name(tool_call) == "UnderstandImage"
        ]
        if not understand_calls:
            converted.append(message)
            index += 1
            continue

        all_ids = {_tool_call_id(tool_call) for tool_call in understand_calls}
        image_urls_by_id: dict[str, str | list[str]] = {}
        for tool_call in understand_calls:
            image_url = _understand_image_image_url(tool_call)
            if image_url is not None:
                image_urls_by_id[_tool_call_id(tool_call)] = image_url

        new_message = copy.deepcopy(message)
        if isinstance(message.get("tool_calls"), list):
            new_calls = []
            for tool_call in message["tool_calls"]:
                if not isinstance(tool_call, dict):
                    continue
                if _tool_call_name(tool_call) == "UnderstandImage":
                    call_id = _tool_call_id(tool_call)
                    image_url = image_urls_by_id.get(call_id)
                    if image_url is not None:
                        new_calls.append(_view_image_tool_call(tool_call, image_url))
                else:
                    new_calls.append(copy.deepcopy(tool_call))
            if new_calls:
                new_message["tool_calls"] = new_calls
            else:
                new_message.pop("tool_calls", None)
        if isinstance(message.get("content_blocks"), list):
            new_blocks = []
            for block in message["content_blocks"]:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_call"
                    and block.get("name") == "UnderstandImage"
                ):
                    call_id = str(block.get("id") or block.get("call_id") or "")
                    image_url = image_urls_by_id.get(call_id)
                    if image_url is not None:
                        new_block = copy.deepcopy(block)
                        new_block["name"] = "ViewImage"
                        new_block["arguments"] = _view_image_arguments(image_url)
                        new_blocks.append(new_block)
                else:
                    new_blocks.append(copy.deepcopy(block))
            if new_blocks:
                new_message["content_blocks"] = new_blocks
            else:
                new_message.pop("content_blocks", None)
        if (
            image_urls_by_id
            or new_message.get("tool_calls")
            or new_message.get("content_blocks")
            or _message_has_text(message)
        ):
            converted.append(new_message)

        scan = index + 1
        while scan < len(messages) and messages[scan].get("role") == "tool":
            tool_message = messages[scan]
            tool_id = str(
                tool_message.get("tool_call_id")
                or tool_message.get("call_id")
                or ""
            )
            if tool_id in all_ids:
                image_url = image_urls_by_id.get(tool_id)
                if image_url is not None:
                    new_tool = copy.deepcopy(tool_message)
                    new_tool["name"] = "ViewImage"
                    metadata = tool_message.get("message_metadata")
                    stored_blocks = (
                        metadata.get("understand_image_blocks")
                        if isinstance(metadata, dict)
                        else None
                    )
                    image_blocks = (
                        [
                            copy.deepcopy(block)
                            for block in stored_blocks
                            if isinstance(block, dict)
                            and block.get("type") == "image"
                        ]
                        if isinstance(stored_blocks, list)
                        else []
                    )
                    new_tool["content"] = (
                        image_blocks
                        if image_blocks
                        else format_tool_result_text(tool_message.get("content", ""))
                    )
                    new_metadata = new_tool.get("message_metadata")
                    if isinstance(new_metadata, dict):
                        new_metadata = dict(new_metadata)
                        new_metadata.pop("understand_image_blocks", None)
                        if new_metadata:
                            new_tool["message_metadata"] = new_metadata
                        else:
                            new_tool.pop("message_metadata", None)
                    converted.append(new_tool)
            else:
                converted.append(tool_message)
            scan += 1
        index = scan
    return converted


def _drop_view_image_tool_exchanges(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop historical ViewImage calls/results when projecting to openai_chat."""
    projected: list[dict[str, Any]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.get("role") != "assistant":
            projected.append(message)
            index += 1
            continue

        raw_tool_calls = message.get("tool_calls")
        if not isinstance(raw_tool_calls, list) or not raw_tool_calls:
            raw_tool_calls = _tool_calls_from_content_blocks(message)
        view_calls = [
            tool_call
            for tool_call in raw_tool_calls
            if isinstance(tool_call, dict)
            and _tool_call_name(tool_call) == "ViewImage"
        ]
        if not view_calls:
            projected.append(message)
            index += 1
            continue

        view_ids = {_tool_call_id(tool_call) for tool_call in view_calls}
        new_message = copy.deepcopy(message)
        if isinstance(message.get("tool_calls"), list):
            new_calls = [
                copy.deepcopy(tool_call)
                for tool_call in message["tool_calls"]
                if not (
                    isinstance(tool_call, dict)
                    and _tool_call_name(tool_call) == "ViewImage"
                )
            ]
            if new_calls:
                new_message["tool_calls"] = new_calls
            else:
                new_message.pop("tool_calls", None)
        if isinstance(message.get("content_blocks"), list):
            new_blocks = [
                copy.deepcopy(block)
                for block in message["content_blocks"]
                if not (
                    isinstance(block, dict)
                    and block.get("type") == "tool_call"
                    and block.get("name") == "ViewImage"
                )
            ]
            if new_blocks:
                new_message["content_blocks"] = new_blocks
            else:
                new_message.pop("content_blocks", None)
        if new_message.get("tool_calls") or _message_has_text(message):
            projected.append(new_message)

        scan = index + 1
        while scan < len(messages) and messages[scan].get("role") == "tool":
            tool_message = messages[scan]
            tool_id = str(
                tool_message.get("tool_call_id")
                or tool_message.get("call_id")
                or ""
            )
            if tool_id not in view_ids:
                projected.append(tool_message)
            scan += 1
        index = scan
    return projected


def build_anthropic_request_messages(
    messages: list[dict[str, Any]],
    conversation_root: Path | None = None,
    model: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    messages = _convert_understand_image_tool_exchanges(
        normalize_tool_messages(messages)
    )
    system_parts = []
    request_messages = []
    index = 0

    while index < len(messages):
        message = messages[index]
        role = message.get("role")
        if role == "system":
            text = _content_text(message.get("content"))
            if text:
                system_parts.append(text)
            index += 1
            continue

        if role == "tool":
            tool_results = []
            while index < len(messages) and messages[index].get("role") == "tool":
                tool_message = messages[index]
                block = {
                    "type": "tool_result",
                    "tool_use_id": tool_message.get("tool_call_id", ""),
                    "content": _anthropic_tool_result_content(
                        tool_message.get("content", ""),
                        conversation_root,
                    ),
                }
                if tool_message.get("is_error") is True:
                    block["is_error"] = True
                tool_results.append(block)
                index += 1
            request_messages.append({"role": "user", "content": tool_results})
            continue

        if role == "assistant":
            content = _anthropic_assistant_content(message, model)
        elif role == "user":
            content = _anthropic_user_content(message.get("content"), conversation_root)
        else:
            index += 1
            continue
        request_messages.append({"role": role, "content": content})
        index += 1

    return "\n\n".join(system_parts), request_messages


def apply_anthropic_cache_breakpoint(
    request_messages: list[dict[str, Any]],
) -> None:
    """Cache the growing conversation prefix by marking the last message.

    The system block is already marked in ``AnthropicMessagesClient``. This adds
    a second breakpoint at the end of the request so the next turn can read the
    previous turn's whole prefix from cache instead of re-billing it as fresh
    input. It is applied to every request, including the first one, because the
    next turn reads it.
    """
    if not request_messages:
        return
    last_message = request_messages[-1]
    content = last_message.get("content")
    if isinstance(content, str):
        if content:
            last_message["content"] = [
                {
                    "type": "text",
                    "text": content,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        return
    if not isinstance(content, list) or not content:
        return
    last_block = content[-1]
    if isinstance(last_block, dict):
        last_block["cache_control"] = {"type": "ephemeral"}


def format_openai_responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tools = _filter_image_tools_for_protocol(tools, "openai_responses")
    result = []
    for tool in tools:
        candidates = tool.get("tools", []) if tool.get("type") == "namespace" else [tool]
        for candidate in candidates:
            name, description, parameters = _extract_tool_info(candidate)
            definition = candidate.get("function", candidate)
            result.append({
                "type": "function",
                "name": name,
                "description": description,
                "parameters": _inline_schema_refs(parameters),
                "strict": definition.get("strict", False),
            })
    return sorted(result, key=lambda item: item["name"] or "")


def _openai_responses_image_block(
    block: dict[str, Any],
    conversation_root: Path | None,
) -> dict[str, Any] | None:
    converted = _openai_image_block(block, conversation_root)
    if converted is None:
        return None
    return {
        "type": "input_image",
        "image_url": converted["image_url"]["url"],
        "detail": "auto",
    }


def _openai_responses_user_content(
    content: Any,
    conversation_root: Path | None = None,
) -> Any:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)

    blocks = []
    for block in content:
        if isinstance(block, str):
            if block:
                blocks.append({"type": "input_text", "text": block})
            continue
        if not isinstance(block, dict):
            continue
        if block.get("type") == "image":
            converted = _openai_responses_image_block(block, conversation_root)
            if converted is not None:
                blocks.append(converted)
            continue
        if block.get("type") in {"text", "input_text"}:
            text = block.get("text", "")
            if text:
                blocks.append({"type": "input_text", "text": text})
            continue
        blocks.append(copy.deepcopy(block))
    if len(blocks) == 1 and blocks[0].get("type") == "input_text":
        return blocks[0]["text"]
    return blocks


def _openai_responses_function_call_item(tool_call: dict[str, Any]) -> dict[str, Any]:
    function = tool_call.get("function", {}) if isinstance(tool_call.get("function"), dict) else {}
    arguments = tool_call.get("arguments", function.get("arguments", ""))
    if isinstance(arguments, dict):
        arguments = json.dumps(arguments, ensure_ascii=False)
    elif arguments is None:
        arguments = ""
    else:
        arguments = str(arguments)
    return {
        "type": "function_call",
        "call_id": tool_call.get("call_id") or tool_call.get("id", ""),
        "name": tool_call.get("name") or function.get("name", ""),
        "arguments": arguments,
    }


def _openai_responses_reasoning_input_item(text: str) -> dict[str, Any]:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
    return {
        "type": "reasoning",
        "id": f"rs_mc_{digest}",
        "summary": [],
        "content": [{"type": "reasoning_text", "text": text}],
    }


def _openai_responses_assistant_items(
    message: dict[str, Any],
    model: str | None = None,
) -> list[dict[str, Any]]:
    metadata = message.get("message_metadata")
    native_blocks = metadata.get("native_blocks") if isinstance(metadata, dict) else None
    # 同协议回放原始 output items（跨模型也可以）。
    if (
        isinstance(metadata, dict)
        and metadata.get("source_format") == "openai_responses"
        and isinstance(native_blocks, list)
        and native_blocks
    ):
        return copy.deepcopy(native_blocks)

    items = []
    # 跨协议但同 MODEL_ID 时复用思维链文本，使用 Responses 的 reasoning item。
    if reasoning_replay_allowed(message, "openai_responses", model):
        reasoning_text = message_reasoning_text(message)
        if reasoning_text:
            items.append(_openai_responses_reasoning_input_item(reasoning_text))
    # 压缩会使原生快照失效，但规范化块仍保留 message/tool 的顺序和 phase。
    if (
        isinstance(metadata, dict)
        and metadata.get("source_format") == "openai_responses"
        and message.get("content_blocks")
    ):
        for block in message["content_blocks"]:
            if block.get("type") == "text":
                item = {"type": "message", "role": "assistant", "content": block["text"]}
                if block.get("phase") is not None:
                    item["phase"] = block["phase"]
                items.append(item)
            elif block.get("type") == "tool_call":
                items.append(_openai_responses_function_call_item(block))
        return items

    content = message.get("content")
    text = ""
    if isinstance(content, str) and content:
        text = content
    elif isinstance(content, list):
        text = "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") in {"text", "output_text"}
        )
    if not text:
        text = _text_from_content_blocks(message)
    if text:
        item = {
            "type": "message",
            "role": "assistant",
            "content": text,
        }
        phase = None
        if isinstance(metadata, dict):
            phase = metadata.get("phase")
        if isinstance(phase, str) and phase:
            item["phase"] = phase
        items.append(item)

    tool_calls = message.get("tool_calls") or _tool_calls_from_content_blocks(message)
    for tool_call in tool_calls:
        items.append(_openai_responses_function_call_item(tool_call))
    return items


def _openai_responses_tool_output(
    message: dict[str, Any],
    conversation_root: Path | None = None,
) -> dict[str, Any]:
    content = message.get("content")
    if isinstance(content, list) and is_tool_result_content_blocks(content):
        blocks: list[dict[str, Any]] = []
        for block in content:
            if block.get("type") == "text":
                text = block.get("text", "")
                if isinstance(text, str) and text:
                    blocks.append({"type": "input_text", "text": text})
            elif block.get("type") == "image":
                converted = _openai_responses_image_block(block, conversation_root)
                if converted is not None:
                    blocks.append(converted)
        output: Any = blocks if blocks else ""
    else:
        output = format_tool_content(content)
    return {
        "type": "function_call_output",
        "call_id": message.get("tool_call_id") or message.get("call_id", ""),
        "output": output,
    }


def build_openai_responses_request(
    messages: list[dict[str, Any]],
    conversation_root: Path | None = None,
    model: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    system_parts = []
    request_items = []
    for message in _convert_understand_image_tool_exchanges(
        normalize_tool_messages(messages)
    ):
        role = message.get("role")
        if role == "system":
            text = _content_text(message.get("content"))
            if text:
                system_parts.append(text)
        elif role == "tool":
            request_items.append(
                _openai_responses_tool_output(message, conversation_root)
            )
        elif role == "assistant":
            request_items.extend(_openai_responses_assistant_items(message, model))
        elif role == "user":
            content = _openai_responses_user_content(message.get("content"), conversation_root)
            request_items.append({"role": "user", "content": content})

    return "\n\n".join(system_parts), request_items


def openai_responses_reasoning_text(block: dict[str, Any]) -> str:
    """Extract visible reasoning text from a Responses ``reasoning`` item.

    Most providers return the summary in ``summary`` (``summary_text``), while
    some gateways return the raw reasoning in ``content`` (``reasoning_text``)
    with an empty ``summary``.
    """
    for key in ("summary", "content"):
        text = "".join(
            part.get("text", "")
            for part in block.get(key) or []
            if isinstance(part, dict)
            and part.get("type") in {"summary_text", "reasoning_text", "text"}
        )
        if text:
            return text
    return ""


def _native_reasoning_text(message: dict[str, Any]) -> str:
    metadata = message.get("message_metadata")
    if not isinstance(metadata, dict):
        return ""
    native_blocks = metadata.get("native_blocks")
    if not isinstance(native_blocks, list):
        return ""
    source_format = metadata.get("source_format")
    if source_format == "anthropic":
        return "".join(
            block.get("thinking", "")
            for block in native_blocks
            if isinstance(block, dict) and block.get("type") == "thinking"
        )
    if source_format == "openai_responses":
        return "".join(
            openai_responses_reasoning_text(block)
            for block in native_blocks
            if isinstance(block, dict) and block.get("type") == "reasoning"
        )
    return ""


def reasoning_replay_allowed(
    message: dict[str, Any],
    message_format: str | None,
    model: str | None = None,
) -> bool:
    """Protocol/model switch rule for reusing reasoning content.

    Reasoning is reused when the message came from the same protocol
    (regardless of model) or from a different protocol with the same model id.
    """
    target_format = message_format or "openai_chat"
    metadata = message.get("message_metadata")
    if not isinstance(metadata, dict):
        return target_format == "openai_chat"
    source_format = metadata.get("source_format")
    if source_format == target_format or (
        source_format is None and target_format == "openai_chat"
    ):
        return True
    source_model = metadata.get("source_model")
    return bool(model) and isinstance(source_model, str) and source_model == model


def message_reasoning_text(message: dict[str, Any]) -> str:
    """Return the visible reasoning text of an assistant message."""
    native_text = _native_reasoning_text(message)
    if native_text:
        return native_text
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        return reasoning
    return "".join(
        block.get("text", "")
        for block in message.get("content_blocks") or []
        if isinstance(block, dict) and block.get("type") == "reasoning"
    )


def _normalized_openai_responses_blocks(native_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for block in native_blocks:
        block_type = block.get("type")
        if block_type == "message":
            text = "".join(
                part.get("refusal", "") if part.get("type") == "refusal" else part.get("text", "")
                for part in block.get("content") or []
                if isinstance(part, dict) and part.get("type") in {"output_text", "text", "refusal"}
            )
            if text:
                normalized_message = {"type": "text", "text": text}
                if block.get("phase") is not None:
                    normalized_message["phase"] = block["phase"]
                normalized.append(normalized_message)
            continue
        if block_type == "reasoning":
            summary = openai_responses_reasoning_text(block)
            if summary:
                normalized.append({"type": "reasoning", "text": summary})
            else:
                normalized.append({"type": "redacted_reasoning"})
            continue
        if block_type == "function_call":
            normalized.append({
                "type": "tool_call",
                "id": block.get("call_id") or block.get("id", ""),
                "name": block.get("name", ""),
                "arguments": block.get("arguments", ""),
            })
            continue
        normalized.append({
            "type": "native",
            "native_type": block_type,
            "block": copy.deepcopy(block),
        })
    return normalized


def format_anthropic_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tools = _filter_image_tools_for_protocol(tools, "anthropic")
    result = []
    for tool in tools:
        candidates = tool.get("tools", []) if tool.get("type") == "namespace" else [tool]
        for candidate in candidates:
            if "function" in candidate:
                function = candidate["function"]
                formatted = {
                    "name": function.get("name"),
                    "description": function.get("description", ""),
                    "input_schema": _inline_schema_refs(function.get("parameters", {})),
                }
                if function.get("strict") is True:
                    formatted["strict"] = True
            else:
                formatted = {
                    "name": candidate.get("name"),
                    "description": candidate.get("description", ""),
                    "input_schema": _inline_schema_refs(
                        candidate.get("input_schema", candidate.get("inputSchema", {}))
                    ),
                }
                if candidate.get("strict") is True:
                    formatted["strict"] = True
            result.append(formatted)
    return sorted(result, key=lambda item: item.get("name") or "")


def _normalized_anthropic_blocks(native_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for block in native_blocks:
        block_type = block.get("type")
        if block_type == "text":
            normalized.append({"type": "text", "text": block.get("text", "")})
        elif block_type == "thinking":
            normalized.append({"type": "reasoning", "text": block.get("thinking", "")})
        elif block_type == "redacted_thinking":
            normalized.append({"type": "redacted_reasoning"})
        elif block_type == "tool_use":
            normalized.append({
                "type": "tool_call",
                "id": block.get("id", ""),
                "name": block.get("name", ""),
                "arguments": json.dumps(block.get("input", {}), ensure_ascii=False),
            })
        else:
            normalized.append({
                "type": "native",
                "native_type": block_type,
                "block": copy.deepcopy(block),
            })
    return normalized


class OpenAIResponsesClient(AsyncBaseLLMClient):
    def __init__(
        self,
        client: Any,
        model: str,
        reasoning_effort: str = "medium",
        *,
        base_url: str = "",
        api_key: str = "",
        conversation_root: Path | None = None,
    ):
        super().__init__(client, model, reasoning_effort, conversation_root=conversation_root)
        self.base_url = base_url
        self.api_key = api_key

    def format_tools(self, pydantic_tools: list) -> list:
        return format_openai_responses_tools(pydantic_tools)

    async def generate_stream(
        self,
        messages: list,
        tools: list | None = None,
    ):
        instructions, request_items = build_openai_responses_request(
            messages,
            self.conversation_root,
            model=self.model,
        )
        kwargs = {
            "model": self.model,
            "input": request_items,
            "stream": True,
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "reasoning": {
                "effort": self.reasoning_effort,
                "summary": "auto",
            },
            "prompt_cache_key": build_openai_prompt_cache_key(
                api_key=self.api_key,
                base_url=self.base_url,
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                messages=request_items,
                tools=tools,
                message_format="openai_responses",
                instructions=instructions,
            ),
            "prompt_cache_retention": "24h",
        }
        if instructions:
            kwargs["instructions"] = instructions
        if tools:
            kwargs["tools"] = tools

        configured_max_retries = getattr(self.client, "max_retries", 0)
        max_retries = (
            max(0, configured_max_retries)
            if isinstance(configured_max_retries, int)
            else 0
        )
        retries_taken = 0
        if _is_response_cancelled():
            return
        with _client_request_active():
            while True:
                if _is_response_cancelled():
                    return
                stream = _tracked_async_stream(
                    lambda: self.client.responses.create(**kwargs)
                )
                final_response = None
                tool_calls_started = False
                retry_reason = None
                try:
                    async for event in stream:
                        if _is_response_cancelled():
                            return
                        event_type = event.type
                        if event_type in {"response.output_text.delta", "response.refusal.delta"}:
                            if event.delta:
                                yield {"type": "text", "content": event.delta}
                        elif event_type in {
                            "response.reasoning_summary_text.delta",
                            "response.reasoning_text.delta",
                        }:
                            if event.delta:
                                yield {"type": "reasoning", "content": event.delta}
                        elif event_type == "response.output_item.added":
                            if event.item.type == "function_call" and not tool_calls_started:
                                tool_calls_started = True
                                yield {"type": "tool_calls"}
                        elif event_type == "response.completed":
                            final_response = event.response
                            break
                        elif event_type in {"response.failed", "response.incomplete"}:
                            response = _to_plain_dict(event.response)
                            detail = response.get("error") or response.get("incomplete_details") or {}
                            retry_reason = _responses_retry_reason(
                                detail.get("code"),
                                detail.get("message") or detail.get("reason"),
                            )
                            if (
                                retry_reason is not None
                                and retries_taken < max_retries
                            ):
                                break
                            raise RuntimeError(f"OpenAI Responses {event_type}: {json.dumps(detail, ensure_ascii=False)}")
                        elif event_type == "error":
                            retry_reason = _responses_retry_reason(
                                getattr(event, "code", None),
                                getattr(event, "message", None),
                            )
                            if (
                                retry_reason is not None
                                and retries_taken < max_retries
                            ):
                                break
                            raise RuntimeError(f"OpenAI Responses error ({event.code}): {event.message}")
                except _LLMRequestCancelled:
                    return
                except (APIError, httpx.RequestError) as exc:
                    retry_reason = (
                        _responses_api_error_reason(exc)
                        if isinstance(exc, APIError) else "connection error"
                    )
                    if (
                        retry_reason is None
                        or retries_taken >= max_retries
                    ):
                        raise
                finally:
                    await stream.aclose()

                if final_response is not None:
                    break
                if retry_reason is None:
                    if retries_taken >= max_retries:
                        raise RuntimeError("OpenAI Responses stream ended without a terminal response.completed event.")
                    retry_reason = "missing response.completed"
                if _is_response_cancelled():
                    return
                retries_taken += 1
                _set_client_request_retry(retries_taken, max_retries, None, retry_reason)
                await asyncio.sleep(min(0.5 * (2 ** (retries_taken - 1)), 8.0))

        native_blocks = [
            _to_plain_dict(block)
            for block in final_response.output
        ]
        content_blocks = _normalized_openai_responses_blocks(native_blocks)
        text = "".join(block["text"] for block in content_blocks if block["type"] == "text")
        reasoning = "".join(block["text"] for block in content_blocks if block["type"] == "reasoning")
        assistant_tool_calls = []
        tool_calls = []
        for block in native_blocks:
            if block.get("type") != "function_call":
                continue
            arguments = block.get("arguments", "")
            if isinstance(arguments, dict):
                arguments = json.dumps(arguments, ensure_ascii=False)
            call_id = block.get("call_id") or block.get("id", "")
            assistant_tool_call = {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": block.get("name", ""),
                    "arguments": arguments,
                },
            }
            assistant_tool_calls.append(assistant_tool_call)
            tool_calls.append({
                "id": call_id,
                "name": block.get("name", ""),
                "arguments": arguments,
                "raw": copy.deepcopy(block),
            })

        result = build_llm_result(
            text=text,
            reasoning=reasoning,
            tool_calls=tool_calls,
            assistant_tool_calls=assistant_tool_calls,
            content_blocks=content_blocks,
            source_format="openai_responses",
            source_model=self.model,
            native_blocks=native_blocks,
            stop_reason=getattr(final_response, "status", None),
            usage=_to_plain_dict(getattr(final_response, "usage", None)) or None,
        )
        yield {
            "type": "done",
            "result": result,
        }


class AnthropicMessagesClient(AsyncBaseLLMClient):
    def format_tools(self, pydantic_tools: list) -> list:
        return format_anthropic_tools(pydantic_tools)

    async def generate_stream(
        self,
        messages: list,
        tools: list | None = None,
    ):
        system, request_messages = build_anthropic_request_messages(
            messages,
            self.conversation_root,
            model=self.model,
        )
        apply_anthropic_cache_breakpoint(request_messages)
        kwargs = {
            "model": self.model,
            "max_tokens": 64_000,
            "messages": request_messages,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": self.reasoning_effort},
            "cache_control": {"type": "ephemeral"},
        }
        if system:
            kwargs["system"] = [{
                "type": "text",
                "text": system,
                "cache_control": {"type": "ephemeral"},
            }]
        if tools:
            kwargs["tools"] = tools

        configured_max_retries = getattr(self.client, "max_retries", 0)
        max_retries = (
            max(0, configured_max_retries)
            if isinstance(configured_max_retries, int)
            else 0
        )
        retries_taken = 0
        with _client_request_active():
            while True:
                if _is_response_cancelled():
                    return
                try:
                    async with self.client.messages.stream(**kwargs) as stream:
                        tool_calls_started = False
                        async for event in stream:
                            if _is_response_cancelled():
                                return
                            event_type = getattr(event, "type", None)
                            if event_type == "content_block_start":
                                block_type = getattr(event.content_block, "type", None)
                                if block_type == "tool_use" and not tool_calls_started:
                                    tool_calls_started = True
                                    yield {"type": "tool_calls"}
                            elif event_type == "content_block_delta":
                                delta_type = getattr(event.delta, "type", None)
                                if delta_type == "text_delta" and event.delta.text:
                                    yield {"type": "text", "content": event.delta.text}
                                elif delta_type == "thinking_delta" and event.delta.thinking:
                                    yield {"type": "reasoning", "content": event.delta.thinking}
                        final_message = await stream.get_final_message()
                    break
                except _LLMRequestCancelled:
                    return
                except (httpx.HTTPError, json.JSONDecodeError, APIError) as exc:
                    if retries_taken >= max_retries:
                        raise
                    retries_taken += 1
                    _set_client_request_retry(
                        retries_taken,
                        max_retries,
                        None,
                        str(exc),
                    )
                    await asyncio.sleep(min(0.5 * (2 ** (retries_taken - 1)), 8.0))
                    if _is_response_cancelled():
                        return

        native_blocks = [_to_plain_dict(block) for block in final_message.content]
        text = "".join(
            block.get("text", "")
            for block in native_blocks
            if block.get("type") == "text"
        )
        reasoning = "".join(
            block.get("thinking", "")
            for block in native_blocks
            if block.get("type") == "thinking"
        )
        assistant_tool_calls = []
        tool_calls = []
        for block in native_blocks:
            if block.get("type") != "tool_use":
                continue
            arguments = json.dumps(block.get("input", {}), ensure_ascii=False)
            assistant_tool_call = {
                "id": block.get("id", ""),
                "type": "function",
                "function": {
                    "name": block.get("name", ""),
                    "arguments": arguments,
                },
            }
            assistant_tool_calls.append(assistant_tool_call)
            tool_calls.append({
                "id": block.get("id", ""),
                "name": block.get("name", ""),
                "arguments": arguments,
                "raw": copy.deepcopy(block),
            })

        result = build_llm_result(
            text=text,
            reasoning=reasoning,
            tool_calls=tool_calls,
            assistant_tool_calls=assistant_tool_calls,
            content_blocks=_normalized_anthropic_blocks(native_blocks),
            source_format="anthropic",
            source_model=self.model,
            native_blocks=native_blocks,
            stop_reason=final_message.stop_reason,
            usage=_to_plain_dict(final_message.usage),
        )
        yield {
            "type": "done",
            "result": result,
        }


from system.models import ModelConfig, get_current_model_config, get_model_manager
from tools.extra_tools import get_understand_image_model


def _normalize_base_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if not re.search(r"/v[0-9]+$", base_url):
        return f"{base_url}/v1"
    return base_url


def _normalize_anthropic_base_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if re.search(r"/v1$", base_url):
        return base_url[:-3]
    return base_url


def _create_async_chat_client(
    model_config,
    conversation_root: Path | None = None,
    *,
    max_retries: int | None = None,
):
    retries = _LLM_MAX_RETRIES if max_retries is None else max_retries
    client: _TrackedAsyncAnthropic | _TrackedAsyncOpenAI
    if model_config.message_format == "anthropic":
        client = _TrackedAsyncAnthropic(
            base_url=_normalize_anthropic_base_url(model_config.base_url),
            api_key=model_config.api_key,
            timeout=cast(Any, _LLM_TIMEOUT),
            max_retries=retries,
            default_headers={"User-Agent": "MakeCode Agent"},
        )
        return AnthropicMessagesClient(
            client,
            model_config.model_id,
            model_config.reasoning_effort,
            conversation_root=conversation_root,
        )

    normalized_base_url = _normalize_base_url(model_config.base_url)
    client = _TrackedAsyncOpenAI(
        base_url=normalized_base_url,
        api_key=model_config.api_key,
        timeout=cast(Any, _LLM_TIMEOUT),
        max_retries=retries,
        default_headers={"User-Agent": "MakeCode Agent"},
    )
    adapter_cls = (
        OpenAIResponsesClient
        if model_config.message_format == "openai_responses"
        else AsyncChatAPIClient
    )
    return adapter_cls(
        client,
        model_config.model_id,
        model_config.reasoning_effort,
        base_url=normalized_base_url,
        api_key=model_config.api_key,
        conversation_root=conversation_root,
    )


def format_tools_for_current_model(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    current_model = get_current_model_config()
    if current_model is None:
        raise RuntimeError("No model configured. Please use /models to configure a model first.")
    if current_model.message_format == "anthropic":
        return format_anthropic_tools(tools)
    if current_model.message_format == "openai_responses":
        return format_openai_responses_tools(tools)
    return format_openai_tools(tools)


async def close_async_llm_client(client) -> None:
    raw_client = getattr(client, "client", None)
    close = getattr(raw_client, "close", None)
    if close is None:
        return
    result = close()
    if inspect.isawaitable(result):
        await result


def create_current_async_llm_client(conversation_root: Path | None = None):
    current_model = get_current_model_config()
    if current_model is None:
        return None
    return _create_async_chat_client(current_model, conversation_root=conversation_root)


def create_memory_management_llm_client(conversation_root: Path | None = None):
    manager = get_model_manager()
    if manager is None:
        return None
    memory_model = manager.get_memory_recall_model()
    if memory_model is None:
        current_model = manager.get_current_model()
        if current_model is None:
            return None
        return _create_async_chat_client(current_model, conversation_root=conversation_root)
    return _create_async_chat_client(memory_model, conversation_root=conversation_root)


def create_image_understanding_llm_client(conversation_root: Path | None = None):
    manager = get_model_manager()
    if manager is None:
        return None
    vision_model = get_understand_image_model()
    if vision_model is None:
        current_model = manager.get_current_model()
        if current_model is None:
            return None
        return _create_async_chat_client(current_model, conversation_root=conversation_root)
    return _create_async_chat_client(vision_model, conversation_root=conversation_root)


_CONNECTION_STATUS_HINTS = {
    401: "API Key 无效或已过期",
    403: "API Key 没有访问该模型的权限",
    404: "Base URL 或 Model ID 不存在",
    429: "请求被限流或额度不足",
}


def _describe_connection_error(exc: Exception) -> str:
    detail = " ".join(str(exc).split())[:200] or type(exc).__name__
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        hint = _CONNECTION_STATUS_HINTS.get(status, "服务拒绝了请求")
        return f"{hint}（HTTP {status}）：{detail}"
    return f"请求失败（{type(exc).__name__}）：{detail}"


async def check_model_connection(
    model_config: ModelConfig,
    *,
    timeout: float = 30.0,
) -> tuple[bool, str]:
    """用与正式对话相同的适配器发一次最小流式请求，返回 (是否连通, 说明)。

    收到首个流事件即视为连通，随后关闭流以免产生多余用量；不重试，失败立即返回。
    """
    started = time.monotonic()
    client = None
    stream = None
    try:
        client = _create_async_chat_client(model_config, max_retries=0)
        stream = client.generate_stream([{"role": "user", "content": "ping"}], None)
        async with asyncio.timeout(timeout):
            async for _event in stream:
                break
    except TimeoutError:
        return False, f"连接超时（{timeout:.0f}s 内无响应）"
    except Exception as exc:
        return False, _describe_connection_error(exc)
    finally:
        close_stream = getattr(stream, "aclose", None)
        if close_stream is not None:
            with suppress(Exception):
                await close_stream()
        if client is not None:
            with suppress(Exception):
                await close_async_llm_client(client)
    return True, f"连接成功（{time.monotonic() - started:.1f}s）"


def check_model_connection_sync(
    model_config: ModelConfig,
    *,
    timeout: float = 30.0,
) -> tuple[bool, str]:
    """同步入口：在独立线程的事件循环里检测，调用方是否已处于事件循环中都可使用。"""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(
            asyncio.run,
            check_model_connection(model_config, timeout=timeout),
        ).result()
