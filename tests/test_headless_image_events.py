"""Headless stream-json 图片工具事件回归测试。"""

from __future__ import annotations

import asyncio
import json
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest

import system.agent_runtime as runtime_module
from system.agent_runtime import AgentRuntime
from system.models import ModelConfig
from system.output_sinks import StreamJsonWriter
from system.tool_registry import ToolRegistry
from utils.conversations import ConversationStore
from utils.llm_client import AsyncBaseLLMClient


@pytest.fixture(autouse=True)
def isolate_runtime_workspace(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime_module, "get_memory_pre_recall", lambda: False)
    monkeypatch.setattr(
        runtime_module.tasks_module,
        "activate_conversation",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        runtime_module.teams_module,
        "activate_conversation",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        runtime_module.SKILL_LOADER,
        "refresh_workspace",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(runtime_module.paths, "workdir", lambda: tmp_path)


class _StreamingClient:
    def __init__(self, responses):
        self._responses = [
            response if isinstance(response, list) else [response]
            for response in responses
        ]

    def format_tools(self, tools):
        return tools

    def append_assistant_message(self, messages, raw_message):
        messages.append(raw_message)

    def format_tool_result(self, tool_id, tool_name, output):
        return AsyncBaseLLMClient.format_tool_result(
            None,
            tool_id,
            tool_name,
            output,
        )

    async def generate_stream(self, messages, tools):
        for event in self._responses.pop(0):
            yield event


def _tool_call(tool_id, name, arguments):
    return {"id": tool_id, "name": name, "arguments": arguments}


def _tool_done(*tool_calls):
    return {
        "type": "done",
        "result": SimpleNamespace(
            text="",
            tool_calls=list(tool_calls),
            assistant_message={"role": "assistant", "content": None},
        ),
    }


def _done(text):
    return {
        "type": "done",
        "result": SimpleNamespace(
            text=text,
            tool_calls=[],
            assistant_message={"role": "assistant", "content": text},
        ),
    }


def _run_headless_turn(tmp_path, monkeypatch, client, *, message_format):
    monkeypatch.setattr(
        "system.models.get_current_model_config",
        lambda: ModelConfig(
            "https://example.com",
            "key",
            "model",
            message_format=message_format,
        ),
    )
    store = ConversationStore(tmp_path / "conversations")
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id="conv_test")
    runtime = AgentRuntime(
        store=store,
        registry=ToolRegistry(
            include_ask_user=False,
            include_understand_image=True,
        ),
        llm_client_factory=lambda **kwargs: client,
        event_handler=writer.handle_runtime_event,
        headless=True,
    )
    result = asyncio.run(runtime.run_turn("look at this"))
    payloads = [
        json.loads(line)
        for line in stream.getvalue().splitlines()
        if line.strip()
    ]
    return result, payloads


def test_headless_view_image_events_use_matching_ids_and_text_content(
    tmp_path,
    monkeypatch,
):
    png = tmp_path / "shot.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nimage")
    monkeypatch.setattr(
        "tools.understand_image.safe_path",
        lambda path, tool_name="": Path(path).resolve(),
    )
    monkeypatch.setattr("tools.view_image.is_understand_image_enabled", lambda: True)
    client = _StreamingClient([
        _tool_done(_tool_call("call_1", "ViewImage", {"image_url": str(png)})),
        _done("seen"),
    ])

    result, payloads = _run_headless_turn(
        tmp_path,
        monkeypatch,
        client,
        message_format="openai_responses",
    )

    assert result.is_error is False
    tool_use = next(payload for payload in payloads if payload["type"] == "tool_use")
    assert tool_use["id"] == "call_1"
    assert tool_use["name"] == "ViewImage"
    assert tool_use["input"] == {"image_url": str(png)}
    tool_result = next(
        payload for payload in payloads if payload["type"] == "tool_result"
    )
    assert tool_result["tool_use_id"] == tool_use["id"]
    assert tool_result["name"] == "ViewImage"
    assert isinstance(tool_result["content"], str)
    assert "Loaded 1 image(s) for native inspection: shot.png" in tool_result["content"]
    assert "[图片：shot.png]" in tool_result["content"]
    assert tool_result["is_error"] is False
    assert not any(payload["type"] == "error" for payload in payloads)
    statuses = [
        payload["status"] for payload in payloads if payload["type"] == "tool_status"
    ]
    assert statuses == ["start", "completed"]
    assistant_messages = [
        payload["message"] for payload in payloads if payload["type"] == "assistant"
    ]
    assert assistant_messages[-1]["content"] == "seen"


def test_headless_view_image_error_is_tool_result_not_terminal_error(
    tmp_path,
    monkeypatch,
):
    missing = tmp_path / "missing.png"
    monkeypatch.setattr(
        "tools.understand_image.safe_path",
        lambda path, tool_name="": Path(path).resolve(),
    )
    monkeypatch.setattr("tools.view_image.is_understand_image_enabled", lambda: True)
    client = _StreamingClient([
        _tool_done(_tool_call("call_bad", "ViewImage", {"image_url": str(missing)})),
        _done("failed"),
    ])

    result, payloads = _run_headless_turn(
        tmp_path,
        monkeypatch,
        client,
        message_format="openai_responses",
    )

    assert result.is_error is False
    tool_result = next(
        payload for payload in payloads if payload["type"] == "tool_result"
    )
    assert tool_result["tool_use_id"] == "call_bad"
    assert tool_result["name"] == "ViewImage"
    assert tool_result["is_error"] is True
    assert isinstance(tool_result["content"], str)
    assert tool_result["content"].startswith("Error: Image 1")
    assert "Image file not found" in tool_result["content"]
    assert not any(payload["type"] == "error" for payload in payloads)
    statuses = [
        payload["status"] for payload in payloads if payload["type"] == "tool_status"
    ]
    assert statuses == ["start", "error"]


def test_headless_understand_image_disabled_error_is_tool_result(
    tmp_path,
    monkeypatch,
):
    png = tmp_path / "shot.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nimage")
    monkeypatch.setattr(
        "tools.understand_image.is_understand_image_enabled",
        lambda: False,
    )
    client = _StreamingClient([
        _tool_done(
            _tool_call(
                "call_understand",
                "UnderstandImage",
                {"prompt": "color?", "image_url": str(png)},
            )
        ),
        _done("failed"),
    ])

    result, payloads = _run_headless_turn(
        tmp_path,
        monkeypatch,
        client,
        message_format="openai_chat",
    )

    assert result.is_error is False
    tool_result = next(
        payload for payload in payloads if payload["type"] == "tool_result"
    )
    assert tool_result["tool_use_id"] == "call_understand"
    assert tool_result["name"] == "UnderstandImage"
    assert tool_result["is_error"] is True
    assert tool_result["content"] == (
        "Error: Image input is disabled. Enable it in /extra-tools first."
    )
    assert not any(payload["type"] == "error" for payload in payloads)
