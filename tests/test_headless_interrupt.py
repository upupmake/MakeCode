"""Headless stream-json 中断与后续轮次集成测试。"""

from __future__ import annotations

import asyncio
import json
import queue
import sys
import threading
from io import StringIO
from types import SimpleNamespace

import system.agent_runtime as runtime_module
import system.stream_cancel as stream_cancel
from system.agent_runtime import AgentRuntime, TurnResult
from system.headless_ask import AskUserChannel
from system.headless_input import StreamJsonInputLoop
from system.models import ModelConfig
from system.output_sinks import StreamJsonWriter
from system.tool_registry import ToolRegistry
from utils.conversations import ConversationStore


class _BlockingStdin:
    def __init__(self):
        self._lines: queue.Queue[str] = queue.Queue()

    def feed(self, payload: dict) -> None:
        self._lines.put(json.dumps(payload, ensure_ascii=False) + "\n")

    def close(self) -> None:
        self._lines.put("")

    def readline(self) -> str:
        return self._lines.get()


async def _wait_for_payload(
    stream: StringIO,
    predicate,
    timeout: float = 3.0,
) -> list[dict]:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        payloads = [
            json.loads(line)
            for line in stream.getvalue().splitlines()
            if line.strip()
        ]
        if any(predicate(payload) for payload in payloads):
            return payloads
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(
                f"Timed out waiting for payload; got {payloads!r}"
            )
        await asyncio.sleep(0.01)


async def _wait_for_results(stream: StringIO, count: int) -> list[dict]:
    deadline = asyncio.get_running_loop().time() + 3
    while True:
        payloads = [
            json.loads(line)
            for line in stream.getvalue().splitlines()
            if line.strip()
        ]
        results = [payload for payload in payloads if payload.get("type") == "result"]
        if len(results) >= count:
            return results
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(
                f"Timed out waiting for {count} result event(s); got {results!r}"
            )
        await asyncio.sleep(0.01)


class _BlockingClient:
    def __init__(self, started: threading.Event):
        self._started = started

    @staticmethod
    def format_tools(tools):
        return tools

    @staticmethod
    def append_assistant_message(messages, raw_message):
        messages.append(raw_message)

    @staticmethod
    def format_tool_result(tool_id, tool_name, output):
        return {
            "role": "tool",
            "tool_call_id": tool_id,
            "name": tool_name,
            "content": output,
        }

    async def generate_stream(self, messages, tools):
        self._started.set()
        await asyncio.Event().wait()
        yield {
            "type": "done",
            "result": SimpleNamespace(
                text="should be cancelled",
                tool_calls=[],
                assistant_message={
                    "role": "assistant",
                    "content": "should be cancelled",
                },
            ),
        }


class _DoneClient:
    def __init__(self, text: str):
        self._text = text

    @staticmethod
    def format_tools(tools):
        return tools

    @staticmethod
    def append_assistant_message(messages, raw_message):
        messages.append(raw_message)

    @staticmethod
    def format_tool_result(tool_id, tool_name, output):
        return {
            "role": "tool",
            "tool_call_id": tool_id,
            "name": tool_name,
            "content": output,
        }

    async def generate_stream(self, messages, tools):
        yield {
            "type": "done",
            "result": SimpleNamespace(
                text=self._text,
                tool_calls=[],
                assistant_message={
                    "role": "assistant",
                    "content": self._text,
                },
            ),
        }


def test_stream_input_interrupt_cancels_turn_and_next_turn_continues(
    tmp_path,
    monkeypatch,
):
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
    monkeypatch.setattr(
        "system.models.get_current_model_config",
        lambda: ModelConfig(
            "https://example.com",
            "key",
            "model",
            message_format="openai_chat",
        ),
    )
    monkeypatch.setattr(
        runtime_module.GLOBAL_MCP_MANAGER,
        "get_registry_snapshot",
        lambda: ([], {}),
    )

    async def scenario():
        stdin = _BlockingStdin()
        monkeypatch.setattr(sys, "stdin", stdin)
        stream = StringIO()
        store = ConversationStore(tmp_path / "conversations")
        store.create()
        session_id = store.active_id
        started = threading.Event()
        clients = [
            _BlockingClient(started),
            _DoneClient("second turn completed"),
        ]
        runtime = AgentRuntime(
            store=store,
            registry=ToolRegistry(
                include_ask_user=False,
                include_delegate_tasks=False,
                include_understand_image=False,
            ),
            llm_client_factory=lambda **kwargs: clients.pop(0),
            headless=True,
        )
        writer = StreamJsonWriter(stream, session_id=session_id)
        input_loop = StreamJsonInputLoop(runtime, writer)
        run_task = asyncio.create_task(input_loop.run())

        stdin.feed({"type": "user", "message": {"role": "user", "content": "first"}})
        assert await asyncio.to_thread(started.wait, 2.0)
        stdin.feed({"type": "control", "action": "interrupt"})

        results = await _wait_for_results(stream, 1)
        assert results[0]["type"] == "result"
        assert results[0]["subtype"] == "cancelled"
        assert results[0]["is_error"] is False
        assert results[0]["result"] == ""
        assert results[0]["session_id"] == session_id

        stdin.feed({"type": "user", "content": "second"})
        results = await _wait_for_results(stream, 2)
        assert results[1]["subtype"] == "success"
        assert results[1]["is_error"] is False
        assert results[1]["result"] == "second turn completed"
        assert results[1]["session_id"] == session_id

        stdin.close()
        exit_code = await asyncio.wait_for(run_task, timeout=3)
        return exit_code, runtime, stream

    exit_code, runtime, stream = asyncio.run(scenario())

    assert exit_code == 0
    assert runtime.messages[-1] == {
        "role": "assistant",
        "content": "second turn completed",
    }
    payloads = [
        json.loads(line)
        for line in stream.getvalue().splitlines()
        if line.strip()
    ]
    assert [payload["type"] for payload in payloads].count("result") == 2


class _AskRuntime:
    def __init__(self, channel: AskUserChannel, after_ask: threading.Event):
        self.channel = channel
        self.after_ask = after_ask
        self.queries: list[str] = []
        self.answers: list[dict] = []

    def _ask_and_record(self) -> dict:
        answer = self.channel.ask(
            "Pick one",
            [{"content": "A", "is_recommended": False}],
        )
        self.answers.append(answer)
        self.after_ask.set()
        return answer

    async def run_turn(self, query, **kwargs):
        self.queries.append(query)
        task = asyncio.current_task()
        stream_cancel.register_response_task(task)
        try:
            if query == "ask":
                await asyncio.to_thread(self._ask_and_record)
                await asyncio.Event().wait()
                return TurnResult(
                    text="ask finished",
                    session_id="conv_test",
                    messages=[],
                )
            return TurnResult(
                text=f"next: {query}",
                session_id="conv_test",
                messages=[],
            )
        except asyncio.CancelledError:
            return TurnResult(
                text="",
                session_id="conv_test",
                messages=[],
                cancelled=True,
            )
        finally:
            stream_cancel.unregister_response_task(task)


def test_stream_input_ask_user_response_then_interrupt_cancels_turn(
    monkeypatch,
):
    async def scenario():
        stdin = _BlockingStdin()
        monkeypatch.setattr(sys, "stdin", stdin)
        stream = StringIO()
        writer = StreamJsonWriter(stream, session_id="conv_test")
        channel = AskUserChannel(answer_format="stream-json", writer=writer)
        after_ask = threading.Event()
        runtime = _AskRuntime(channel, after_ask)
        input_loop = StreamJsonInputLoop(runtime, writer, ask_channel=channel)
        run_task = asyncio.create_task(input_loop.run())

        stdin.feed({"type": "user", "content": "ask"})
        payloads = await _wait_for_payload(
            stream,
            lambda payload: payload.get("type") == "control_request",
        )
        request = next(
            payload for payload in payloads
            if payload.get("type") == "control_request"
        )
        stdin.feed(
            {
                "type": "control_response",
                "request_id": request["request_id"],
                "response": {"choice": "<cancelled>"},
            }
        )
        stdin.feed({"type": "control", "action": "interrupt"})

        results = await _wait_for_results(stream, 1)
        assert results[0]["subtype"] == "cancelled"
        assert results[0]["is_error"] is False
        assert await asyncio.to_thread(after_ask.wait, 2.0)
        assert runtime.answers == [{"choice": "<cancelled>"}]

        stdin.feed({"type": "user", "content": "next"})
        results = await _wait_for_results(stream, 2)
        assert results[1]["subtype"] == "success"
        assert results[1]["result"] == "next: next"

        stdin.close()
        return await asyncio.wait_for(run_task, timeout=3), runtime, stream

    exit_code, runtime, stream = asyncio.run(scenario())
    stream_cancel.reset_cancel()

    assert exit_code == 0
    assert runtime.queries == ["ask", "next"]
    assert not any(
        json.loads(line).get("type") == "error"
        for line in stream.getvalue().splitlines()
        if line.strip()
    )


def test_stream_input_ask_user_interrupt_then_late_response_does_not_hang(
    monkeypatch,
):
    async def scenario():
        stdin = _BlockingStdin()
        monkeypatch.setattr(sys, "stdin", stdin)
        stream = StringIO()
        writer = StreamJsonWriter(stream, session_id="conv_test")
        channel = AskUserChannel(answer_format="stream-json", writer=writer)
        after_ask = threading.Event()
        runtime = _AskRuntime(channel, after_ask)
        input_loop = StreamJsonInputLoop(runtime, writer, ask_channel=channel)
        run_task = asyncio.create_task(input_loop.run())

        stdin.feed({"type": "user", "content": "ask"})
        payloads = await _wait_for_payload(
            stream,
            lambda payload: payload.get("type") == "control_request",
        )
        request = next(
            payload for payload in payloads
            if payload.get("type") == "control_request"
        )
        stdin.feed({"type": "control", "action": "interrupt"})
        assert await asyncio.to_thread(after_ask.wait, 2.0)

        # Late response for the already-cancelled ask must be ignored.
        stdin.feed(
            {
                "type": "control_response",
                "request_id": request["request_id"],
                "response": {"choice": "A"},
            }
        )
        stdin.feed({"type": "control", "action": "interrupt"})
        results = await _wait_for_results(stream, 1)
        assert results[0]["subtype"] == "cancelled"
        assert runtime.answers == [{"choice": "<cancelled>"}]

        stdin.feed({"type": "user", "content": "next"})
        results = await _wait_for_results(stream, 2)
        assert results[1]["subtype"] == "success"
        assert results[1]["result"] == "next: next"

        stdin.close()
        return await asyncio.wait_for(run_task, timeout=3), runtime, stream

    exit_code, runtime, stream = asyncio.run(scenario())
    stream_cancel.reset_cancel()

    assert exit_code == 0
    assert runtime.queries == ["ask", "next"]
    payloads = [
        json.loads(line)
        for line in stream.getvalue().splitlines()
        if line.strip()
    ]
    assert not any(payload.get("type") == "error" for payload in payloads)
