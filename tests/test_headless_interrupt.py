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


async def _wait_for_payload_count(
    stream: StringIO,
    predicate,
    count: int,
    timeout: float = 3.0,
) -> list[dict]:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        payloads = [
            json.loads(line)
            for line in stream.getvalue().splitlines()
            if line.strip()
        ]
        if len([payload for payload in payloads if predicate(payload)]) >= count:
            return payloads
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(
                f"Timed out waiting for {count} matching payloads; got {payloads!r}"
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


class _CancelAwareEmptyClient(_BlockingClient):
    def __init__(self):
        super().__init__(threading.Event())

    async def generate_stream(self, messages, tools):
        self._started.set()
        while not stream_cancel.is_cancelled():
            await asyncio.sleep(0.005)
        return
        yield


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
        stdin.feed(
            {
                "type": "control",
                "action": "interrupt",
                "request_id": "req-cancel-1",
            }
        )

        results = await _wait_for_results(stream, 1)
        payloads = [
            json.loads(line)
            for line in stream.getvalue().splitlines()
            if line.strip()
        ]
        ack = next(
            payload for payload in payloads if payload.get("type") == "control_ack"
        )
        assert ack == {
            "type": "control_ack",
            "action": "interrupt",
            "status": "accepted",
            "scope": "turn",
            "reason": "active_turn",
            "request_id": "req-cancel-1",
            "turn_id": "turn_1",
            "session_id": session_id,
        }
        assert payloads.index(ack) < payloads.index(results[0])
        assert results[0]["type"] == "result"
        assert results[0]["subtype"] == "cancelled"
        assert results[0]["is_error"] is False
        assert results[0]["result"] == ""
        assert results[0]["session_id"] == session_id
        assert results[0]["turn_id"] == "turn_1"

        stdin.feed(
            {
                "type": "user",
                "content": "second",
                "turn_id": "client-turn-2",
            }
        )
        results = await _wait_for_results(stream, 2)
        assert results[1]["subtype"] == "success"
        assert results[1]["is_error"] is False
        assert results[1]["result"] == "second turn completed"
        assert results[1]["session_id"] == session_id
        assert results[1]["turn_id"] == "client-turn-2"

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
    assert [payload["type"] for payload in payloads].count("control_ack") == 1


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


class _AckRuntime:
    def __init__(self):
        self.started = threading.Event()
        self.queries: list[str] = []

    async def run_turn(self, query, *, turn_id=None, **kwargs):
        self.queries.append(query)
        task = asyncio.current_task()
        stream_cancel.register_response_task(task)
        try:
            if query == "block":
                self.started.set()
                await asyncio.Event().wait()
                return TurnResult(
                    text="unexpected",
                    session_id="conv_test",
                    messages=[],
                    turn_id=turn_id,
                )
            return TurnResult(
                text=f"ok:{query}",
                session_id="conv_test",
                messages=[],
                turn_id=turn_id,
            )
        except asyncio.CancelledError:
            return TurnResult(
                text="",
                session_id="conv_test",
                messages=[],
                cancelled=True,
                turn_id=turn_id,
            )
        finally:
            stream_cancel.unregister_response_task(task)


def test_stream_input_interrupt_ack_mismatch_idle_and_turn_id_echo(
    monkeypatch,
):
    async def scenario():
        stdin = _BlockingStdin()
        monkeypatch.setattr(sys, "stdin", stdin)
        stream = StringIO()
        writer = StreamJsonWriter(stream, session_id="conv_test")
        runtime = _AckRuntime()
        input_loop = StreamJsonInputLoop(runtime, writer)
        run_task = asyncio.create_task(input_loop.run())

        stdin.feed({"type": "user", "content": "block", "turn_id": "turn-A"})
        assert await asyncio.to_thread(runtime.started.wait, 2.0)
        stdin.feed(
            {
                "type": "control",
                "action": "interrupt",
                "request_id": "req-skip",
                "turn_id": "turn-WRONG",
            }
        )
        payloads = await _wait_for_payload_count(
            stream,
            lambda payload: payload.get("type") == "control_ack",
            1,
        )
        acks = [
            payload for payload in payloads
            if payload.get("type") == "control_ack"
        ]
        assert acks[0] == {
            "type": "control_ack",
            "action": "interrupt",
            "status": "skipped",
            "scope": "none",
            "reason": "turn_id_mismatch",
            "request_id": "req-skip",
            "turn_id": "turn-A",
            "session_id": "conv_test",
        }
        assert not any(
            payload.get("type") == "result" for payload in payloads
        )

        # Old clients without request_id/turn_id remain supported.
        stdin.feed({"type": "control", "action": "interrupt"})
        payloads = await _wait_for_payload_count(
            stream,
            lambda payload: payload.get("type") == "control_ack",
            2,
        )
        acks = [
            payload for payload in payloads
            if payload.get("type") == "control_ack"
        ]
        assert acks[1] == {
            "type": "control_ack",
            "action": "interrupt",
            "status": "accepted",
            "scope": "turn",
            "reason": "active_turn",
            "turn_id": "turn-A",
            "session_id": "conv_test",
        }
        results = await _wait_for_results(stream, 1)
        assert results[0]["subtype"] == "cancelled"
        assert results[0]["turn_id"] == "turn-A"

        stdin.feed(
            {
                "type": "control",
                "action": "interrupt",
                "request_id": "req-idle",
            }
        )
        payloads = await _wait_for_payload_count(
            stream,
            lambda payload: payload.get("type") == "control_ack",
            3,
        )
        acks = [
            payload for payload in payloads
            if payload.get("type") == "control_ack"
        ]
        assert acks[2] == {
            "type": "control_ack",
            "action": "interrupt",
            "status": "idle",
            "scope": "none",
            "reason": "no_active_turn",
            "request_id": "req-idle",
            "session_id": "conv_test",
        }
        assert len([payload for payload in payloads if payload.get("type") == "result"]) == 1

        stdin.feed({"type": "user", "content": "next", "turn_id": "turn-B"})
        results = await _wait_for_results(stream, 2)
        assert results[1]["subtype"] == "success"
        assert results[1]["result"] == "ok:next"
        assert results[1]["turn_id"] == "turn-B"
        assert runtime.queries == ["block", "next"]

        stdin.close()
        return await asyncio.wait_for(run_task, timeout=3)

    exit_code = asyncio.run(scenario())
    stream_cancel.reset_cancel()
    assert exit_code == 0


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

        stdin.feed({"type": "user", "content": "ask", "turn_id": "turn-ask"})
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
        payloads = [
            json.loads(line)
            for line in stream.getvalue().splitlines()
            if line.strip()
        ]
        acks = [
            payload for payload in payloads
            if payload.get("type") == "control_ack"
        ]
        assert acks == [
            {
                "type": "control_ack",
                "action": "interrupt",
                "status": "accepted",
                "scope": "turn",
                "reason": "active_turn",
                "turn_id": "turn-ask",
                "session_id": "conv_test",
            }
        ]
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

        stdin.feed({"type": "user", "content": "ask", "turn_id": "turn-ask"})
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
        payloads = [
            json.loads(line)
            for line in stream.getvalue().splitlines()
            if line.strip()
        ]
        acks = [
            payload for payload in payloads
            if payload.get("type") == "control_ack"
        ]
        assert [(ack["status"], ack["scope"], ack["reason"]) for ack in acks] == [
            ("accepted", "ask_user", "ask_user_pending"),
            ("accepted", "turn", "active_turn"),
        ]
        turn_ack_index = next(
            index for index, payload in enumerate(payloads)
            if payload.get("type") == "control_ack"
            and payload.get("scope") == "turn"
        )
        cancelled_result_index = next(
            index for index, payload in enumerate(payloads)
            if payload.get("type") == "result"
        )
        assert turn_ack_index < cancelled_result_index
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


def test_stream_json_writer_and_parser_echo_optional_turn_id():
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id="conv_test")
    writer.write_result(
        TurnResult(
            text="ok",
            session_id="conv_test",
            messages=[],
            turn_id="turn_custom",
        )
    )
    payload = json.loads(stream.getvalue())
    assert payload["turn_id"] == "turn_custom"

    kind, message = StreamJsonInputLoop._parse_line(
        json.dumps({"type": "user", "content": "hi", "turn_id": " turn_x "})
    )
    assert kind == "user"
    assert message["turn_id"] == "turn_x"
    kind, message = StreamJsonInputLoop._parse_line(
        json.dumps(
            {
                "type": "user",
                "message": {"role": "user", "content": "hi"},
                "turn_id": "turn_y",
            }
        )
    )
    assert kind == "user"
    assert message["turn_id"] == "turn_y"
    kind, message = StreamJsonInputLoop._parse_line(
        json.dumps({"type": "user", "content": "hi", "turn_id": "  "})
    )
    assert kind == "error"
    assert "turn_id" in message


def test_stream_input_early_interrupt_before_model_event_cancels_and_keeps_loop_alive(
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
        clients = [_CancelAwareEmptyClient(), _DoneClient("recovered")]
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

        stdin.feed({"type": "user", "content": "early"})
        deadline = asyncio.get_running_loop().time() + 2
        while not runtime.is_turn_active():
            if asyncio.get_running_loop().time() >= deadline:
                raise AssertionError("turn did not become active")
            await asyncio.sleep(0.001)
        # Cancel immediately without waiting for any model stream event.
        stdin.feed(
            {
                "type": "control",
                "action": "interrupt",
                "request_id": "req-early",
            }
        )
        payloads = await _wait_for_payload_count(
            stream,
            lambda payload: payload.get("type") == "control_ack",
            1,
        )
        ack = next(
            payload for payload in payloads
            if payload.get("type") == "control_ack"
        )
        assert ack["status"] == "accepted"
        assert ack["scope"] == "turn"
        assert ack["request_id"] == "req-early"
        results = await _wait_for_results(stream, 1)
        assert results[0]["subtype"] == "cancelled"
        assert results[0]["is_error"] is False

        stdin.feed({"type": "user", "content": "after"})
        results = await _wait_for_results(stream, 2)
        assert results[1]["subtype"] == "success"
        assert results[1]["result"] == "recovered"

        stdin.close()
        return await asyncio.wait_for(run_task, timeout=3)

    exit_code = asyncio.run(scenario())
    stream_cancel.reset_cancel()
    assert exit_code == 0


def test_agent_loop_treats_cancelled_empty_stream_as_cancelled():
    class EmptyClient:
        async def generate_stream(self, messages, tools):
            if False:
                yield {}

    runtime = AgentRuntime(
        registry=ToolRegistry(
            include_ask_user=False,
            include_delegate_tasks=False,
            include_understand_image=False,
        )
    )

    async def scenario():
        stream_cancel.start_cancel_listener()
        try:
            assert stream_cancel.cancel_current_response() is True
            return await runtime._agent_loop(EmptyClient(), [])
        finally:
            stream_cancel.stop_cancel_listener()
            stream_cancel.reset_cancel()

    text, cancelled = asyncio.run(scenario())
    assert text == ""
    assert cancelled is True
