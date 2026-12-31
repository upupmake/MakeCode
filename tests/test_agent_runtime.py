import asyncio
import copy
from types import SimpleNamespace

import pytest

import system.agent_runtime as runtime_module
from system.agent_runtime import AgentRuntime
from system.tool_progress import emit_tool_progress
from system.tool_registry import ToolRegistry
from utils.conversations import ConversationStore
from utils.skills import SkillInvocationError


class FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)

    def format_tools(self, tools):
        return tools

    def append_assistant_message(self, messages, raw_message):
        messages.append(raw_message)

    def format_tool_result(self, tool_id, tool_name, output):
        return {
            "role": "tool",
            "tool_call_id": tool_id,
            "name": tool_name,
            "content": output,
        }

    async def generate_stream(self, messages, tools):
        for event in self._responses.pop(0):
            yield event


class BlockingClient(FakeClient):
    def __init__(self):
        super().__init__([])
        self.started = asyncio.Event()

    async def generate_stream(self, messages, tools):
        self.started.set()
        await asyncio.Event().wait()
        yield


def _done(text):
    return {
        "type": "done",
        "result": SimpleNamespace(
            text=text,
            tool_calls=[],
            assistant_message={"role": "assistant", "content": text},
        ),
    }


def _fake_client(*responses):
    return FakeClient(responses)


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


def test_run_turn_emits_text_and_persists_session(tmp_path):
    store = ConversationStore(tmp_path / "conversations")
    events = []
    runtime = AgentRuntime(
        store=store,
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=lambda **kwargs: _fake_client(
            [
                {"type": "text", "content": "hello "},
                {"type": "text", "content": "world"},
                _done("hello world"),
            ]
        ),
        event_handler=events.append,
    )

    result = asyncio.run(runtime.run_turn("hi"))

    assert result.is_error is False
    assert result.text == "hello world"
    assert result.session_id == store.active_id
    assert [event["type"] for event in events] == [
        "text_delta",
        "text_delta",
        "assistant_done",
    ]
    snapshot = store.load(store.active_path)
    assert snapshot.messages[-1] == {"role": "assistant", "content": "hello world"}
    assert snapshot.runtime is not None


@pytest.mark.parametrize(
    ("query", "expected_query"),
    [("给出实现方案", "给出实现方案"), ("", "/demo")],
)
def test_run_turn_loads_explicit_skill(
    tmp_path,
    monkeypatch,
    query,
    expected_query,
):
    recall_queries = []

    async def record_recall(value):
        recall_queries.append(value)

    monkeypatch.setattr(
        runtime_module.SKILL_LOADER,
        "render_user_invocation",
        lambda name: f'<skill name="{name}">\nBODY\n</skill>',
    )
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=lambda **kwargs: _fake_client([_done("ok")]),
    )
    monkeypatch.setattr(runtime, "_recall", record_recall)

    result = asyncio.run(runtime.run_turn(query, skill_name="demo"))

    users = [message for message in result.messages if message.get("role") == "user"]
    assert users == [
        {
            "role": "user",
            "content": (
                f'<skill name="demo">\nBODY\n</skill>\n\nUser: {expected_query}'
            ),
            "message_metadata": {
                "display_content": expected_query,
                "skill_command": True,
                "skill_name": "demo",
            },
        }
    ]
    assert recall_queries == [expected_query]
    assert result.text == "ok"


def test_run_turn_falls_back_when_skill_cannot_load(tmp_path, monkeypatch):
    def fail(name):
        raise SkillInvocationError(f"Unknown or disabled skill '{name}'")

    monkeypatch.setattr(
        runtime_module.SKILL_LOADER,
        "render_user_invocation",
        fail,
    )
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=lambda **kwargs: _fake_client([_done("ok")]),
    )

    result = asyncio.run(runtime.run_turn("hi", skill_name="missing"))

    assert result.is_error is False
    assert result.text == "ok"
    users = [message for message in result.messages if message.get("role") == "user"]
    assert users == [
        {
            "role": "user",
            "content": (
                "The skill 'missing' was not loaded successfully.\n\nUser: hi"
            ),
            "message_metadata": {
                "display_content": "hi",
                "skill_command": True,
                "skill_name": "missing",
            },
        }
    ]
    assert runtime.is_turn_active() is False


def test_run_turn_prepends_skill_text_before_image_blocks(tmp_path, monkeypatch):
    from utils.vision import store_image_bytes_attachment

    store = ConversationStore(tmp_path / "conversations")
    store.create()
    assert store.active_root is not None
    image_block = store_image_bytes_attachment(
        store.active_root,
        b"\x89PNG\r\n\x1a\nimage",
        "shot.png",
        "image/png",
    )
    monkeypatch.setattr(
        runtime_module.SKILL_LOADER,
        "render_user_invocation",
        lambda name: f'<skill name="{name}">\nBODY\n</skill>',
    )
    runtime = AgentRuntime(
        store=store,
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=lambda **kwargs: _fake_client([_done("ok")]),
    )

    result = asyncio.run(runtime.run_turn("look", skill_name="demo", images=[image_block]))

    user_message = next(
        message for message in result.messages if message.get("role") == "user"
    )
    assert user_message["content"] == [
        {
            "type": "text",
            "text": '<skill name="demo">\nBODY\n</skill>\n\nUser: look',
        },
        image_block,
    ]
    assert user_message["message_metadata"]["skill_command"] is True
    assert user_message["message_metadata"]["skill_name"] == "demo"
    assert user_message["message_metadata"]["display_content"] == (
        "look [图片：shot.png]"
    )


def test_run_turn_reports_missing_model(tmp_path):
    store = ConversationStore(tmp_path / "conversations")
    runtime = AgentRuntime(
        store=store,
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=lambda **kwargs: None,
    )

    result = asyncio.run(runtime.run_turn("hi"))

    assert result.is_error is True
    assert result.error == "No model configured"
    assert result.session_id == store.active_id


def test_cancel_current_response_cancels_running_turn(tmp_path, monkeypatch):
    import system.stream_cancel as stream_cancel

    monkeypatch.setattr(stream_cancel, "post_tui", lambda *args, **kwargs: None)
    store = ConversationStore(tmp_path / "conversations")

    async def scenario():
        client = BlockingClient()
        runtime = AgentRuntime(
            store=store,
            registry=ToolRegistry(include_ask_user=False),
            llm_client_factory=lambda **kwargs: client,
        )
        stream_cancel.start_cancel_listener()
        try:
            task = asyncio.create_task(runtime.run_turn("hi"))
            await client.started.wait()
            assert stream_cancel.cancel_current_response() is True
            return await asyncio.wait_for(task, timeout=2)
        finally:
            stream_cancel.stop_cancel_listener()

    result = asyncio.run(scenario())

    assert result.cancelled is True
    assert result.is_error is False
    assert result.text == ""


def test_turn_snapshots_are_available_while_running(tmp_path):
    store = ConversationStore(tmp_path / "conversations")
    client = BlockingClient()

    async def scenario():
        runtime = AgentRuntime(
            store=store,
            registry=ToolRegistry(include_ask_user=False),
            llm_client_factory=lambda **kwargs: client,
        )
        task = asyncio.create_task(runtime.run_turn("hi"))
        await client.started.wait()

        assert runtime.is_turn_active() is True
        assert runtime.messages_snapshot()[-1] == {
            "role": "user",
            "content": "hi",
        }
        assert isinstance(runtime.tool_definitions_snapshot(), list)

        task.cancel()
        result = await task
        assert result.cancelled is True
        assert runtime.is_turn_active() is False

    asyncio.run(scenario())


def test_restore_loads_snapshot_messages(tmp_path):
    store = ConversationStore(tmp_path / "conversations")
    path = store.save_messages(
        [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "previous"},
        ]
    )
    snapshot = store.load(path)
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
    )

    runtime.restore(snapshot)

    assert runtime.messages == snapshot.messages
    assert runtime.store.active_id == snapshot.conversation_id


def test_system_prompt_includes_headless_note_and_append_prompt(tmp_path):
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        append_system_prompt="APPENDED MARKER",
        headless=True,
    )

    prompt = runtime._system_prompt()

    assert "APPENDED MARKER" in prompt
    assert "# Headless Mode" in prompt


def test_system_prompt_is_built_once_for_cache_stability(tmp_path, monkeypatch):
    calls = []

    def fake_prompt(workdir, label, plan_mode=False):
        calls.append(workdir)
        return f"prompt-{len(calls)}"

    monkeypatch.setattr(runtime_module, "get_orchestrator_system_prompt", fake_prompt)
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        headless=True,
    )

    first = runtime._system_prompt()
    second = runtime._system_prompt()

    assert first == second
    assert len(calls) == 1


def test_run_turn_aggregates_provider_usage(tmp_path):
    class UsageClient(FakeClient):
        async def generate_stream(self, messages, tools):
            yield {
                "type": "done",
                "result": SimpleNamespace(
                    text="ok",
                    tool_calls=[],
                    assistant_message={"role": "assistant", "content": "ok"},
                    usage={
                        "input_tokens": 100,
                        "input_tokens_details": {"cached_tokens": 60},
                        "output_tokens": 5,
                    },
                ),
            }

    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=lambda **kwargs: UsageClient([]),
    )

    result = asyncio.run(runtime.run_turn("hi"))

    assert result.usage["input_tokens"] == 100
    assert result.usage["cached_tokens"] == 60
    assert result.usage["uncached_input_tokens"] == 40
    assert result.usage["output_tokens"] == 5
    assert result.usage["context_tokens"] > 0


def test_anthropic_usage_is_normalized_to_total_input(tmp_path):
    class UsageClient(FakeClient):
        async def generate_stream(self, messages, tools):
            yield {
                "type": "done",
                "result": SimpleNamespace(
                    text="ok",
                    tool_calls=[],
                    assistant_message={"role": "assistant", "content": "ok"},
                    usage={
                        "input_tokens": 41,
                        "cache_read_input_tokens": 17280,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": 3,
                    },
                ),
            }

    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=lambda **kwargs: UsageClient([]),
    )

    result = asyncio.run(runtime.run_turn("hi"))

    assert result.usage["input_tokens"] == 17321
    assert result.usage["cached_tokens"] == 17280
    assert result.usage["uncached_input_tokens"] == 41
    assert result.usage["output_tokens"] == 3


def test_run_turn_emits_reasoning_delta_with_envelope(tmp_path):
    events = []
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=lambda **kwargs: _fake_client(
            [
                {"type": "reasoning", "content": "thinking"},
                _done("ok"),
            ]
        ),
        event_handler=events.append,
    )

    asyncio.run(runtime.run_turn("hi"))

    reasoning = [event for event in events if event["type"] == "reasoning_delta"]
    assert len(reasoning) == 1
    assert reasoning[0]["text"] == "thinking"
    assert reasoning[0]["seq"] >= 1
    assert reasoning[0]["ts"].endswith("Z")
    assert reasoning[0]["turn_id"] == "turn_1"
    assert [event["type"] for event in events] == [
        "reasoning_delta",
        "assistant_done",
    ]


def test_run_turn_emits_usage_event_per_model_request(tmp_path, monkeypatch):
    events = []
    client = FakeClient(
        [
            [
                {
                    "type": "done",
                    "result": SimpleNamespace(
                        text="",
                        tool_calls=[_call("t1", "EchoInjection", {})],
                        assistant_message={"role": "assistant", "content": None},
                        usage={
                            "input_tokens": 100,
                            "input_tokens_details": {"cached_tokens": 60},
                            "output_tokens": 5,
                        },
                    ),
                }
            ],
            [
                {
                    "type": "done",
                    "result": SimpleNamespace(
                        text="finished",
                        tool_calls=[],
                        assistant_message={
                            "role": "assistant",
                            "content": "finished",
                        },
                        usage={
                            "input_tokens": 150,
                            "input_tokens_details": {"cached_tokens": 120},
                            "output_tokens": 7,
                        },
                    ),
                }
            ],
        ]
    )
    runtime = _runtime_with_tool(tmp_path, client, lambda **kwargs: "tool ok", monkeypatch)
    runtime.event_handler = events.append

    result = asyncio.run(runtime.run_turn("hi"))

    assert result.text == "finished"
    usage_events = [event for event in events if event["type"] == "usage"]
    assert len(usage_events) == 2
    assert usage_events[0]["usage"] == {
        "input_tokens": 100,
        "cached_tokens": 60,
        "cache_creation_tokens": 0,
        "uncached_input_tokens": 40,
        "output_tokens": 5,
    }
    assert usage_events[0]["cumulative"] == usage_events[0]["usage"]
    assert usage_events[1]["usage"]["input_tokens"] == 150
    assert usage_events[1]["cumulative"]["input_tokens"] == 250
    assert usage_events[1]["cumulative"]["output_tokens"] == 12
    for event in usage_events:
        assert event["seq"] >= 1
        assert event["ts"].endswith("Z")
        assert event["turn_id"] == "turn_1"
        assert event["context"]["threshold"] > 0
        assert event["context"]["total"] >= 0
        assert event["context"]["usage_percent"] >= 0
    types = [event["type"] for event in events]
    assert types.count("assistant_done") == 2
    assert types.count("usage") == 2
    assert types.index("usage") > types.index("assistant_done")
    assert types.index("tool_use") > types.index("usage")
    assert types.index("tool_result") > types.index("tool_use")


def test_headless_prompt_reports_ask_user_available(tmp_path):
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=True),
        headless=True,
        ask_user_available=True,
    )

    prompt = runtime._system_prompt()

    assert "AskUser is available" in prompt
    assert "AskUser and interactive HITL prompts are unavailable" not in prompt


def test_headless_prompt_reports_ask_user_unavailable(tmp_path):
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        headless=True,
    )

    prompt = runtime._system_prompt()

    assert "AskUser and interactive HITL prompts are unavailable" in prompt


def _compact_runtime(tmp_path):
    events = []
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        event_handler=events.append,
    )
    runtime.messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "request"},
        {"role": "tool", "content": "old output"},
    ]
    return runtime, events


def test_compact_emits_tool_output_start_and_end_events(tmp_path, monkeypatch):
    runtime, events = _compact_runtime(tmp_path)
    token_values = iter([75, 40])
    monkeypatch.setattr(runtime_module, "get_context_token_limit", lambda: 100)
    monkeypatch.setattr(runtime_module, "get_compaction_thresholds", lambda: (70, 90))
    monkeypatch.setattr(
        runtime_module,
        "estimate_tokens",
        lambda *args, **kwargs: next(token_values),
    )
    monkeypatch.setattr(runtime_module, "compact_tool_outputs", lambda messages, **kwargs: True)

    asyncio.run(runtime._compact([]))

    assert events == [
        {
            "type": "compact",
            "phase": "start",
            "scope": "tool_output",
            "tokens_before": 75,
            "threshold_percent": 70,
        },
        {
            "type": "compact",
            "phase": "end",
            "scope": "tool_output",
            "status": "success",
            "changed": True,
            "tokens_before": 75,
            "tokens_after": 40,
        },
    ]
    assert runtime._result("done").compactions == events


def test_compact_emits_partial_summary_memory_and_end_events(tmp_path, monkeypatch):
    runtime, events = _compact_runtime(tmp_path)
    token_values = iter([95, 30])

    async def fake_partial_compact(
        messages,
        context_token_limit,
        current_context_tokens,
        reason,
        *,
        on_summary_delta=None,
        on_summary=None,
        on_memory_start=None,
        on_memory_end=None,
    ):
        on_summary_delta("sum")
        on_summary_delta("mary")
        on_summary("summary")
        on_memory_start()
        on_memory_end(None)
        return True

    monkeypatch.setattr(runtime_module, "get_context_token_limit", lambda: 100)
    monkeypatch.setattr(runtime_module, "get_compaction_thresholds", lambda: (70, 90))
    monkeypatch.setattr(
        runtime_module,
        "estimate_tokens",
        lambda *args, **kwargs: next(token_values),
    )
    monkeypatch.setattr(runtime_module, "partial_compact", fake_partial_compact)
    monkeypatch.setattr(
        runtime_module,
        "compact_tool_outputs",
        lambda messages, **kwargs: pytest.fail("layer 1 must not run after partial success"),
    )

    asyncio.run(runtime._compact([]))

    assert [event["phase"] for event in events] == [
        "start",
        "summary_delta",
        "summary_delta",
        "summary",
        "memory_start",
        "memory_end",
        "end",
    ]
    assert events[0]["scope"] == "partial"
    assert events[1]["text"] == "sum"
    assert events[2]["text"] == "mary"
    assert events[3]["summary"] == "summary"
    assert events[4]["scope"] == "partial"
    assert events[6]["status"] == "success"
    assert events[6]["committed"] is True
    assert events[6]["tokens_before"] == 95
    assert events[6]["tokens_after"] == 30
    stored = runtime._result("done").compactions
    assert [event["phase"] for event in stored] == [
        "start",
        "summary",
        "memory_start",
        "memory_end",
        "end",
    ]


def test_compact_falls_back_to_tool_output_after_partial_failure(tmp_path, monkeypatch):
    runtime, events = _compact_runtime(tmp_path)
    token_values = iter([95, 40])

    async def failing_partial_compact(*args, **kwargs):
        raise RuntimeError("summary failed")

    monkeypatch.setattr(runtime_module, "get_context_token_limit", lambda: 100)
    monkeypatch.setattr(runtime_module, "get_compaction_thresholds", lambda: (70, 90))
    monkeypatch.setattr(
        runtime_module,
        "estimate_tokens",
        lambda *args, **kwargs: next(token_values),
    )
    monkeypatch.setattr(runtime_module, "partial_compact", failing_partial_compact)
    monkeypatch.setattr(runtime_module, "compact_tool_outputs", lambda messages, **kwargs: True)

    asyncio.run(runtime._compact([]))

    assert [(event["phase"], event["scope"]) for event in events] == [
        ("start", "partial"),
        ("end", "partial"),
        ("start", "tool_output"),
        ("end", "tool_output"),
    ]
    assert events[1]["status"] == "failed"
    assert events[1]["committed"] is False
    assert events[1]["error"] == "summary failed"
    assert events[1]["tokens_after"] == 95
    assert events[3]["tokens_before"] == 95
    assert events[3]["tokens_after"] == 40


def test_compact_reports_skipped_partial_before_tool_output_fallback(tmp_path, monkeypatch):
    runtime, events = _compact_runtime(tmp_path)
    token_values = iter([95, 40])

    async def no_range(*args, **kwargs):
        return False

    monkeypatch.setattr(runtime_module, "get_context_token_limit", lambda: 100)
    monkeypatch.setattr(runtime_module, "get_compaction_thresholds", lambda: (70, 90))
    monkeypatch.setattr(
        runtime_module,
        "estimate_tokens",
        lambda *args, **kwargs: next(token_values),
    )
    monkeypatch.setattr(runtime_module, "partial_compact", no_range)
    monkeypatch.setattr(runtime_module, "compact_tool_outputs", lambda messages, **kwargs: False)

    asyncio.run(runtime._compact([]))

    assert [(event["phase"], event["scope"]) for event in events] == [
        ("start", "partial"),
        ("end", "partial"),
        ("start", "tool_output"),
        ("end", "tool_output"),
    ]
    assert events[1]["status"] == "skipped"
    assert events[1]["error"] is None
    assert events[3]["status"] == "noop"
    assert events[3]["tokens_after"] == 95


class RecordingClient(FakeClient):
    def __init__(self, responses):
        normalized = [
            response if isinstance(response, list) else [response]
            for response in responses
        ]
        super().__init__(normalized)
        self.requests = []

    async def generate_stream(self, messages, tools):
        self.requests.append(copy.deepcopy(messages))
        async for event in super().generate_stream(messages, tools):
            yield event


def _call(tool_id, name, arguments):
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


def _notification(*items, notification_id="ntf_test"):
    return {
        "id": notification_id,
        "version": 1,
        "count": len(items),
        "decisions": sum(1 for item in items if item["intent"] == "decision"),
        "items": list(items),
    }


def _decision_item(delivery_id="dlv_decision", text="完整的决策答复正文。"):
    return {
        "delivery_id": delivery_id,
        "message_id": "msg_1",
        "intent": "decision",
        "from": "user",
        "created_at": "2026-10-27T12:34:56Z",
        "text": text,
    }


def _todo_item(
    delivery_id="dlv_todo",
    preview="待办消息的短摘要。",
    text="待办消息的完整正文。\n第二行",
):
    return {
        "delivery_id": delivery_id,
        "message_id": "msg_2",
        "intent": "todo",
        "from": "agent:agt_789",
        "created_at": "2026-10-27T12:35:00Z",
        "preview": preview,
        "text": text,
    }


def _runtime_with_tool(
    tmp_path,
    client,
    handler,
    monkeypatch,
    *,
    tool_name="EchoInjection",
):
    registry = ToolRegistry(include_ask_user=False)
    original_handlers = registry.handlers

    def handlers(mcp_handlers):
        handlers_map = original_handlers(mcp_handlers)
        handlers_map[tool_name] = handler
        return handlers_map

    monkeypatch.setattr(registry, "handlers", handlers)
    return AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=registry,
        llm_client_factory=lambda **kwargs: client,
    )


def _injected_messages(messages):
    return [message for message in messages if message.get("notification") is True]


def test_notification_is_injected_before_next_model_request(tmp_path, monkeypatch):
    notification = _notification(
        _decision_item(
            text="完整的决策答复正文。\n第二行 <keep> & value."
        ),
        _todo_item(),
    )
    holder = {}

    def handler(**kwargs):
        holder["runtime"].enqueue_notification(notification)
        return "tool ok"

    client = RecordingClient(
        [_tool_done(_call("t1", "EchoInjection", {})), _done("finished")]
    )
    runtime = _runtime_with_tool(tmp_path, client, handler, monkeypatch)
    events = []
    runtime.event_handler = events.append
    holder["runtime"] = runtime

    result = asyncio.run(runtime.run_turn("start"))

    assert result.is_error is False
    assert len(client.requests) == 2
    assert _injected_messages(client.requests[0]) == []
    injected = _injected_messages(client.requests[1])
    assert len(injected) == 1
    message = injected[0]
    assert message["role"] == "user"
    assert message["notification_id"] == "ntf_test"
    assert message["delivery_ids"] == ["dlv_decision", "dlv_todo"]
    content = message["content"]
    assert content.startswith('<notification version="1" id="ntf_test"')
    assert 'count="2" decisions="1"' in content
    assert "其中 1 条需要决策" in content
    assert "完整的决策答复正文。\n第二行 &lt;keep&gt; &amp; value." in content
    assert "<text>完整的决策答复正文。" in content
    assert "<text>待办消息的完整正文。\n第二行</text>" in content
    assert "<preview>" not in content
    assert content.count("</notification>") == 1
    injection_events = [event for event in events if event["type"] == "injection"]
    assert len(injection_events) == 1
    assert injection_events[0]["tokens"] == ["dlv_decision", "dlv_todo"]
    assert injection_events[0]["count"] == 1
    assert injection_events[0]["turn_id"] == "turn_1"
    assert "notification_id" not in injection_events[0]
    assert "delivery_ids" not in injection_events[0]


def test_notification_delivery_ids_are_injected_once_per_turn(tmp_path, monkeypatch):
    notification = _notification(_decision_item())
    holder = {}

    def handler(**kwargs):
        holder["runtime"].enqueue_notification(notification)
        return "ok"

    client = RecordingClient(
        [
            _tool_done(_call("t1", "EchoInjection", {})),
            _tool_done(_call("t2", "EchoInjection", {})),
            _done("finished"),
        ]
    )
    runtime = _runtime_with_tool(tmp_path, client, handler, monkeypatch)
    holder["runtime"] = runtime

    result = asyncio.run(runtime.run_turn("start"))

    assert len(client.requests) == 3
    for request in client.requests[1:]:
        injected = _injected_messages(request)
        assert len(injected) == 1
        assert injected[0]["content"].count('delivery_id="dlv_decision"') == 1
    assert len(_injected_messages(result.messages)) == 1


def test_multiple_notifications_merge_into_one_model_message(tmp_path, monkeypatch):
    holder = {}

    def handler(**kwargs):
        runtime = holder["runtime"]
        runtime.enqueue_notification(
            _notification(_todo_item(), notification_id="ntf_a")
        )
        runtime.enqueue_notification(
            _notification(_decision_item(), notification_id="ntf_b")
        )
        return "ok"

    client = RecordingClient(
        [_tool_done(_call("t1", "EchoInjection", {})), _done("finished")]
    )
    runtime = _runtime_with_tool(tmp_path, client, handler, monkeypatch)
    events = []
    runtime.event_handler = events.append
    holder["runtime"] = runtime

    asyncio.run(runtime.run_turn("start"))

    injected = _injected_messages(client.requests[1])
    assert len(injected) == 1
    message = injected[0]
    assert message["notification_id"] == "ntf_a,ntf_b"
    assert message["delivery_ids"] == ["dlv_todo", "dlv_decision"]
    assert message["content"].count("<notification ") == 2
    injection_events = [event for event in events if event["type"] == "injection"]
    assert len(injection_events) == 1
    assert injection_events[0]["tokens"] == ["dlv_todo", "dlv_decision"]
    assert injection_events[0]["count"] == 2


@pytest.mark.parametrize("intent", ["todo", "fyi"])
def test_notification_uses_full_text_without_truncation_for_non_decision(
    tmp_path,
    monkeypatch,
    intent,
):
    full_text = "完整正文" * 2000 + "\n<结尾>"
    notification = _notification(
        {
            "delivery_id": f"dlv_{intent}",
            "message_id": "msg_long",
            "intent": intent,
            "from": "agent:agt_789",
            "created_at": "2026-10-27T12:35:00Z",
            "preview": "短摘要",
            "text": full_text,
        }
    )
    holder = {}

    def handler(**kwargs):
        holder["runtime"].enqueue_notification(notification)
        return "ok"

    client = RecordingClient(
        [_tool_done(_call("t1", "EchoInjection", {})), _done("finished")]
    )
    runtime = _runtime_with_tool(tmp_path, client, handler, monkeypatch)
    holder["runtime"] = runtime

    asyncio.run(runtime.run_turn("start"))

    content = _injected_messages(client.requests[1])[0]["content"]
    assert full_text.replace("<", "&lt;").replace(">", "&gt;") in content
    assert "<preview>" not in content


def test_notification_falls_back_to_preview_when_non_decision_text_missing(
    tmp_path,
    monkeypatch,
):
    notification = _notification(
        {
            "delivery_id": "dlv_preview",
            "intent": "fyi",
            "from": "user",
            "preview": "只有摘要正文",
        }
    )
    holder = {}

    def handler(**kwargs):
        holder["runtime"].enqueue_notification(notification)
        return "ok"

    client = RecordingClient(
        [_tool_done(_call("t1", "EchoInjection", {})), _done("finished")]
    )
    runtime = _runtime_with_tool(tmp_path, client, handler, monkeypatch)
    holder["runtime"] = runtime

    asyncio.run(runtime.run_turn("start"))

    content = _injected_messages(client.requests[1])[0]["content"]
    assert "<preview>只有摘要正文</preview>" in content
    assert "<text>" not in content


def test_notification_preserves_decision_text_and_escapes_xml(tmp_path, monkeypatch):
    text = '第一行\n第二行 <tag attr="x"> & 结束 </notification>'
    notification = _notification(_decision_item(text=text))
    holder = {}

    def handler(**kwargs):
        holder["runtime"].enqueue_notification(notification)
        return "ok"

    client = RecordingClient(
        [_tool_done(_call("t1", "EchoInjection", {})), _done("finished")]
    )
    runtime = _runtime_with_tool(tmp_path, client, handler, monkeypatch)
    holder["runtime"] = runtime

    asyncio.run(runtime.run_turn("start"))

    content = _injected_messages(client.requests[1])[0]["content"]
    assert "第一行\n第二行 &lt;tag attr=\"x\"&gt; &amp; 结束" in content
    assert "&lt;/notification&gt;" in content
    assert content.count("</notification>") == 1


def test_duplicate_invalid_and_empty_notifications_are_ignored(tmp_path, monkeypatch):
    duplicate = _notification(_decision_item(delivery_id="dlv_dup"))["items"][0]
    holder = {}

    def handler(**kwargs):
        runtime = holder["runtime"]
        runtime.enqueue_notification(None)
        runtime.enqueue_notification({})
        runtime.enqueue_notification({"id": "ntf_bad", "version": 99, "items": []})
        runtime.enqueue_notification({"id": "ntf_bad", "items": "nope"})
        runtime.enqueue_notification(
            _notification({"delivery_id": "", "intent": "todo", "preview": "x"})
        )
        runtime.enqueue_notification(
            _notification(
                {"delivery_id": "d1", "intent": "unknown", "preview": "x"}
            )
        )
        runtime.enqueue_notification(
            _notification({"delivery_id": "d2", "intent": "decision"})
        )
        runtime.enqueue_notification(
            _notification({"delivery_id": "d3", "intent": "todo"})
        )
        runtime.enqueue_notification(_notification())
        runtime.enqueue_notification(
            _notification(duplicate, dict(duplicate), notification_id="ntf_dup")
        )
        return "ok"

    client = RecordingClient(
        [_tool_done(_call("t1", "EchoInjection", {})), _done("finished")]
    )
    runtime = _runtime_with_tool(tmp_path, client, handler, monkeypatch)
    holder["runtime"] = runtime

    result = asyncio.run(runtime.run_turn("start"))

    assert result.is_error is False
    injected = _injected_messages(client.requests[1])
    assert len(injected) == 1
    assert injected[0]["content"].count('delivery_id="dlv_dup"') == 1
    assert injected[0]["delivery_ids"] == ["dlv_dup"]


def test_generic_injection_uses_caller_defined_content(tmp_path, monkeypatch):
    holder = {}

    def handler(**kwargs):
        runtime = holder["runtime"]
        runtime.enqueue_injection(
            "CALLER DEFINED CONTEXT",
            metadata={"source": "custom"},
            dedupe_ids=["custom-1"],
        )
        runtime.enqueue_injection(
            "CALLER DEFINED CONTEXT",
            metadata={"source": "custom"},
            dedupe_ids=["custom-1"],
        )
        return "ok"

    client = RecordingClient(
        [_tool_done(_call("t1", "EchoInjection", {})), _done("finished")]
    )
    runtime = _runtime_with_tool(tmp_path, client, handler, monkeypatch)
    events = []
    runtime.event_handler = events.append
    holder["runtime"] = runtime

    asyncio.run(runtime.run_turn("start"))

    injected = [
        message
        for message in client.requests[1]
        if message.get("source") == "custom"
    ]
    assert len(injected) == 1
    assert injected[0]["role"] == "user"
    assert injected[0]["content"] == "CALLER DEFINED CONTEXT"
    assert injected[0]["delivery_ids"] == ["custom-1"]
    injection_events = [event for event in events if event["type"] == "injection"]
    assert len(injection_events) == 1
    assert injection_events[0]["tokens"] == ["custom-1"]
    assert injection_events[0]["count"] == 1


def test_generic_injection_without_dedupe_ids_emits_empty_tokens(tmp_path, monkeypatch):
    holder = {}

    def handler(**kwargs):
        holder["runtime"].enqueue_injection("CALLER CONTEXT WITHOUT TOKENS")
        return "ok"

    client = RecordingClient(
        [_tool_done(_call("t1", "EchoInjection", {})), _done("finished")]
    )
    runtime = _runtime_with_tool(tmp_path, client, handler, monkeypatch)
    events = []
    runtime.event_handler = events.append
    holder["runtime"] = runtime

    asyncio.run(runtime.run_turn("start"))

    injection_events = [event for event in events if event["type"] == "injection"]
    assert len(injection_events) == 1
    assert injection_events[0]["tokens"] == []
    assert injection_events[0]["count"] == 1


def test_injection_queue_drops_oldest_when_full(tmp_path, caplog):
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
    )
    runtime._pending_injections = asyncio.Queue(maxsize=2)
    for index in range(3):
        runtime.enqueue_notification(
            _notification(_todo_item(), notification_id=f"ntf_{index}")
        )

    records = runtime._drain_injections()
    assert len(records) == 2
    contents = [record.render(set())[0] for record in records]
    assert all('id="ntf_0"' not in content for content in contents)
    assert any("消息注入队列已满" in record.message for record in caplog.records)


def test_stale_notification_is_discarded_but_generic_injection_persists(tmp_path):
    events = []
    client = RecordingClient([_done("first"), _done("second")])
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=lambda **kwargs: client,
        event_handler=events.append,
    )

    asyncio.run(runtime.run_turn("one"))
    runtime.enqueue_notification(_notification(_decision_item()))
    runtime.enqueue_injection(
        "GENERIC CONTEXT",
        metadata={"source": "custom"},
        dedupe_ids=["custom-1"],
    )
    asyncio.run(runtime.run_turn("two"))

    assert _injected_messages(client.requests[0]) == []
    assert _injected_messages(client.requests[1]) == []
    injected = [
        message
        for message in client.requests[1]
        if message.get("source") == "custom"
    ]
    assert len(injected) == 1
    assert injected[0]["content"] == "GENERIC CONTEXT"
    injection_events = [event for event in events if event["type"] == "injection"]
    assert len(injection_events) == 1
    assert injection_events[0]["tokens"] == ["custom-1"]
    assert injection_events[0]["count"] == 1


def test_run_turn_injects_project_instructions_once(tmp_path):
    (tmp_path / "AGENTS.md").write_text("RUNTIME_RULE", encoding="utf-8")
    responses = [[_done("one")], [_done("two")], [_done("three")]]
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=lambda **kwargs: _fake_client(*responses.pop(0)),
    )

    first = asyncio.run(runtime.run_turn("first"))
    assert "RUNTIME_RULE" not in first.text
    users = [message for message in first.messages if message.get("role") == "user"]
    assert "RUNTIME_RULE" in users[-1]["content"]
    state = users[-1]["message_metadata"]["project_instructions"]
    assert state["kind"] == "initial"
    assert users[-1]["message_metadata"]["display_content"] == "first"

    second = asyncio.run(runtime.run_turn("second"))
    users = [message for message in second.messages if message.get("role") == "user"]
    assert users[-1] == {"role": "user", "content": "second"}
    assert "RUNTIME_RULE" in users[0]["content"]

    (tmp_path / "AGENTS.md").write_text("RUNTIME_RULE_V2", encoding="utf-8")
    third = asyncio.run(runtime.run_turn("third"))
    users = [message for message in third.messages if message.get("role") == "user"]
    assert "RUNTIME_RULE_V2" in users[-1]["content"]
    assert "replace all previously provided project instructions" in users[-1]["content"]
    state = users[-1]["message_metadata"]["project_instructions"]
    assert state["kind"] == "replacement"


def test_system_prompt_does_not_embed_project_instructions(tmp_path):
    (tmp_path / "AGENTS.md").write_text("SYSTEM_PROMPT_SECRET", encoding="utf-8")
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        headless=True,
    )

    assert "SYSTEM_PROMPT_SECRET" not in runtime._system_prompt()


def test_run_turn_emits_tool_status_around_tool_execution(tmp_path, monkeypatch):
    events = []
    client = RecordingClient(
        [_tool_done(_call("t1", "EchoInjection", {})), _done("finished")]
    )
    runtime = _runtime_with_tool(
        tmp_path, client, lambda **kwargs: "tool ok", monkeypatch
    )
    runtime.event_handler = events.append

    result = asyncio.run(runtime.run_turn("hi"))

    assert result.text == "finished"
    types = [event["type"] for event in events]
    statuses = [event for event in events if event["type"] == "tool_status"]
    assert [event["status"] for event in statuses] == ["start", "completed"]
    assert statuses[0]["tool_use_id"] == "t1"
    assert statuses[0]["name"] == "EchoInjection"
    assert "elapsed_ms" not in statuses[0]
    assert statuses[1]["elapsed_ms"] >= 0
    for event in statuses:
        assert event["seq"] >= 1
        assert event["ts"].endswith("Z")
        assert event["turn_id"] == "turn_1"
    assert types.index("tool_use") < types.index("tool_status")
    assert types.index("tool_status") < types.index("tool_result")
    assert types.count("tool_status") == 2
    assert types.index("tool_result") < types.index("tool_status", types.index("tool_status") + 1)


def test_run_turn_emits_error_tool_status_for_failed_tool(tmp_path, monkeypatch):
    events = []
    client = RecordingClient(
        [_tool_done(_call("t1", "EchoInjection", {})), _done("finished")]
    )
    runtime = _runtime_with_tool(
        tmp_path, client, lambda **kwargs: "Error: boom", monkeypatch
    )
    runtime.event_handler = events.append

    asyncio.run(runtime.run_turn("hi"))

    statuses = [event for event in events if event["type"] == "tool_status"]
    assert [event["status"] for event in statuses] == ["start", "error"]
    assert statuses[1]["elapsed_ms"] >= 0


def test_run_turn_emits_tool_progress_from_handler(tmp_path, monkeypatch):
    events = []

    def handler(**kwargs):
        emit_tool_progress("line 1\n")
        emit_tool_progress("line 2\n")
        return "tool ok"

    client = RecordingClient(
        [_tool_done(_call("t1", "EchoInjection", {})), _done("finished")]
    )
    runtime = _runtime_with_tool(tmp_path, client, handler, monkeypatch)
    runtime.event_handler = events.append

    result = asyncio.run(runtime.run_turn("hi"))

    assert result.text == "finished"
    progress = [event for event in events if event["type"] == "tool_progress"]
    assert progress
    assert "".join(event["output_delta"] for event in progress) == "line 1\nline 2\n"
    for event in progress:
        assert event["tool_use_id"] == "t1"
        assert event["name"] == "EchoInjection"
        assert event["seq"] >= 1
        assert event["ts"].endswith("Z")
        assert event["turn_id"] == "turn_1"
    types = [event["type"] for event in events]
    assert types.index("tool_status") < types.index("tool_progress")
    assert types.index("tool_progress") < types.index("tool_result")


def test_run_turn_emits_task_update_after_task_mutation(tmp_path, monkeypatch):
    events = []
    table = {
        "rows": [
            {
                "id": "1",
                "subject": "Plan",
                "description": "Plan the work",
                "status": "completed",
                "depend_on": [],
                "is_runnable": False,
            },
            {
                "id": "2",
                "subject": "Build",
                "description": "Build the project\nand run tests",
                "status": "pending",
                "depend_on": ["1"],
                "is_runnable": True,
            },
        ]
    }
    monkeypatch.setattr(
        runtime_module.tasks_module.TASK_MANAGER,
        "get_task_table",
        lambda **kwargs: table,
    )
    client = RecordingClient(
        [
            _tool_done(
                _call(
                    "t1",
                    "CreateTasks",
                    {"tasks": [{"subject": "Plan"}]},
                )
            ),
            _done("finished"),
        ]
    )
    runtime = _runtime_with_tool(
        tmp_path,
        client,
        lambda **kwargs: "Task #1 created",
        monkeypatch,
        tool_name="CreateTasks",
    )
    runtime.event_handler = events.append

    result = asyncio.run(runtime.run_turn("hi"))

    assert result.text == "finished"
    updates = [event for event in events if event["type"] == "task_update"]
    assert updates == [
        {
            "type": "task_update",
            "tasks": [
                {
                    "task_id": "1",
                    "subject": "Plan",
                    "description": "Plan the work",
                    "status": "completed",
                    "depend_on": [],
                    "is_runnable": False,
                },
                {
                    "task_id": "2",
                    "subject": "Build",
                    "description": "Build the project\nand run tests",
                    "status": "pending",
                    "depend_on": ["1"],
                    "is_runnable": True,
                },
            ],
            "seq": updates[0]["seq"],
            "ts": updates[0]["ts"],
            "turn_id": "turn_1",
        }
    ]
    types = [event["type"] for event in events]
    assert types.index("tool_status") < types.index("task_update")
    assert types.index("tool_result") < types.index("task_update")


def test_task_update_defaults_missing_description_and_is_runnable(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(
        runtime_module.tasks_module.TASK_MANAGER,
        "get_task_table",
        lambda **kwargs: {
            "rows": [
                {
                    "id": "1",
                    "subject": "Legacy row",
                    "status": "pending",
                    "depend_on": [],
                }
            ]
        },
    )
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        event_handler=events.append,
    )

    runtime._emit_task_update()

    assert events[-1]["type"] == "task_update"
    assert events[-1]["tasks"] == [
        {
            "task_id": "1",
            "subject": "Legacy row",
            "description": "",
            "status": "pending",
            "depend_on": [],
            "is_runnable": False,
        }
    ]


@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected_updates"),
    [
        (
            "UpdateTasks",
            {"tasks": [{"task_id": "1", "status": "completed"}]},
            1,
        ),
        ("DeleteTasks", {"task_ids": ["1"]}, 1),
        ("GetTasks", {"runnable_only": True}, 0),
    ],
)
def test_task_update_events_for_new_task_tools(
    tmp_path,
    monkeypatch,
    tool_name,
    arguments,
    expected_updates,
):
    events = []
    monkeypatch.setattr(
        runtime_module.tasks_module.TASK_MANAGER,
        "get_task_table",
        lambda **kwargs: {"rows": []},
    )
    client = RecordingClient(
        [
            _tool_done(_call("t1", tool_name, arguments)),
            _done("finished"),
        ]
    )
    runtime = _runtime_with_tool(
        tmp_path,
        client,
        lambda **kwargs: {"deleted_ids": ["1"]},
        monkeypatch,
        tool_name=tool_name,
    )
    runtime.event_handler = events.append

    result = asyncio.run(runtime.run_turn("hi"))

    assert result.text == "finished"
    updates = [event for event in events if event["type"] == "task_update"]
    assert len(updates) == expected_updates


def test_run_turn_skips_task_update_for_other_tools_and_failed_tasks(
    tmp_path, monkeypatch
):
    events = []
    client = RecordingClient(
        [
            _tool_done(_call("t1", "EchoInjection", {})),
            _tool_done(
                _call("t2", "CreateTasks", {"tasks": [{"subject": "Plan"}]})
            ),
            _done("finished"),
        ]
    )
    registry = ToolRegistry(include_ask_user=False)
    original_handlers = registry.handlers

    def handlers(mcp_handlers):
        handlers_map = original_handlers(mcp_handlers)
        handlers_map["EchoInjection"] = lambda **kwargs: "ok"
        handlers_map["CreateTasks"] = lambda **kwargs: "Error: invalid task"
        return handlers_map

    monkeypatch.setattr(registry, "handlers", handlers)
    monkeypatch.setattr(
        runtime_module.tasks_module.TASK_MANAGER,
        "get_task_table",
        lambda **kwargs: pytest.fail("task_update must not read the task table"),
    )
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=registry,
        llm_client_factory=lambda **kwargs: client,
        event_handler=events.append,
    )

    asyncio.run(runtime.run_turn("hi"))

    assert [event for event in events if event["type"] == "task_update"] == []


def test_run_turn_heartbeat_only_emitted_at_progress_points(
    tmp_path, monkeypatch
):
    events = []
    monkeypatch.setattr(runtime_module, "_HEARTBEAT_INTERVAL", 0.0)
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=lambda **kwargs: _fake_client(
            [
                {"type": "text", "content": "hello"},
                _done("hello"),
            ]
        ),
        event_handler=events.append,
    )

    asyncio.run(runtime.run_turn("hi"))

    heartbeats = [event for event in events if event["type"] == "heartbeat"]
    assert [event["phase"] for event in heartbeats] == [
        "model_stream",
        "model_request",
    ]
    for event in heartbeats:
        assert event["tool_name"] is None
        assert event["elapsed_ms"] >= 0
        assert event["busy"] is True
        assert event["seq"] >= 1
        assert event["ts"].endswith("Z")
        assert event["turn_id"] == "turn_1"


def test_run_turn_heartbeat_is_throttled_by_default(tmp_path):
    events = []
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=lambda **kwargs: _fake_client(
            [
                {"type": "text", "content": "hello"},
                _done("hello"),
            ]
        ),
        event_handler=events.append,
    )

    asyncio.run(runtime.run_turn("hi"))

    assert [event["type"] for event in events] == ["text_delta", "assistant_done"]


def test_run_turn_view_image_stores_native_blocks_and_emits_text_result(
    tmp_path,
    monkeypatch,
):
    from system.models import ModelConfig
    from utils.llm_client import AsyncBaseLLMClient
    from utils.vision import resolve_image_attachment

    png = tmp_path / "shot.png"
    png_bytes = b"\x89PNG\r\n\x1a\nimage"
    png.write_bytes(png_bytes)
    monkeypatch.setattr(
        "tools.understand_image.safe_path",
        lambda path, tool_name="": tmp_path / path,
    )
    monkeypatch.setattr("tools.view_image.is_understand_image_enabled", lambda: True)
    monkeypatch.setattr(
        "system.models.get_current_model_config",
        lambda: ModelConfig(
            "https://example.com",
            "key",
            "model",
            message_format="openai_responses",
        ),
    )

    class StructuredClient(RecordingClient):
        def format_tool_result(self, tool_id, tool_name, output):
            return AsyncBaseLLMClient.format_tool_result(
                None,
                tool_id,
                tool_name,
                output,
            )

    client = StructuredClient([
        _tool_done(_call("call_1", "ViewImage", {"image_url": str(png)})),
        _done("seen"),
    ])
    events = []
    store = ConversationStore(tmp_path / "conversations")
    runtime = AgentRuntime(
        store=store,
        registry=ToolRegistry(
            include_ask_user=False,
            include_understand_image=True,
        ),
        llm_client_factory=lambda **kwargs: client,
        event_handler=events.append,
    )

    result = asyncio.run(runtime.run_turn("look at this"))

    assert result.is_error is False
    assert result.text == "seen"
    tool_message = next(
        message for message in result.messages if message.get("role") == "tool"
    )
    assert tool_message["name"] == "ViewImage"
    assert tool_message["content"][0]["type"] == "text"
    assert tool_message["content"][1]["type"] == "image"
    assert tool_message["content"][1]["filename"] == "shot.png"
    assert store.active_root is not None
    assert resolve_image_attachment(store.active_root, tool_message["content"][1])[1] == png_bytes
    tool_result_event = next(
        event for event in events if event["type"] == "tool_result"
    )
    assert tool_result_event["content"] == (
        "Loaded 1 image(s) for native inspection: shot.png\n"
        "[图片：shot.png]"
    )
