import asyncio
import json
import sys
from io import StringIO

import pytest

from system.agent_runtime import TurnResult
from system.headless_input import StreamJsonInputLoop, TextInputLoop
from system.output_sinks import StreamJsonWriter
from utils.skills import SkillInvocationError


class FakeRuntime:
    def __init__(self):
        self.queries = []
        self.skill_names = []
        self.notifications = []
        self.images = []
        self.store = None

    def enqueue_notification(self, notification):
        self.notifications.append(notification)

    async def run_turn(self, query, *, skill_name=None, images=None):
        self.queries.append(query)
        self.skill_names.append(skill_name)
        self.images.append(images)
        return TurnResult(text=query, session_id="conv_test", messages=[])


def _run_loop(monkeypatch, lines, *, replay=False, status_provider=None, store=None):
    monkeypatch.setattr(sys, "stdin", StringIO("\n".join(lines) + "\n"))
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id="conv_test")
    runtime = FakeRuntime()
    runtime.store = store

    exit_code = asyncio.run(
        StreamJsonInputLoop(
            runtime,
            writer,
            replay_user_messages=replay,
            status_provider=status_provider,
        ).run()
    )

    payloads = [json.loads(line) for line in stream.getvalue().splitlines()]
    return exit_code, runtime, payloads


def test_stream_input_processes_multiple_user_messages(monkeypatch):
    exit_code, runtime, payloads = _run_loop(
        monkeypatch,
        [
            json.dumps({"type": "user", "message": {"role": "user", "content": "first"}}),
            json.dumps({"type": "user", "content": "second"}),
        ],
    )

    assert exit_code == 0
    assert runtime.queries == ["first", "second"]
    assert [payload["type"] for payload in payloads] == ["result", "result"]
    assert [payload["result"] for payload in payloads] == ["first", "second"]


def test_stream_input_replays_user_messages(monkeypatch):
    _, _, payloads = _run_loop(
        monkeypatch,
        [json.dumps({"type": "user", "message": {"role": "user", "content": "hello"}})],
        replay=True,
    )

    assert [payload["type"] for payload in payloads] == ["user", "result"]
    assert payloads[0]["message"]["content"] == "hello"


def test_parse_line_accepts_load_skill_field():
    assert StreamJsonInputLoop._parse_line(
        json.dumps({"type": "user", "content": "do it", "load_skill": " demo "})
    ) == ("user", {"role": "user", "content": "do it", "load_skill": "demo"})


def test_parse_line_accepts_nested_load_skill_field():
    assert StreamJsonInputLoop._parse_line(
        json.dumps(
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": "do it",
                    "load_skill": "demo",
                },
            }
        )
    ) == ("user", {"role": "user", "content": "do it", "load_skill": "demo"})


@pytest.mark.parametrize("value", ["", "   ", 1, True, []])
def test_parse_line_rejects_invalid_load_skill(value):
    kind, message = StreamJsonInputLoop._parse_line(
        json.dumps({"type": "user", "content": "do it", "load_skill": value})
    )

    assert kind == "error"
    assert "load_skill" in message


def test_stream_input_passes_load_skill_to_runtime(monkeypatch):
    exit_code, runtime, payloads = _run_loop(
        monkeypatch,
        [
            json.dumps(
                {"type": "user", "content": "给出实现方案", "load_skill": "demo"}
            )
        ],
    )

    assert exit_code == 0
    assert runtime.queries == ["给出实现方案"]
    assert runtime.skill_names == ["demo"]
    assert payloads[0]["type"] == "result"
    assert payloads[0]["result"] == "给出实现方案"


def test_stream_input_allows_empty_content_with_load_skill(monkeypatch):
    exit_code, runtime, payloads = _run_loop(
        monkeypatch,
        [json.dumps({"type": "user", "content": "", "load_skill": "demo"})],
    )

    assert exit_code == 0
    assert runtime.queries == [""]
    assert runtime.skill_names == ["demo"]
    assert payloads[0]["type"] == "result"


def test_stream_input_falls_back_when_skill_cannot_load(monkeypatch):
    class MissingSkillRuntime(FakeRuntime):
        async def run_turn(self, query, *, skill_name=None):
            self.queries.append(query)
            self.skill_names.append(skill_name)
            if skill_name is not None:
                raise SkillInvocationError("Unknown or disabled skill 'missing'")
            return TurnResult(text=query, session_id="conv_test", messages=[])

    monkeypatch.setattr(
        sys,
        "stdin",
        StringIO(
            "\n".join(
                [
                    json.dumps(
                        {"type": "user", "content": "hi", "load_skill": "missing"}
                    ),
                    json.dumps({"type": "user", "content": "ok"}),
                ]
            )
            + "\n"
        ),
    )
    stream = StringIO()
    exit_code = asyncio.run(
        StreamJsonInputLoop(
            MissingSkillRuntime(),
            StreamJsonWriter(stream, session_id="conv_test"),
        ).run()
    )

    payloads = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert exit_code == 0
    assert [payload["type"] for payload in payloads] == ["result", "result"]
    assert payloads[0]["result"] == (
        "The skill 'missing' was not loaded successfully.\n\nhi"
    )
    assert payloads[1]["result"] == "ok"


def test_stream_input_replays_load_skill_field(monkeypatch):
    _, runtime, payloads = _run_loop(
        monkeypatch,
        [json.dumps({"type": "user", "content": "do it", "load_skill": "demo"})],
        replay=True,
    )

    assert runtime.skill_names == ["demo"]
    assert [payload["type"] for payload in payloads] == ["user", "result"]
    assert payloads[0]["message"]["load_skill"] == "demo"


def test_stream_input_reports_invalid_json_and_continues(monkeypatch):
    _, runtime, payloads = _run_loop(
        monkeypatch,
        [
            "not-json",
            json.dumps({"type": "user", "content": "ok"}),
        ],
    )

    assert runtime.queries == ["ok"]
    assert payloads[0]["type"] == "error"
    assert payloads[1]["type"] == "result"


def test_stream_input_returns_nonzero_after_error(monkeypatch):
    class ErrorRuntime(FakeRuntime):
        async def run_turn(self, query):
            return TurnResult(
                text="",
                session_id="conv_test",
                messages=[],
                is_error=True,
                error="boom",
            )

    monkeypatch.setattr(
        sys,
        "stdin",
        StringIO(json.dumps({"type": "user", "content": "hi"}) + "\n"),
    )
    stream = StringIO()
    exit_code = asyncio.run(
        StreamJsonInputLoop(
            ErrorRuntime(),
            StreamJsonWriter(stream, session_id="conv_test"),
        ).run()
    )

    assert exit_code == 1
    assert json.loads(stream.getvalue())["subtype"] == "error"


def test_parse_line_accepts_interrupt_control():
    assert StreamJsonInputLoop._parse_line(
        json.dumps({"type": "control", "action": "interrupt"})
    ) == ("control", "interrupt")


def test_parse_line_accepts_notification_control():
    notification = {
        "id": "ntf_test",
        "version": 1,
        "count": 1,
        "decisions": 1,
        "items": [{"delivery_id": "dlv_1", "intent": "decision", "text": "go"}],
    }

    assert StreamJsonInputLoop._parse_line(
        json.dumps(
            {
                "type": "control",
                "action": "notification",
                "notification": notification,
            }
        )
    ) == ("notification", notification)


def test_parse_line_accepts_status_control():
    assert StreamJsonInputLoop._parse_line(
        json.dumps(
            {
                "type": "control",
                "action": "status",
                "request_id": "req-1",
            }
        )
    ) == ("status", "req-1")
    assert StreamJsonInputLoop._parse_line(
        json.dumps({"type": "control", "action": "status"})
    ) == ("status", None)


def test_status_control_returns_json_without_starting_turn(monkeypatch):
    exit_code, runtime, payloads = _run_loop(
        monkeypatch,
        [json.dumps({"type": "control", "action": "status", "request_id": "req-1"})],
        status_provider=lambda: {"busy": True, "session_turns": 2},
    )

    assert exit_code == 0
    assert runtime.queries == []
    assert payloads == [{
        "busy": True,
        "session_turns": 2,
        "type": "status",
        "session_id": "conv_test",
        "request_id": "req-1",
    }]


def test_status_control_is_handled_without_event_loop(monkeypatch):
    stream = StringIO()
    input_loop = StreamJsonInputLoop(
        FakeRuntime(),
        StreamJsonWriter(stream, session_id="conv_test"),
        status_provider=lambda: {"busy": False},
    )
    monkeypatch.setattr(
        sys,
        "stdin",
        StringIO(
            json.dumps(
                {"type": "control", "action": "status", "request_id": "req-2"}
            )
            + "\n"
        ),
    )

    input_loop._read_stdin()

    payload = json.loads(stream.getvalue())
    assert payload["type"] == "status"
    assert payload["request_id"] == "req-2"
    assert payload["session_id"] == "conv_test"


def test_status_control_without_provider_reports_error(monkeypatch):
    exit_code, runtime, payloads = _run_loop(
        monkeypatch,
        [json.dumps({"type": "control", "action": "status"})],
    )

    assert exit_code == 0
    assert runtime.queries == []
    assert payloads[0]["type"] == "error"
    assert "status" in payloads[0]["error"]


def test_parse_line_rejects_notification_without_object():
    kind, message = StreamJsonInputLoop._parse_line(
        json.dumps({"type": "control", "action": "notification"})
    )

    assert kind == "error"
    assert "notification" in message


class _RecordingLoop:
    def __init__(self):
        self.calls = []

    def call_soon_threadsafe(self, callback, *args):
        self.calls.append((callback, args))


def test_stdin_notification_is_enqueued_through_event_loop(monkeypatch):
    notification = {
        "id": "ntf_test",
        "version": 1,
        "count": 1,
        "decisions": 1,
        "items": [{"delivery_id": "dlv_1", "intent": "decision", "text": "go"}],
    }
    monkeypatch.setattr(
        sys,
        "stdin",
        StringIO(
            json.dumps(
                {
                    "type": "control",
                    "action": "notification",
                    "notification": notification,
                }
            )
            + "\n"
        ),
    )
    runtime = FakeRuntime()
    input_loop = StreamJsonInputLoop(runtime, None)
    recorder = _RecordingLoop()
    input_loop._loop = recorder

    input_loop._read_stdin()

    assert (runtime.enqueue_notification, (notification,)) in recorder.calls


def test_notification_does_not_start_a_new_turn(monkeypatch):
    notification = {
        "id": "ntf_test",
        "version": 1,
        "count": 1,
        "decisions": 1,
        "items": [{"delivery_id": "dlv_1", "intent": "decision", "text": "go"}],
    }

    exit_code, runtime, payloads = _run_loop(
        monkeypatch,
        [
            json.dumps({"type": "user", "content": "first"}),
            json.dumps(
                {
                    "type": "control",
                    "action": "notification",
                    "notification": notification,
                }
            ),
        ],
    )

    assert exit_code == 0
    assert runtime.queries == ["first"]
    assert runtime.notifications == [notification]
    assert [payload["type"] for payload in payloads] == ["result"]


def test_text_input_loop_runs_one_turn_per_line(monkeypatch):
    monkeypatch.setattr(sys, "stdin", StringIO("first\n\nsecond\n"))
    runtime = FakeRuntime()
    results = []

    exit_code = asyncio.run(
        TextInputLoop(runtime, lambda result: results.append(result.text) or 0).run()
    )

    assert exit_code == 0
    assert runtime.queries == ["first", "second"]
    assert results == ["first", "second"]


def test_text_input_loop_keeps_error_exit_code(monkeypatch):
    class ErrorRuntime(FakeRuntime):
        async def run_turn(self, query):
            return TurnResult(
                text="",
                session_id="conv_test",
                messages=[],
                is_error=True,
                error="boom",
            )

    monkeypatch.setattr(sys, "stdin", StringIO("hi\n"))
    exit_code = asyncio.run(TextInputLoop(ErrorRuntime(), lambda result: 1).run())

    assert exit_code == 1


def test_stream_input_without_writer_uses_result_callback(monkeypatch):
    monkeypatch.setattr(
        sys,
        "stdin",
        StringIO(
            "not-json\n"
            + json.dumps({"type": "user", "content": "ok"})
            + "\n"
        ),
    )
    runtime = FakeRuntime()
    results = []

    exit_code = asyncio.run(
        StreamJsonInputLoop(
            runtime,
            None,
            write_result=lambda result: results.append(result.text) or 0,
        ).run()
    )

    assert exit_code == 0
    assert runtime.queries == ["ok"]
    assert results == ["ok"]


def test_stream_input_copies_image_path_blocks_to_conversation_attachments(
    monkeypatch,
    tmp_path,
):
    from system import headless_input
    from utils.conversations import ConversationStore

    png = tmp_path / "one.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nfirst-image")
    nested = tmp_path / "nested"
    nested.mkdir()
    jpg = nested / "two.jpg"
    jpg.write_bytes(b"\xff\xd8\xff\xe0second-image")
    monkeypatch.setattr(headless_input.paths, "workdir", lambda: tmp_path)
    store = ConversationStore(tmp_path / "conversations")
    store.create()
    line = json.dumps(
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {"type": "text", "text": "compare these"},
                    {"type": "image", "path": str(png)},
                    {
                        "type": "image",
                        "path": "nested/two.jpg",
                        "filename": "renamed.jpg",
                        "media_type": "image/jpeg",
                    },
                ],
            },
        }
    )

    exit_code, runtime, payloads = _run_loop(monkeypatch, [line], store=store)

    assert exit_code == 0
    assert runtime.queries == ["compare these"]
    assert payloads[0]["type"] == "result"
    blocks = runtime.images[0]
    assert [block["filename"] for block in blocks] == ["one.png", "renamed.jpg"]
    assert [block["media_type"] for block in blocks] == ["image/png", "image/jpeg"]
    assert all(block["type"] == "image" for block in blocks)
    root = store.active_root
    assert root is not None
    assert (
        root / "attachments" / f"{blocks[0]['attachment_id']}_one.png"
    ).read_bytes() == png.read_bytes()
    assert (
        root / "attachments" / f"{blocks[1]['attachment_id']}_renamed.jpg"
    ).read_bytes() == jpg.read_bytes()


def test_stream_input_rejects_invalid_image_path_without_starting_turn(
    monkeypatch,
    tmp_path,
):
    from utils.conversations import ConversationStore

    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not-an-image")
    store = ConversationStore(tmp_path / "conversations")
    store.create()
    line = json.dumps(
        {
            "type": "user",
            "content": [
                {"type": "text", "text": "look"},
                {"type": "image", "path": str(bad)},
            ],
        }
    )

    exit_code, runtime, payloads = _run_loop(monkeypatch, [line], store=store)

    assert exit_code == 0
    assert runtime.queries == []
    assert payloads[0]["type"] == "error"
    assert "格式不受支持" in payloads[0]["error"]
    root = store.active_root
    assert root is not None
    assert not (root / "attachments").exists()


def test_stream_input_accepts_more_than_four_images(monkeypatch, tmp_path):
    from utils.conversations import ConversationStore

    image_paths = []
    for index in range(5):
        image = tmp_path / f"image-{index}.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\n" + f"image-{index}".encode())
        image_paths.append(image)
    store = ConversationStore(tmp_path / "conversations")
    store.create()
    line = json.dumps(
        {
            "type": "user",
            "content": [
                {"type": "image", "path": str(path)} for path in image_paths
            ],
        }
    )

    exit_code, runtime, payloads = _run_loop(monkeypatch, [line], store=store)

    assert exit_code == 0
    assert payloads[0]["type"] == "result"
    assert len(runtime.images[0]) == 5


def test_stream_input_preserves_images_with_load_skill(monkeypatch, tmp_path):
    from utils.conversations import ConversationStore

    png = tmp_path / "one.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nfirst-image")
    store = ConversationStore(tmp_path / "conversations")
    store.create()
    line = json.dumps(
        {
            "type": "user",
            "load_skill": "demo",
            "message": {
                "role": "user",
                "content": [
                    {"type": "text", "text": "use this"},
                    {"type": "image", "path": str(png)},
                ],
            },
        }
    )

    exit_code, runtime, _ = _run_loop(monkeypatch, [line], store=store)

    assert exit_code == 0
    assert runtime.queries == ["use this"]
    assert runtime.skill_names == ["demo"]
    assert len(runtime.images[0]) == 1
    assert runtime.images[0][0]["filename"] == "one.png"


def test_stream_json_images_are_native_across_protocols_and_survive_restore(
    monkeypatch,
    tmp_path,
):
    import copy
    from types import SimpleNamespace

    import system.agent_runtime as runtime_module
    import utils.llm_client as llm_client_module
    from system.agent_runtime import AgentRuntime
    from system.tool_registry import ToolRegistry
    from utils.conversations import ConversationStore

    monkeypatch.setattr(runtime_module, "get_memory_pre_recall", lambda: False)
    monkeypatch.setattr(
        runtime_module,
        "inject_project_instructions",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(runtime_module, "get_current_model_config", lambda: None)
    monkeypatch.setattr(runtime_module, "is_plan_mode", lambda: False)
    monkeypatch.setattr(
        runtime_module,
        "GLOBAL_MCP_MANAGER",
        SimpleNamespace(get_registry_snapshot=lambda: ([], {}), get_tools=list),
    )
    monkeypatch.setattr(runtime_module.paths, "workdir", lambda: tmp_path)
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

    png = tmp_path / "one.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nfirst-image")
    jpg = tmp_path / "two.jpg"
    jpg.write_bytes(b"\xff\xd8\xff\xe0second-image")
    store = ConversationStore(tmp_path / "conversations")
    store.create()
    requests = []

    class CapturingClient:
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
            requests.append(copy.deepcopy(messages))
            yield {
                "type": "done",
                "result": SimpleNamespace(
                    text="ok",
                    tool_calls=[],
                    assistant_message={"role": "assistant", "content": "ok"},
                ),
            }

    def factory(**_kwargs):
        return CapturingClient()

    runtime = AgentRuntime(
        store=store,
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=factory,
    )
    first_message = {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {"type": "text", "text": "compare the two images"},
                {
                    "type": "image",
                    "path": str(png),
                    "filename": "one.png",
                    "media_type": "image/png",
                },
                {
                    "type": "image",
                    "path": str(jpg),
                    "filename": "two.jpg",
                    "media_type": "image/jpeg",
                },
            ],
        },
    }
    second_message = {"type": "user", "content": "follow up"}
    monkeypatch.setattr(
        sys,
        "stdin",
        StringIO(
            json.dumps(first_message)
            + "\n"
            + json.dumps(second_message)
            + "\n"
        ),
    )
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id=store.active_id or "")

    exit_code = asyncio.run(StreamJsonInputLoop(runtime, writer).run())

    assert exit_code == 0
    assert len(requests) == 2
    first_request_user = next(
        message for message in requests[0] if message["role"] == "user"
    )
    assert first_request_user["content"][0] == {
        "type": "text",
        "text": "compare the two images",
    }
    first_request_images = [
        block
        for block in first_request_user["content"]
        if block.get("type") == "image"
    ]
    assert [block["filename"] for block in first_request_images] == [
        "one.png",
        "two.jpg",
    ]
    second_request_user = next(
        message for message in requests[1] if message["role"] == "user"
    )
    assert [
        block["filename"]
        for block in second_request_user["content"]
        if isinstance(block, dict) and block.get("type") == "image"
    ] == ["one.png", "two.jpg"]
    assert any(
        message.get("content") == "follow up"
        for message in requests[1]
        if message.get("role") == "user"
    )

    assert store.active_path is not None
    snapshot = store.load(store.active_path)
    persisted_user = next(
        message
        for message in snapshot.messages
        if message["role"] == "user" and isinstance(message.get("content"), list)
    )
    assert [
        block["filename"]
        for block in persisted_user["content"]
        if block.get("type") == "image"
    ] == ["one.png", "two.jpg"]

    restored_runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=factory,
    )
    restored_runtime.restore(snapshot)
    asyncio.run(restored_runtime.run_turn("after restore"))

    assert len(requests) == 3
    restored_request_user = next(
        message
        for message in requests[2]
        if message["role"] == "user" and isinstance(message.get("content"), list)
    )
    assert [
        block["filename"]
        for block in restored_request_user["content"]
        if block.get("type") == "image"
    ] == ["one.png", "two.jpg"]

    root = store.active_root
    assert root is not None
    openai_content = llm_client_module.sanitize_openai_messages(
        [persisted_user],
        root,
    )[0]["content"]
    assert [block["type"] for block in openai_content] == [
        "text",
        "image_url",
        "image_url",
    ]
    assert openai_content[1]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )
    assert openai_content[2]["image_url"]["url"].startswith(
        "data:image/jpeg;base64,",
    )

    _, response_items = llm_client_module.build_openai_responses_request(
        [persisted_user],
        root,
    )
    response_content = response_items[0]["content"]
    assert [block["type"] for block in response_content] == [
        "input_text",
        "input_image",
        "input_image",
    ]
    assert response_content[1]["image_url"].startswith("data:image/png;base64,")
    assert response_content[2]["image_url"].startswith("data:image/jpeg;base64,")

    _, anthropic_messages = llm_client_module.build_anthropic_request_messages(
        [persisted_user],
        root,
    )
    anthropic_content = anthropic_messages[0]["content"]
    assert [block["type"] for block in anthropic_content] == [
        "text",
        "image",
        "image",
    ]
    assert anthropic_content[1]["source"]["media_type"] == "image/png"
    assert anthropic_content[2]["source"]["media_type"] == "image/jpeg"
