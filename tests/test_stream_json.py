import json
from io import StringIO

from system.agent_runtime import TurnResult
from system.output_sinks import StreamJsonWriter


def _lines(stream):
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def test_stream_json_writer_emits_init_events_and_result():
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id="conv_test", include_partial=True)
    writer.init(
        model="test-model",
        cwd="/tmp",
        permission_mode="default",
        tools=["FileRead"],
    )
    writer.handle_runtime_event({"type": "text_delta", "text": "hello"})
    writer.handle_runtime_event(
        {
            "type": "assistant_done",
            "message": {"role": "assistant", "content": "hello"},
            "text": "hello",
            "tool_calls": [],
        }
    )
    writer.handle_runtime_event(
        {"type": "tool_use", "id": "t1", "name": "FileRead", "input": {"path": "a"}}
    )
    writer.handle_runtime_event(
        {
            "type": "tool_result",
            "tool_use_id": "t1",
            "name": "FileRead",
            "content": "data",
            "is_error": False,
        }
    )
    writer.write_result(
        TurnResult(
            text="hello",
            session_id="conv_test",
            messages=[],
            usage={"context_tokens": 10},
            duration_ms=5,
        )
    )

    payloads = _lines(stream)
    assert [payload["type"] for payload in payloads] == [
        "system",
        "assistant_delta",
        "assistant",
        "tool_use",
        "tool_result",
        "result",
    ]
    assert payloads[0]["subtype"] == "init"
    assert payloads[0]["session_id"] == "conv_test"
    assert payloads[1]["text"] == "hello"
    assert payloads[-1]["subtype"] == "success"
    assert payloads[-1]["result"] == "hello"


def test_stream_json_writer_parses_json_string_tool_input():
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id="conv_test")

    writer.handle_runtime_event(
        {
            "type": "tool_use",
            "id": "t1",
            "name": "FileRead",
            "input": '{"path": "a"}',
        }
    )

    payload = _lines(stream)[0]
    assert payload["input"] == {"path": "a"}


def test_stream_json_writer_suppresses_partial_deltas_by_default():
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id="conv_test")
    writer.handle_runtime_event({"type": "text_delta", "text": "hello"})
    writer.handle_runtime_event(
        {
            "type": "assistant_done",
            "message": {"role": "assistant", "content": "hello"},
            "text": "hello",
            "tool_calls": [],
        }
    )

    payloads = _lines(stream)
    assert [payload["type"] for payload in payloads] == ["assistant"]


def test_stream_json_writer_emits_reasoning_delta_only_with_partial_messages():
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id="conv_test", include_partial=True)
    writer.handle_runtime_event(
        {
            "type": "reasoning_delta",
            "text": "thinking",
            "seq": 4,
            "ts": "2026-12-18T12:00:00Z",
            "turn_id": "turn_1",
        }
    )

    assert _lines(stream) == [
        {
            "type": "reasoning_delta",
            "text": "thinking",
            "seq": 4,
            "ts": "2026-12-18T12:00:00Z",
            "turn_id": "turn_1",
            "session_id": "conv_test",
        }
    ]

    hidden = StringIO()
    StreamJsonWriter(hidden, session_id="conv_test").handle_runtime_event(
        {"type": "reasoning_delta", "text": "thinking"}
    )
    assert hidden.getvalue() == ""


def test_stream_json_writer_emits_usage_event_with_envelope():
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id="conv_test")
    writer.handle_runtime_event(
        {
            "type": "usage",
            "usage": {"input_tokens": 100, "output_tokens": 5},
            "cumulative": {"input_tokens": 100, "output_tokens": 5},
            "context": {"total": 120, "threshold": 1000, "usage_percent": 12.0},
            "seq": 7,
            "ts": "2026-12-18T12:00:00Z",
            "turn_id": "turn_2",
        }
    )

    assert _lines(stream) == [
        {
            "type": "usage",
            "usage": {"input_tokens": 100, "output_tokens": 5},
            "cumulative": {"input_tokens": 100, "output_tokens": 5},
            "context": {"total": 120, "threshold": 1000, "usage_percent": 12.0},
            "seq": 7,
            "ts": "2026-12-18T12:00:00Z",
            "turn_id": "turn_2",
            "session_id": "conv_test",
        }
    ]


def test_stream_json_writer_keeps_assistant_payload_shape_unchanged():
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id="conv_test")
    message = {
        "role": "assistant",
        "content": "hello",
        "reasoning_content": "visible reasoning",
        "content_blocks": [{"type": "reasoning", "text": "visible reasoning"}],
        "message_metadata": {
            "source_format": "anthropic",
            "source_model": "claude-test",
            "native_blocks": [
                {
                    "type": "thinking",
                    "thinking": "visible reasoning",
                    "signature": "sig",
                },
                {"type": "redacted_thinking", "data": "opaque"},
            ],
        },
    }
    writer.handle_runtime_event(
        {
            "type": "assistant_done",
            "message": message,
            "text": "hello",
            "tool_calls": [],
        }
    )

    assert _lines(stream) == [
        {
            "type": "assistant",
            "message": message,
            "session_id": "conv_test",
        }
    ]


def test_stream_json_writer_emits_compact_events_and_result_compactions():
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id="conv_test")
    writer.handle_runtime_event(
        {
            "type": "compact",
            "phase": "start",
            "scope": "tool_output",
            "tokens_before": 100,
        }
    )
    writer.handle_runtime_event(
        {
            "type": "compact",
            "phase": "summary_delta",
            "scope": "partial",
            "text": "sum",
        }
    )
    writer.write_result(
        TurnResult(
            text="ok",
            session_id="conv_test",
            messages=[],
            compactions=[
                {
                    "type": "compact",
                    "phase": "end",
                    "scope": "tool_output",
                    "status": "success",
                }
            ],
        )
    )

    payloads = _lines(stream)
    assert [payload["type"] for payload in payloads] == [
        "compact",
        "compact",
        "result",
    ]
    assert payloads[0]["session_id"] == "conv_test"
    assert payloads[1]["text"] == "sum"
    assert payloads[-1]["compactions"] == [
        {
            "type": "compact",
            "phase": "end",
            "scope": "tool_output",
            "status": "success",
        }
    ]


def test_stream_json_writer_emits_tool_status_events_with_envelope():
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id="conv_test")
    writer.handle_runtime_event(
        {
            "type": "tool_status",
            "tool_use_id": "t1",
            "name": "RunTerminalCommand",
            "status": "start",
            "seq": 5,
            "ts": "2026-12-18T12:00:00Z",
            "turn_id": "turn_1",
        }
    )
    writer.handle_runtime_event(
        {
            "type": "tool_status",
            "tool_use_id": "t1",
            "name": "RunTerminalCommand",
            "status": "completed",
            "elapsed_ms": 42,
            "seq": 6,
            "ts": "2026-12-18T12:00:01Z",
            "turn_id": "turn_1",
        }
    )

    assert _lines(stream) == [
        {
            "type": "tool_status",
            "tool_use_id": "t1",
            "name": "RunTerminalCommand",
            "status": "start",
            "seq": 5,
            "ts": "2026-12-18T12:00:00Z",
            "turn_id": "turn_1",
            "session_id": "conv_test",
        },
        {
            "type": "tool_status",
            "tool_use_id": "t1",
            "name": "RunTerminalCommand",
            "status": "completed",
            "elapsed_ms": 42,
            "seq": 6,
            "ts": "2026-12-18T12:00:01Z",
            "turn_id": "turn_1",
            "session_id": "conv_test",
        },
    ]


def test_stream_json_writer_emits_tool_progress_only_with_partial_messages():
    event = {
        "type": "tool_progress",
        "tool_use_id": "t1",
        "name": "RunTerminalCommand",
        "output_delta": "hello\n",
        "seq": 7,
        "ts": "2026-12-18T12:00:02Z",
        "turn_id": "turn_1",
    }
    stream = StringIO()
    StreamJsonWriter(
        stream, session_id="conv_test", include_partial=True
    ).handle_runtime_event(event)

    assert _lines(stream) == [
        {
            "type": "tool_progress",
            "tool_use_id": "t1",
            "name": "RunTerminalCommand",
            "output_delta": "hello\n",
            "seq": 7,
            "ts": "2026-12-18T12:00:02Z",
            "turn_id": "turn_1",
            "session_id": "conv_test",
        }
    ]

    hidden = StringIO()
    StreamJsonWriter(hidden, session_id="conv_test").handle_runtime_event(event)
    assert hidden.getvalue() == ""


def test_stream_json_writer_emits_heartbeat_and_task_update_events():
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id="conv_test")
    writer.handle_runtime_event(
        {
            "type": "heartbeat",
            "phase": "tool_completed",
            "tool_name": "RunTerminalCommand",
            "elapsed_ms": 15000,
            "busy": True,
            "seq": 8,
            "ts": "2026-12-18T12:00:03Z",
            "turn_id": "turn_1",
        }
    )
    writer.handle_runtime_event(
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
                }
            ],
            "seq": 9,
            "ts": "2026-12-18T12:00:04Z",
            "turn_id": "turn_1",
        }
    )

    assert _lines(stream) == [
        {
            "type": "heartbeat",
            "phase": "tool_completed",
            "tool_name": "RunTerminalCommand",
            "elapsed_ms": 15000,
            "busy": True,
            "seq": 8,
            "ts": "2026-12-18T12:00:03Z",
            "turn_id": "turn_1",
            "session_id": "conv_test",
        },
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
                }
            ],
            "seq": 9,
            "ts": "2026-12-18T12:00:04Z",
            "turn_id": "turn_1",
            "session_id": "conv_test",
        },
    ]


def test_stream_json_writer_emits_injection_event_with_envelope():
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id="conv_test")
    writer.handle_runtime_event(
        {
            "type": "injection",
            "tokens": ["dlv_1", "dlv_2"],
            "count": 1,
            "seq": 10,
            "ts": "2026-12-18T12:00:05Z",
            "turn_id": "turn_1",
        }
    )

    assert _lines(stream) == [
        {
            "type": "injection",
            "tokens": ["dlv_1", "dlv_2"],
            "count": 1,
            "seq": 10,
            "ts": "2026-12-18T12:00:05Z",
            "turn_id": "turn_1",
            "session_id": "conv_test",
        }
    ]
