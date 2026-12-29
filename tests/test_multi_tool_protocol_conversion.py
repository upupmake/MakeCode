"""多工具调用的跨协议转换回归测试。"""

from __future__ import annotations

import base64
import copy
import json

from utils.llm_client import (
    build_anthropic_request_messages,
    build_openai_responses_request,
    sanitize_openai_messages,
)
from utils.vision import store_image_bytes_attachment

MIN_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    b"\x00\x00\x00\x0cIDATx\x9cc```\x00\x00\x00\x04\x00\x01\xf6\x178U"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _data_uri(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _image(tmp_path, name: str, suffix: bytes) -> tuple[dict, bytes]:
    data = MIN_PNG + suffix
    block = store_image_bytes_attachment(
        tmp_path,
        data,
        name,
        "image/png",
    )
    return block, data


def _assistant(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    tool_calls: list[dict] | None = None,
    content_blocks: list[dict] | None = None,
    source_format: str = "openai_chat",
) -> dict:
    message: dict = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    if content_blocks is not None:
        message["content_blocks"] = content_blocks
    message["message_metadata"] = {
        "source_format": source_format,
        "source_model": "example-model",
    }
    return message


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False),
        },
    }


def _block_call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "type": "tool_call",
        "id": call_id,
        "name": name,
        "arguments": json.dumps(arguments, ensure_ascii=False),
    }


def test_multiple_understand_image_calls_convert_in_order(tmp_path):
    first_block, first_data = _image(tmp_path, "first.png", b"first")
    second_block, second_data = _image(tmp_path, "second.png", b"second")
    third_block, third_data = _image(tmp_path, "third.png", b"third")
    first_args = {"prompt": "第一组", "image_url": ["/tmp/first.png", "/tmp/second.png"]}
    second_args = {"prompt": "第二组", "image_url": "/tmp/third.png"}
    file_args = {"file_path": "/tmp/notes.txt"}
    history = [
        {"role": "user", "content": "比较三张图并读取文件"},
        _assistant(
            content="我同时处理这些请求。",
            reasoning="先理解两组图片，再读文件。",
            tool_calls=[
                _call("call_u1", "UnderstandImage", first_args),
                _call("call_u2", "UnderstandImage", second_args),
                _call("call_f", "FileRead", file_args),
            ],
            content_blocks=[
                {"type": "reasoning", "text": "先理解两组图片，再读文件。"},
                {"type": "text", "text": "我同时处理这些请求。"},
                _block_call("call_u1", "UnderstandImage", first_args),
                _block_call("call_u2", "UnderstandImage", second_args),
                _block_call("call_f", "FileRead", file_args),
            ],
        ),
        {
            "role": "tool",
            "tool_call_id": "call_u1",
            "name": "UnderstandImage",
            "content": "第一组结果",
            "message_metadata": {
                "understand_image_blocks": [first_block, second_block],
            },
        },
        {
            "role": "tool",
            "tool_call_id": "call_u2",
            "name": "UnderstandImage",
            "content": "第二组结果",
            "message_metadata": {
                "understand_image_blocks": [third_block],
            },
        },
        {
            "role": "tool",
            "tool_call_id": "call_f",
            "name": "FileRead",
            "content": "token=ABC123",
        },
        {"role": "assistant", "content": "完成。"},
    ]
    original = copy.deepcopy(history)

    chat = sanitize_openai_messages(history, tmp_path, model="example-model")
    assert [c["function"]["name"] for c in chat[1]["tool_calls"]] == [
        "UnderstandImage",
        "UnderstandImage",
        "FileRead",
    ]
    assert [json.loads(c["function"]["arguments"]) for c in chat[1]["tool_calls"]] == [
        first_args,
        second_args,
        file_args,
    ]
    assert [m["content"] for m in chat if m["role"] == "tool"] == [
        "第一组结果",
        "第二组结果",
        "token=ABC123",
    ]

    _, responses = build_openai_responses_request(
        history,
        tmp_path,
        model="example-model",
    )
    calls = [item for item in responses if item.get("type") == "function_call"]
    assert [item["name"] for item in calls] == [
        "ViewImage",
        "ViewImage",
        "FileRead",
    ]
    assert [item["call_id"] for item in calls] == ["call_u1", "call_u2", "call_f"]
    assert json.loads(calls[0]["arguments"]) == {"image_url": first_args["image_url"]}
    assert json.loads(calls[1]["arguments"]) == {"image_url": second_args["image_url"]}
    outputs = [item for item in responses if item.get("type") == "function_call_output"]
    assert [item["call_id"] for item in outputs] == ["call_u1", "call_u2", "call_f"]
    assert outputs[0]["output"] == [
        {"type": "input_image", "image_url": _data_uri(first_data), "detail": "auto"},
        {"type": "input_image", "image_url": _data_uri(second_data), "detail": "auto"},
    ]
    assert outputs[1]["output"] == [
        {"type": "input_image", "image_url": _data_uri(third_data), "detail": "auto"},
    ]
    assert outputs[2]["output"] == "token=ABC123"

    _, anthropic = build_anthropic_request_messages(
        history,
        tmp_path,
        model="example-model",
    )
    assistant_blocks = anthropic[1]["content"]
    tool_uses = [block for block in assistant_blocks if block["type"] == "tool_use"]
    assert [block["name"] for block in tool_uses] == [
        "ViewImage",
        "ViewImage",
        "FileRead",
    ]
    assert [block["id"] for block in tool_uses] == ["call_u1", "call_u2", "call_f"]
    assert tool_uses[0]["input"] == {"image_url": first_args["image_url"]}
    assert tool_uses[1]["input"] == {"image_url": second_args["image_url"]}
    tool_results = anthropic[2]["content"]
    assert [block["tool_use_id"] for block in tool_results] == [
        "call_u1",
        "call_u2",
        "call_f",
    ]
    assert [block["type"] for block in tool_results[0]["content"]] == ["image", "image"]
    assert [block["source"]["data"] for block in tool_results[0]["content"]] == [
        _b64(first_data),
        _b64(second_data),
    ]
    assert [block["type"] for block in tool_results[1]["content"]] == ["image"]
    assert tool_results[1]["content"][0]["source"]["data"] == _b64(third_data)
    assert tool_results[2]["content"] == "token=ABC123"
    assert history == original


def test_multiple_view_image_calls_chat_skip_preserves_other_tools(tmp_path):
    first_block, first_data = _image(tmp_path, "first.png", b"first")
    second_block, second_data = _image(tmp_path, "second.png", b"second")
    view_first = {"image_url": "/tmp/first.png"}
    view_second = {"image_url": "/tmp/second.png"}
    file_args = {"file_path": "/tmp/notes.txt"}
    history = [
        {"role": "user", "content": "查看两张图并读文件"},
        _assistant(
            content="查看两张图片并读取文件。",
            reasoning="调用两次 ViewImage 和一次 FileRead。",
            tool_calls=[
                _call("call_v1", "ViewImage", view_first),
                _call("call_v2", "ViewImage", view_second),
                _call("call_f", "FileRead", file_args),
            ],
            content_blocks=[
                {"type": "reasoning", "text": "调用两次 ViewImage 和一次 FileRead。"},
                {"type": "text", "text": "查看两张图片并读取文件。"},
                _block_call("call_v1", "ViewImage", view_first),
                _block_call("call_v2", "ViewImage", view_second),
                _block_call("call_f", "FileRead", file_args),
            ],
            source_format="openai_responses",
        ),
        {
            "role": "tool",
            "tool_call_id": "call_v1",
            "name": "ViewImage",
            "content": [
                {"type": "text", "text": "Loaded 1 image(s): first.png"},
                first_block,
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_v2",
            "name": "ViewImage",
            "content": [
                {"type": "text", "text": "Loaded 1 image(s): second.png"},
                second_block,
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_f",
            "name": "FileRead",
            "content": "token=ABC123",
        },
        {"role": "assistant", "content": "完成。"},
    ]
    original = copy.deepcopy(history)

    chat = sanitize_openai_messages(history, tmp_path, model="example-model")
    assert [m["role"] for m in chat] == ["user", "assistant", "tool", "assistant"]
    assert [c["function"]["name"] for c in chat[1]["tool_calls"]] == ["FileRead"]
    assert chat[1]["content"] == "查看两张图片并读取文件。"
    assert chat[1]["reasoning_content"] == "调用两次 ViewImage 和一次 FileRead。"
    assert chat[2]["name"] == "FileRead"
    assert chat[2]["content"] == "token=ABC123"
    assert history == original

    _, responses = build_openai_responses_request(
        history,
        tmp_path,
        model="example-model",
    )
    calls = [item for item in responses if item.get("type") == "function_call"]
    assert [item["name"] for item in calls] == [
        "ViewImage",
        "ViewImage",
        "FileRead",
    ]
    assert [item["call_id"] for item in calls] == ["call_v1", "call_v2", "call_f"]
    outputs = [item for item in responses if item.get("type") == "function_call_output"]
    assert [item["call_id"] for item in outputs] == ["call_v1", "call_v2", "call_f"]
    assert [block["type"] for block in outputs[0]["output"]] == [
        "input_text",
        "input_image",
    ]
    assert outputs[0]["output"][1]["image_url"] == _data_uri(first_data)
    assert outputs[1]["output"][1]["image_url"] == _data_uri(second_data)
    assert outputs[2]["output"] == "token=ABC123"

    _, anthropic = build_anthropic_request_messages(
        history,
        tmp_path,
        model="example-model",
    )
    tool_uses = [
        block
        for block in anthropic[1]["content"]
        if block["type"] == "tool_use"
    ]
    assert [block["name"] for block in tool_uses] == [
        "ViewImage",
        "ViewImage",
        "FileRead",
    ]
    assert [block["id"] for block in tool_uses] == ["call_v1", "call_v2", "call_f"]
    tool_results = anthropic[2]["content"]
    assert [block["tool_use_id"] for block in tool_results] == [
        "call_v1",
        "call_v2",
        "call_f",
    ]
    assert [block["type"] for block in tool_results[0]["content"]] == ["text", "image"]
    assert tool_results[0]["content"][1]["source"]["data"] == _b64(first_data)
    assert tool_results[1]["content"][1]["source"]["data"] == _b64(second_data)
    assert tool_results[2]["content"] == "token=ABC123"
    assert history == original


def test_mixed_understand_and_view_image_calls_convert_in_order(tmp_path):
    understand_first, understand_first_data = _image(
        tmp_path,
        "understand-first.png",
        b"understand-first",
    )
    understand_second, understand_second_data = _image(
        tmp_path,
        "understand-second.png",
        b"understand-second",
    )
    view_block, view_data = _image(tmp_path, "view.png", b"view")
    understand_args = {
        "prompt": "理解两张图",
        "image_url": ["/tmp/u1.png", "/tmp/u2.png"],
    }
    view_args = {"image_url": "/tmp/v.png"}
    file_args = {"file_path": "/tmp/notes.txt"}
    history = [
        {"role": "user", "content": "混合调用"},
        _assistant(
            content="混合调用结果。",
            tool_calls=[
                _call("call_u", "UnderstandImage", understand_args),
                _call("call_v", "ViewImage", view_args),
                _call("call_f", "FileRead", file_args),
            ],
            content_blocks=[
                {"type": "text", "text": "混合调用结果。"},
                _block_call("call_u", "UnderstandImage", understand_args),
                _block_call("call_v", "ViewImage", view_args),
                _block_call("call_f", "FileRead", file_args),
            ],
        ),
        {
            "role": "tool",
            "tool_call_id": "call_u",
            "name": "UnderstandImage",
            "content": "理解文本",
            "message_metadata": {
                "understand_image_blocks": [understand_first, understand_second],
            },
        },
        {
            "role": "tool",
            "tool_call_id": "call_v",
            "name": "ViewImage",
            "content": [
                {"type": "text", "text": "Loaded 1 image(s): view.png"},
                view_block,
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_f",
            "name": "FileRead",
            "content": "token=ABC123",
        },
    ]
    original = copy.deepcopy(history)

    chat = sanitize_openai_messages(history, tmp_path, model="example-model")
    assert [c["function"]["name"] for c in chat[1]["tool_calls"]] == [
        "UnderstandImage",
        "FileRead",
    ]
    assert [m["name"] for m in chat if m["role"] == "tool"] == [
        "UnderstandImage",
        "FileRead",
    ]
    assert [m["content"] for m in chat if m["role"] == "tool"] == [
        "理解文本",
        "token=ABC123",
    ]

    _, responses = build_openai_responses_request(
        history,
        tmp_path,
        model="example-model",
    )
    calls = [item for item in responses if item.get("type") == "function_call"]
    assert [item["name"] for item in calls] == [
        "ViewImage",
        "ViewImage",
        "FileRead",
    ]
    assert [item["call_id"] for item in calls] == ["call_u", "call_v", "call_f"]
    assert json.loads(calls[0]["arguments"]) == {
        "image_url": understand_args["image_url"],
    }
    outputs = [item for item in responses if item.get("type") == "function_call_output"]
    assert [item["call_id"] for item in outputs] == ["call_u", "call_v", "call_f"]
    assert outputs[0]["output"] == [
        {
            "type": "input_image",
            "image_url": _data_uri(understand_first_data),
            "detail": "auto",
        },
        {
            "type": "input_image",
            "image_url": _data_uri(understand_second_data),
            "detail": "auto",
        },
    ]
    assert [block["type"] for block in outputs[1]["output"]] == [
        "input_text",
        "input_image",
    ]
    assert outputs[1]["output"][1]["image_url"] == _data_uri(view_data)
    assert outputs[2]["output"] == "token=ABC123"

    _, anthropic = build_anthropic_request_messages(
        history,
        tmp_path,
        model="example-model",
    )
    tool_uses = [
        block
        for block in anthropic[1]["content"]
        if block["type"] == "tool_use"
    ]
    assert [block["id"] for block in tool_uses] == ["call_u", "call_v", "call_f"]
    assert [block["name"] for block in tool_uses] == [
        "ViewImage",
        "ViewImage",
        "FileRead",
    ]
    assert tool_uses[0]["input"] == {"image_url": understand_args["image_url"]}
    tool_results = anthropic[2]["content"]
    assert [block["tool_use_id"] for block in tool_results] == [
        "call_u",
        "call_v",
        "call_f",
    ]
    assert [block["type"] for block in tool_results[0]["content"]] == ["image", "image"]
    assert [block["source"]["data"] for block in tool_results[0]["content"]] == [
        _b64(understand_first_data),
        _b64(understand_second_data),
    ]
    assert [block["type"] for block in tool_results[1]["content"]] == ["text", "image"]
    assert tool_results[1]["content"][1]["source"]["data"] == _b64(view_data)
    assert tool_results[2]["content"] == "token=ABC123"
    assert history == original


def test_content_blocks_only_multiple_tool_calls_convert(tmp_path):
    file_args = {"file_path": "/tmp/a.txt"}
    time_args = {}
    history = [
        {"role": "user", "content": "read and time"},
        _assistant(
            content="working",
            content_blocks=[
                {"type": "text", "text": "working"},
                _block_call("call_f", "FileRead", file_args),
                _block_call("call_t", "GetSystemTime", time_args),
            ],
        ),
        {
            "role": "tool",
            "tool_call_id": "call_f",
            "name": "FileRead",
            "content": "file-content",
        },
        {
            "role": "tool",
            "tool_call_id": "call_t",
            "name": "GetSystemTime",
            "content": "2026-12-29 10:00:00",
        },
    ]
    original = copy.deepcopy(history)

    chat = sanitize_openai_messages(history, tmp_path)
    assert [c["function"]["name"] for c in chat[1]["tool_calls"]] == [
        "FileRead",
        "GetSystemTime",
    ]
    assert [m["name"] for m in chat if m["role"] == "tool"] == [
        "FileRead",
        "GetSystemTime",
    ]

    _, responses = build_openai_responses_request(history, tmp_path)
    assert [
        (item.get("type"), item.get("name") or item.get("call_id"))
        for item in responses
        if item.get("type") in {"function_call", "function_call_output"}
    ] == [
        ("function_call", "FileRead"),
        ("function_call", "GetSystemTime"),
        ("function_call_output", "call_f"),
        ("function_call_output", "call_t"),
    ]

    _, anthropic = build_anthropic_request_messages(history, tmp_path)
    tool_uses = [
        block
        for block in anthropic[1]["content"]
        if block["type"] == "tool_use"
    ]
    assert [block["name"] for block in tool_uses] == ["FileRead", "GetSystemTime"]
    assert [block["id"] for block in tool_uses] == ["call_f", "call_t"]
    tool_results = anthropic[2]["content"]
    assert [block["tool_use_id"] for block in tool_results] == ["call_f", "call_t"]
    assert history == original
