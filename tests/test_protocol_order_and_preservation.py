"""图片顺序与跨协议信息保留回归测试。"""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools import understand_image
from tools.understand_image import UnderstandImageResult
from tools.understand_image import understand_image as understand_image_handler
from utils.conversations import ConversationStore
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


class _FakeVisionClient:
    def __init__(self, text: str):
        self.text = text
        self.messages = None

    async def generate_stream(self, messages, tools=None):
        self.messages = messages
        yield {"type": "done", "result": SimpleNamespace(text=self.text)}


@pytest.mark.anyio
async def test_understand_image_multi_image_order_and_mixed_tools_preserved(
    tmp_path,
    monkeypatch,
):
    paths = []
    payloads = []
    for index, name in enumerate(("one.png", "two.png", "three.png"), start=1):
        path = tmp_path / name
        data = MIN_PNG + f"image-{index}".encode()
        path.write_bytes(data)
        paths.append(str(path))
        payloads.append(data)
    monkeypatch.setattr(
        "tools.understand_image.safe_path",
        lambda p, tool_name="": Path(p).resolve(),
    )
    conversation_root = tmp_path / "conversation"
    client = _FakeVisionClient("三张图")
    with (
        patch.object(understand_image, "is_understand_image_enabled", return_value=True),
        patch.object(
            understand_image,
            "create_image_understanding_llm_client",
            return_value=client,
        ),
        patch.object(understand_image, "close_async_llm_client", return_value=None),
        patch.object(understand_image, "post_tui"),
    ):
        output = await understand_image_handler(
            "按顺序描述",
            paths,
            conversation_root=conversation_root,
        )

    assert isinstance(output, UnderstandImageResult)
    assert output == "三张图"
    assert [block["filename"] for block in output.image_blocks] == [
        "one.png",
        "two.png",
        "three.png",
    ]
    assert len({block["attachment_id"] for block in output.image_blocks}) == 3
    assert [
        block["data"]
        for block in client.messages[1]["content"]
        if block["type"] == "image"
    ] == payloads

    understand_args = json.dumps(
        {"prompt": "按顺序描述", "image_url": paths},
        ensure_ascii=False,
    )
    file_args = json.dumps({"file_path": "/tmp/notes.txt"}, ensure_ascii=False)
    history = [
        {"role": "user", "content": "先理解图片再读文件"},
        {
            "role": "assistant",
            "content": "我先理解图片并读取文件。",
            "reasoning_content": "先调用 UnderstandImage，再调用 FileRead。",
            "tool_calls": [
                {
                    "id": "call_u",
                    "type": "function",
                    "function": {"name": "UnderstandImage", "arguments": understand_args},
                },
                {
                    "id": "call_f",
                    "type": "function",
                    "function": {"name": "FileRead", "arguments": file_args},
                },
            ],
            "content_blocks": [
                {"type": "reasoning", "text": "先调用 UnderstandImage，再调用 FileRead。"},
                {"type": "text", "text": "我先理解图片并读取文件。"},
                {
                    "type": "tool_call",
                    "id": "call_u",
                    "name": "UnderstandImage",
                    "arguments": understand_args,
                },
                {
                    "type": "tool_call",
                    "id": "call_f",
                    "name": "FileRead",
                    "arguments": file_args,
                },
            ],
            "message_metadata": {
                "source_format": "openai_chat",
                "source_model": "example-model",
            },
        },
        {
            "role": "tool",
            "tool_call_id": "call_u",
            "name": "UnderstandImage",
            "content": "三张图",
            "message_metadata": {
                "understand_image_blocks": output.image_blocks,
            },
        },
        {
            "role": "tool",
            "tool_call_id": "call_f",
            "name": "FileRead",
            "content": "token=ABC123",
        },
        {
            "role": "assistant",
            "content": "图片是红、绿、蓝，文件是 token=ABC123。",
        },
    ]
    original = copy.deepcopy(history)

    chat = sanitize_openai_messages(history, conversation_root, model="example-model")
    assert [call["function"]["name"] for call in chat[1]["tool_calls"]] == [
        "UnderstandImage",
        "FileRead",
    ]
    assert json.loads(chat[1]["tool_calls"][0]["function"]["arguments"]) == {
        "prompt": "按顺序描述",
        "image_url": paths,
    }
    assert [m["name"] for m in chat if m["role"] == "tool"] == [
        "UnderstandImage",
        "FileRead",
    ]
    assert [m["content"] for m in chat if m["role"] == "tool"] == [
        "三张图",
        "token=ABC123",
    ]
    assert chat[1]["content"] == "我先理解图片并读取文件。"
    assert chat[1]["reasoning_content"] == "先调用 UnderstandImage，再调用 FileRead。"

    _, responses = build_openai_responses_request(
        history,
        conversation_root,
        model="example-model",
    )
    assert [item.get("type") or item.get("role") for item in responses] == [
        "user",
        "reasoning",
        "message",
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
        "message",
    ]
    view_call = responses[3]
    assert view_call["name"] == "ViewImage"
    assert json.loads(view_call["arguments"]) == {"image_url": paths}
    file_call = responses[4]
    assert file_call["name"] == "FileRead"
    assert json.loads(file_call["arguments"]) == {"file_path": "/tmp/notes.txt"}
    outputs = {
        item["call_id"]: item
        for item in responses
        if item.get("type") == "function_call_output"
    }
    assert list(outputs) == ["call_u", "call_f"]
    assert outputs["call_u"]["output"] == [
        {"type": "input_image", "image_url": _data_uri(data), "detail": "auto"}
        for data in payloads
    ]
    assert outputs["call_f"]["output"] == "token=ABC123"

    _, anthropic = build_anthropic_request_messages(
        history,
        conversation_root,
        model="example-model",
    )
    assistant_content = anthropic[1]["content"]
    assert [block["type"] for block in assistant_content] == [
        "thinking",
        "text",
        "tool_use",
        "tool_use",
    ]
    assert assistant_content[2]["name"] == "ViewImage"
    assert assistant_content[2]["input"] == {"image_url": paths}
    assert assistant_content[3]["name"] == "FileRead"
    assert assistant_content[3]["input"] == {"file_path": "/tmp/notes.txt"}
    tool_results = anthropic[2]["content"]
    assert [block["tool_use_id"] for block in tool_results] == ["call_u", "call_f"]
    assert tool_results[0]["content"] == [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": _b64(data),
            },
        }
        for data in payloads
    ]
    assert tool_results[1]["content"] == "token=ABC123"
    assert history == original


def test_user_content_order_preserved_for_all_protocols(tmp_path):
    first = store_image_bytes_attachment(
        tmp_path,
        MIN_PNG + b"first",
        "first.png",
        "image/png",
    )
    second = store_image_bytes_attachment(
        tmp_path,
        MIN_PNG + b"second",
        "second.png",
        "image/png",
    )
    history = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "text-1"},
                first,
                {"type": "text", "text": "text-2"},
                second,
            ],
        }
    ]
    original = copy.deepcopy(history)

    chat = sanitize_openai_messages(history, tmp_path)
    assert [block["type"] for block in chat[0]["content"]] == [
        "text",
        "image_url",
        "text",
        "image_url",
    ]
    assert [block.get("text") for block in chat[0]["content"] if block["type"] == "text"] == [
        "text-1",
        "text-2",
    ]
    assert [
        block["image_url"]["url"]
        for block in chat[0]["content"]
        if block["type"] == "image_url"
    ] == [_data_uri(MIN_PNG + b"first"), _data_uri(MIN_PNG + b"second")]

    _, responses = build_openai_responses_request(history, tmp_path)
    assert [block["type"] for block in responses[0]["content"]] == [
        "input_text",
        "input_image",
        "input_text",
        "input_image",
    ]
    assert [block.get("text") for block in responses[0]["content"] if block["type"] == "input_text"] == [
        "text-1",
        "text-2",
    ]
    assert [
        block["image_url"]
        for block in responses[0]["content"]
        if block["type"] == "input_image"
    ] == [_data_uri(MIN_PNG + b"first"), _data_uri(MIN_PNG + b"second")]

    _, anthropic = build_anthropic_request_messages(history, tmp_path)
    assert [block["type"] for block in anthropic[0]["content"]] == [
        "text",
        "image",
        "text",
        "image",
    ]
    assert [block.get("text") for block in anthropic[0]["content"] if block["type"] == "text"] == [
        "text-1",
        "text-2",
    ]
    assert [
        block["source"]["data"]
        for block in anthropic[0]["content"]
        if block["type"] == "image"
    ] == [_b64(MIN_PNG + b"first"), _b64(MIN_PNG + b"second")]
    assert history == original


def test_view_image_multi_image_order_and_mixed_tool_preservation(tmp_path):
    first = store_image_bytes_attachment(
        tmp_path,
        MIN_PNG + b"first",
        "first.png",
        "image/png",
    )
    second = store_image_bytes_attachment(
        tmp_path,
        MIN_PNG + b"second",
        "second.png",
        "image/png",
    )
    view_args = json.dumps({"image_url": ["first.png", "second.png"]}, ensure_ascii=False)
    file_args = json.dumps({"file_path": "/tmp/notes.txt"}, ensure_ascii=False)
    history = [
        {"role": "user", "content": "look"},
        {
            "role": "assistant",
            "content": "查看两张图片并读文件。",
            "reasoning_content": "调用 ViewImage 和 FileRead。",
            "tool_calls": [
                {
                    "id": "call_v",
                    "type": "function",
                    "function": {"name": "ViewImage", "arguments": view_args},
                },
                {
                    "id": "call_f",
                    "type": "function",
                    "function": {"name": "FileRead", "arguments": file_args},
                },
            ],
            "content_blocks": [
                {"type": "reasoning", "text": "调用 ViewImage 和 FileRead。"},
                {"type": "text", "text": "查看两张图片并读文件。"},
                {
                    "type": "tool_call",
                    "id": "call_v",
                    "name": "ViewImage",
                    "arguments": view_args,
                },
                {
                    "type": "tool_call",
                    "id": "call_f",
                    "name": "FileRead",
                    "arguments": file_args,
                },
            ],
            "message_metadata": {
                "source_format": "openai_responses",
                "source_model": "example-model",
            },
        },
        {
            "role": "tool",
            "tool_call_id": "call_v",
            "name": "ViewImage",
            "content": [
                {"type": "text", "text": "Loaded 2 image(s): first.png, second.png"},
                first,
                second,
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_f",
            "name": "FileRead",
            "content": "token=ABC123",
        },
        {
            "role": "assistant",
            "content": "图片是红、绿，文件是 token=ABC123。",
        },
    ]
    original = copy.deepcopy(history)

    chat = sanitize_openai_messages(history, tmp_path, model="example-model")
    assert [m["role"] for m in chat] == ["user", "assistant", "tool", "assistant"]
    assert [call["function"]["name"] for call in chat[1]["tool_calls"]] == ["FileRead"]
    assert chat[1]["content"] == "查看两张图片并读文件。"
    assert chat[1]["reasoning_content"] == "调用 ViewImage 和 FileRead。"
    assert chat[2]["name"] == "FileRead"
    assert chat[2]["content"] == "token=ABC123"
    assert chat[3]["content"] == "图片是红、绿，文件是 token=ABC123。"
    assert history == original

    _, responses = build_openai_responses_request(
        history,
        tmp_path,
        model="example-model",
    )
    assert [item.get("type") or item.get("role") for item in responses] == [
        "user",
        "reasoning",
        "message",
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
        "message",
    ]
    outputs = {
        item["call_id"]: item
        for item in responses
        if item.get("type") == "function_call_output"
    }
    assert [block["type"] for block in outputs["call_v"]["output"]] == [
        "input_text",
        "input_image",
        "input_image",
    ]
    assert [
        block["image_url"]
        for block in outputs["call_v"]["output"]
        if block["type"] == "input_image"
    ] == [_data_uri(MIN_PNG + b"first"), _data_uri(MIN_PNG + b"second")]
    assert outputs["call_f"]["output"] == "token=ABC123"

    _, anthropic = build_anthropic_request_messages(
        history,
        tmp_path,
        model="example-model",
    )
    assert anthropic[1]["content"][2]["name"] == "ViewImage"
    assert anthropic[1]["content"][3]["name"] == "FileRead"
    tool_results = anthropic[2]["content"]
    assert [block["tool_use_id"] for block in tool_results] == ["call_v", "call_f"]
    assert [block["type"] for block in tool_results[0]["content"]] == [
        "text",
        "image",
        "image",
    ]
    assert [
        block["source"]["data"]
        for block in tool_results[0]["content"]
        if block["type"] == "image"
    ] == [_b64(MIN_PNG + b"first"), _b64(MIN_PNG + b"second")]
    assert tool_results[1]["content"] == "token=ABC123"
    assert history == original


def test_chat_projection_preserves_order_of_multiple_generic_tool_images(tmp_path):
    first = store_image_bytes_attachment(
        tmp_path,
        MIN_PNG + b"first",
        "first.png",
        "image/png",
    )
    second = store_image_bytes_attachment(
        tmp_path,
        MIN_PNG + b"second",
        "second.png",
        "image/png",
    )
    history = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "OtherImageTool", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "OtherImageTool",
            "content": [
                {"type": "text", "text": "two images"},
                first,
                second,
            ],
        },
        {"role": "user", "content": "next"},
    ]
    original = copy.deepcopy(history)

    chat = sanitize_openai_messages(history, tmp_path)

    assert [m["role"] for m in chat] == ["assistant", "tool", "user", "user"]
    assert chat[1]["content"] == (
        "two images\n[图片：first.png]\n[图片：second.png]"
    )
    assert [
        block["image_url"]["url"]
        for block in chat[2]["content"]
        if block["type"] == "image_url"
    ] == [_data_uri(MIN_PNG + b"first"), _data_uri(MIN_PNG + b"second")]
    assert history == original


def test_conversation_store_preserves_understand_image_block_order(tmp_path):
    store = ConversationStore(tmp_path / "conversations")
    store.create()
    root = store.active_root
    assert root is not None
    blocks = [
        store_image_bytes_attachment(
            root,
            MIN_PNG + f"image-{index}".encode(),
            f"image-{index}.png",
            "image/png",
        )
        for index in range(1, 4)
    ]
    store.save_messages([
        {
            "role": "tool",
            "tool_call_id": "call_u",
            "name": "UnderstandImage",
            "content": "三张图",
            "message_metadata": {
                "understand_image_blocks": blocks,
            },
        }
    ])

    snapshot = store.load(store.active_path)

    assert snapshot.messages[0]["message_metadata"]["understand_image_blocks"] == blocks
