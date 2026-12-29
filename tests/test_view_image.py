import base64
import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from openai.types.responses.response_input_param import ResponseInputItemParam
from pydantic import TypeAdapter

from system.models import ModelConfig
from system.tool_registry import ToolRegistry
from tools import view_image
from tools.understand_image import UNDERSTAND_IMAGE_TOOLS
from tools.view_image import VIEW_IMAGE_TOOLS, ViewImage
from tools.view_image import view_image as view_image_handler
from utils.conversations import ConversationStore
from utils.llm_client import (
    AsyncBaseLLMClient,
    build_anthropic_request_messages,
    build_openai_responses_request,
    format_anthropic_tools,
    format_openai_responses_tools,
    format_openai_tools,
    sanitize_openai_messages,
)
from utils.tool_validation import (
    format_tool_result_text,
    is_tool_result_content_blocks,
    normalize_tool_messages,
)
from utils.vision import (
    MAX_PROTOCOL_IMAGE_COUNT,
    resolve_image_attachment,
    store_image_bytes_attachment,
)

MIN_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    b"\x00\x00\x00\x0cIDATx\x9cc```\x00\x00\x00\x04\x00\x01\xf6\x178U"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


@pytest.fixture
def png_file(tmp_path, monkeypatch):
    path = tmp_path / "sample.png"
    path.write_bytes(MIN_PNG)
    monkeypatch.setattr(
        "tools.understand_image.safe_path",
        lambda p, tool_name="": Path(p).resolve(),
    )
    return path


def test_view_image_accepts_single_or_bounded_image_list():
    single = ViewImage.model_validate({"image_url": "one.png"})
    multiple = ViewImage.model_validate({"image_url": ["one.png", "two.png"]})

    assert single.image_url == "one.png"
    assert multiple.image_url == ["one.png", "two.png"]

    with pytest.raises(ValueError, match="at least 1"):
        ViewImage.model_validate({"image_url": []})
    with pytest.raises(ValueError, match=f"at most {MAX_PROTOCOL_IMAGE_COUNT}"):
        ViewImage.model_validate({
            "image_url": [f"{index}.png" for index in range(MAX_PROTOCOL_IMAGE_COUNT + 1)],
        })
    with pytest.raises(ValueError, match=r"Image 2.*must not be empty"):
        ViewImage.model_validate({"image_url": ["one.png", "   "]})


@pytest.mark.anyio
async def test_view_image_returns_canonical_image_blocks_and_stores_attachments(
    tmp_path,
    png_file,
):
    conversation_root = tmp_path / "conversation"
    conversation_root.mkdir()
    second_path = tmp_path / "second.png"
    second_data = MIN_PNG + b"second"
    second_path.write_bytes(second_data)
    second_path = Path(second_path).resolve()

    with patch.object(view_image, "is_understand_image_enabled", return_value=True):
        output = await view_image_handler(
            [str(png_file), str(second_path)],
            conversation_root=conversation_root,
        )

    assert isinstance(output, list)
    assert output[0]["type"] == "text"
    assert "sample.png" in output[0]["text"]
    assert "second.png" in output[0]["text"]
    assert [block["type"] for block in output[1:]] == ["image", "image"]
    assert output[1]["filename"] == "sample.png"
    assert output[2]["filename"] == "second.png"
    assert output[1]["media_type"] == "image/png"
    record, data = resolve_image_attachment(conversation_root, output[1])
    assert record == output[1]
    assert data == MIN_PNG
    assert resolve_image_attachment(conversation_root, output[2])[1] == second_data
    assert is_tool_result_content_blocks(output)
    assert format_tool_result_text(output) == (
        "Loaded 2 image(s) for native inspection: sample.png, second.png\n"
        "[图片：sample.png]\n"
        "[图片：second.png]"
    )


@pytest.mark.anyio
async def test_view_image_reports_errors_without_storing_images(tmp_path, png_file):
    conversation_root = tmp_path / "conversation"
    conversation_root.mkdir()
    missing = tmp_path / "missing.png"

    with patch.object(view_image, "is_understand_image_enabled", return_value=False):
        disabled = await view_image_handler(str(png_file), conversation_root=conversation_root)
    assert disabled.startswith("Error: Image input is disabled")

    with patch.object(view_image, "is_understand_image_enabled", return_value=True):
        no_root = await view_image_handler(str(png_file))
        bad = await view_image_handler(
            [str(png_file), str(missing)],
            conversation_root=conversation_root,
        )

    assert no_root.startswith("Error: No active conversation")
    assert bad == f"Error: Image 2 ({str(missing)!r}): Image file not found: {missing}"
    assert not (conversation_root / "attachments").exists()


@pytest.mark.anyio
async def test_view_image_uses_view_image_tool_name_for_safe_path(
    tmp_path,
    png_file,
    monkeypatch,
):
    seen_tool_names = []

    def record_safe_path(path, tool_name=""):
        seen_tool_names.append(tool_name)
        return Path(path).resolve()

    monkeypatch.setattr("tools.understand_image.safe_path", record_safe_path)
    with patch.object(view_image, "is_understand_image_enabled", return_value=True):
        output = await view_image_handler(
            str(png_file),
            conversation_root=tmp_path / "conversation",
        )

    assert isinstance(output, list)
    assert seen_tool_names == ["ViewImage"]


def test_view_image_tool_surface_follows_model_protocol(monkeypatch):
    import main as main_module

    class FakeClient:
        def format_tools(self, tools):
            return tools

    for message_format, expected, absent in [
        ("openai_chat", "UnderstandImage", "ViewImage"),
        ("openai_responses", "ViewImage", "UnderstandImage"),
        ("anthropic", "ViewImage", "UnderstandImage"),
    ]:
        model = ModelConfig(
            "https://example.com",
            "key",
            "model",
            message_format=message_format,
        )
        monkeypatch.setattr("system.models.get_current_model_config", lambda model=model: model)
        monkeypatch.setattr(main_module, "is_understand_image_enabled", lambda: True)
        monkeypatch.setattr(
            "system.tool_registry.is_understand_image_enabled",
            lambda: True,
        )

        names = {
            (tool.get("function") or {}).get("name", tool.get("name"))
            for tool in main_module._get_all_tools_definition([], FakeClient())
        }
        registry = ToolRegistry(include_delegate_tasks=False)
        registry_names = set(registry.tool_names([]))

        assert expected in names and absent not in names
        assert expected in registry_names and absent not in registry_names
        assert expected in registry.handlers()
        assert absent not in registry.handlers()


def test_view_image_tool_surface_respects_disabled_extra_tools(monkeypatch):
    import main as main_module

    class FakeClient:
        def format_tools(self, tools):
            return tools

    model = ModelConfig(
        "https://example.com",
        "key",
        "model",
        message_format="openai_responses",
    )
    monkeypatch.setattr("system.models.get_current_model_config", lambda: model)
    monkeypatch.setattr(main_module, "is_understand_image_enabled", lambda: False)
    monkeypatch.setattr("system.tool_registry.is_understand_image_enabled", lambda: False)

    names = {
        (tool.get("function") or {}).get("name", tool.get("name"))
        for tool in main_module._get_all_tools_definition([], FakeClient())
    }
    registry = ToolRegistry(include_delegate_tasks=False)

    assert "ViewImage" not in names
    assert "UnderstandImage" not in names
    assert "ViewImage" not in registry.tool_names([])


@pytest.mark.anyio
async def test_view_image_applies_anthropic_image_count_limit(tmp_path):
    conversation_root = tmp_path / "conversation"
    with (
        patch.object(view_image, "is_understand_image_enabled", return_value=True),
        patch.object(view_image, "get_current_message_format", return_value="anthropic"),
    ):
        output = await view_image_handler(
            [f"{index}.png" for index in range(101)],
            conversation_root=conversation_root,
        )

    assert output == "Error: image_url supports at most 100 images"


@pytest.mark.parametrize(("message_format", "formatter", "expected", "absent"), [
    ("openai_chat", format_openai_tools, "UnderstandImage", "ViewImage"),
    ("openai_responses", format_openai_responses_tools, "ViewImage", "UnderstandImage"),
    ("anthropic", format_anthropic_tools, "ViewImage", "UnderstandImage"),
])
def test_protocol_formatters_filter_image_tools(
    monkeypatch,
    message_format,
    formatter,
    expected,
    absent,
):
    tools = [*UNDERSTAND_IMAGE_TOOLS, *VIEW_IMAGE_TOOLS]

    monkeypatch.setattr("utils.llm_client.is_understand_image_enabled", lambda: True)
    names = {
        tool.get("name") or (tool.get("function") or {}).get("name")
        for tool in formatter(tools)
    }
    assert expected in names
    assert absent not in names

    monkeypatch.setattr("utils.llm_client.is_understand_image_enabled", lambda: False)
    names = {
        tool.get("name") or (tool.get("function") or {}).get("name")
        for tool in formatter(tools)
    }
    assert "UnderstandImage" not in names
    assert "ViewImage" not in names


def _native_image_history(tmp_path):
    image_block = store_image_bytes_attachment(
        tmp_path,
        MIN_PNG,
        "shot.png",
        "image/png",
    )
    history = [
        {"role": "user", "content": "look"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "ViewImage", "arguments": '{"image_url":"shot.png"}'},
            }],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "ViewImage",
            "content": [
                {"type": "text", "text": "Loaded 1 image(s) for native inspection: shot.png"},
                image_block,
            ],
        },
    ]
    return history, image_block


def test_normalize_tool_messages_preserves_native_image_blocks(tmp_path):
    history, image_block = _native_image_history(tmp_path)
    original = copy.deepcopy(history)

    normalized = normalize_tool_messages(history)

    assert normalized[2]["content"] == original[2]["content"]
    assert normalized[2]["content"][1] == image_block
    assert history == original


def test_format_tool_result_keeps_structured_blocks(tmp_path):
    history, _ = _native_image_history(tmp_path)
    output = history[2]["content"]

    result = AsyncBaseLLMClient.format_tool_result(
        None,
        "call_1",
        "ViewImage",
        output,
    )

    assert result["content"] == output
    assert result["content"] is not output


def test_tool_result_images_project_to_all_three_protocols(tmp_path):
    history, image_block = _native_image_history(tmp_path)
    original = copy.deepcopy(history)
    expected_data_uri = (
        "data:image/png;base64," + base64.b64encode(MIN_PNG).decode("ascii")
    )

    chat = sanitize_openai_messages(history, conversation_root=tmp_path)
    assert chat == [{"role": "user", "content": "look"}]

    _, responses = build_openai_responses_request(history, conversation_root=tmp_path)
    TypeAdapter(list[ResponseInputItemParam]).validate_python(responses)
    assert responses[2] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": [
            {
                "type": "input_text",
                "text": "Loaded 1 image(s) for native inspection: shot.png",
            },
            {
                "type": "input_image",
                "image_url": expected_data_uri,
                "detail": "auto",
            },
        ],
    }

    _, anthropic = build_anthropic_request_messages(history, conversation_root=tmp_path)
    assert anthropic == [
        {"role": "user", "content": [{"type": "text", "text": "look"}]},
        {
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": "call_1",
                "name": "ViewImage",
                "input": {"image_url": "shot.png"},
            }],
        },
        {
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {
                        "type": "text",
                        "text": "Loaded 1 image(s) for native inspection: shot.png",
                    },
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.b64encode(MIN_PNG).decode("ascii"),
                        },
                    },
                ],
            }],
        },
    ]
    assert history == original
    assert image_block in history[2]["content"]


def test_chat_projection_places_all_tool_images_after_contiguous_tool_results(tmp_path):
    first_block = store_image_bytes_attachment(tmp_path, MIN_PNG, "a.png", "image/png")
    second_block = store_image_bytes_attachment(
        tmp_path,
        MIN_PNG + b"second",
        "b.png",
        "image/png",
    )
    history = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "OtherImageTool", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "OtherImageTool", "arguments": "{}"}},
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "OtherImageTool",
            "content": [{"type": "text", "text": "one"}, first_block],
        },
        {
            "role": "tool",
            "tool_call_id": "c2",
            "name": "OtherImageTool",
            "content": [{"type": "text", "text": "two"}, second_block],
        },
        {"role": "user", "content": "next"},
    ]

    projected = sanitize_openai_messages(history, conversation_root=tmp_path)

    assert [message["role"] for message in projected] == [
        "assistant",
        "tool",
        "tool",
        "user",
        "user",
    ]
    assert projected[1]["content"] == "one\n[图片：a.png]"
    assert projected[2]["content"] == "two\n[图片：b.png]"
    assert projected[3]["content"][1]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(MIN_PNG).decode("ascii")
    )
    assert projected[3]["content"][3]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(MIN_PNG + b"second").decode("ascii")
    )
    assert projected[4] == {"role": "user", "content": "next"}


def test_structured_tool_result_without_images_keeps_legacy_json_projection():
    content = [{"type": "text", "text": "hello"}]
    message = {"role": "tool", "tool_call_id": "call_1", "name": "Other", "content": content}
    original = copy.deepcopy(message)

    assert normalize_tool_messages([message])[0]["content"] == json.dumps(content)
    assert normalize_tool_messages([message])[0]["content"] != content
    assert message == original


def test_conversation_store_round_trips_tool_result_images(tmp_path):
    store = ConversationStore(tmp_path / "conversations")
    store.create()
    assert store.active_root is not None
    history, image_block = _native_image_history(store.active_root)
    history[1]["tool_calls"][0]["function"]["arguments"] = "{}"

    path = store.save_messages(history)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["artifacts"]["attachments"] == "attachments"
    assert data["messages"][2]["content"][1] == image_block

    loaded = store.load(path)
    assert loaded.messages[2]["content"] == history[2]["content"]
