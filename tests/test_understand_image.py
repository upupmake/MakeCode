import base64
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from system.commands import CommandHandler
from system.models import ModelConfig, ModelManager
from system.tui_modals import ExtraToolsModal
from tools import understand_image
from tools.extra_tools import (
    get_understand_image_model,
    get_understand_image_model_display_text,
    is_understand_image_enabled,
    set_understand_image_config,
)
from tools.understand_image import (
    UnderstandImage,
    UnderstandImageResult,
    load_image_for_understanding,
)
from tools.understand_image import understand_image as understand_image_handler
from utils.llm_client import (
    build_anthropic_request_messages,
    build_openai_responses_request,
    create_image_understanding_llm_client,
    sanitize_openai_messages,
)
from utils.vision import (
    image_media_type_from_bytes,
    resolve_image_attachment,
    store_image_bytes_attachment,
)

MIN_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    b"\x00\x00\x00\x0cIDATx\x9cc```\x00\x00\x00\x04\x00\x01\xf6\x178U"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


class FakeStreamResponse:
    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    async def aiter_bytes(self, chunk_size: int = 64 * 1024):
        yield self.content

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class FakeAsyncClient:
    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code
        self.requested_url = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, cop, tb):
        return False

    def stream(self, method: str, url: str):
        self.requested_url = url
        return FakeStreamResponse(self.content, self.status_code)


class FakeVisionClient:
    def __init__(self, text: str = "a red square"):
        self.text = text
        self.messages = None
        self.closed = False

    async def generate_stream(self, messages, tools=None):
        self.messages = messages
        yield {
            "type": "done",
            "result": SimpleNamespace(text=self.text),
        }


@pytest.fixture
def png_file(tmp_path, monkeypatch):
    path = tmp_path / "sample.png"
    path.write_bytes(MIN_PNG)
    monkeypatch.setattr(understand_image, "safe_path", lambda p, tool_name="": Path(p).resolve())
    return path


def test_image_media_type_from_bytes_detects_png():
    assert image_media_type_from_bytes(MIN_PNG) == "image/png"
    assert image_media_type_from_bytes(b"not-an-image") is None


def test_image_media_type_from_bytes_detects_jpeg_without_eof_marker():
    jpeg_with_eof = b"\xff\xd8\xff" + b"jpeg-body" + b"\xff\xd9"
    jpeg_without_eof = b"\xff\xd8\xff" + b"jpeg-body" + b"\x00\x00"

    assert image_media_type_from_bytes(jpeg_with_eof) == "image/jpeg"
    assert image_media_type_from_bytes(jpeg_without_eof) == "image/jpeg"
    assert image_media_type_from_bytes(b"\xff\xd8") is None


@pytest.mark.anyio
async def test_load_local_image_for_understanding(png_file):
    data, media_type = await load_image_for_understanding(str(png_file))

    assert data == MIN_PNG
    assert media_type == "image/png"


@pytest.mark.anyio
async def test_load_remote_image_for_understanding():
    client = FakeAsyncClient(MIN_PNG)
    with patch.object(understand_image.httpx, "AsyncClient", return_value=client):
        data, media_type = await load_image_for_understanding("https://example.com/photo.png")

    assert data == MIN_PNG
    assert media_type == "image/png"
    assert client.requested_url == "https://example.com/photo.png"


@pytest.mark.anyio
async def test_load_rejects_non_image_bytes(tmp_path, monkeypatch):
    notes = tmp_path / "notes.txt"
    notes.write_text("hello", encoding="utf-8")
    monkeypatch.setattr(understand_image, "safe_path", lambda p, tool_name="": Path(p).resolve())

    with pytest.raises(ValueError, match="Unsupported image type"):
        await load_image_for_understanding(str(notes))


@pytest.mark.anyio
async def test_load_local_jpg_without_eof_marker(tmp_path, monkeypatch):
    jpeg = b"\xff\xd8\xff" + b"jpeg-body" + b"\x00\x00"
    path = tmp_path / "photo.jpg"
    path.write_bytes(jpeg)
    monkeypatch.setattr(understand_image, "safe_path", lambda p, tool_name="": Path(p).resolve())

    data, media_type = await load_image_for_understanding(str(path))

    assert data == jpeg
    assert media_type == "image/jpeg"


@pytest.mark.anyio
async def test_understand_image_rejects_unsupported_url_scheme():
    with pytest.raises(
        ValueError,
        match=r"image_url must be a local path or an http\(s\) URL",
    ):
        await load_image_for_understanding("ftp://example.com/photo.png")


@pytest.mark.anyio
async def test_understand_image_uses_understand_image_tool_name_for_safe_path(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "sample.png"
    path.write_bytes(MIN_PNG)
    seen_tool_names = []

    def record_safe_path(value, tool_name=""):
        seen_tool_names.append(tool_name)
        return Path(value).resolve()

    monkeypatch.setattr(understand_image, "safe_path", record_safe_path)
    client = FakeVisionClient("ok")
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
        output = await understand_image_handler("What is this?", str(path))

    assert output == "ok"
    assert seen_tool_names == ["UnderstandImage"]


def test_inline_image_blocks_convert_for_openai_and_anthropic():
    second = MIN_PNG + b"second"
    message = {
        "role": "user",
        "content": [
            {
                "type": "image",
                "media_type": "image/png",
                "data": MIN_PNG,
            },
            {
                "type": "image",
                "media_type": "image/png",
                "data": second,
            },
            {"type": "text", "text": "describe this"},
        ],
    }

    openai = sanitize_openai_messages([message])
    _, anthropic = build_anthropic_request_messages([message])
    _, responses = build_openai_responses_request([message])

    assert openai[0]["content"][0]["type"] == "image_url"
    assert openai[0]["content"][0]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(MIN_PNG).decode("ascii")
    )
    assert openai[0]["content"][1]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(second).decode("ascii")
    )
    assert openai[0]["content"][2] == {"type": "text", "text": "describe this"}
    assert anthropic[0]["content"][0] == {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(MIN_PNG).decode("ascii"),
        },
    }
    assert anthropic[0]["content"][1] == {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(second).decode("ascii"),
        },
    }
    assert responses[0]["content"][0] == {
        "type": "input_image",
        "image_url": "data:image/png;base64," + base64.b64encode(MIN_PNG).decode("ascii"),
        "detail": "auto",
    }
    assert responses[0]["content"][1] == {
        "type": "input_image",
        "image_url": "data:image/png;base64," + base64.b64encode(second).decode("ascii"),
        "detail": "auto",
    }
    assert message["content"][0]["data"] == MIN_PNG
    assert message["content"][1]["data"] == second


def test_understand_image_accepts_single_or_bounded_image_list():
    single = UnderstandImage.model_validate({"prompt": "describe", "image_url": "one.png"})
    multiple = UnderstandImage.model_validate({
        "prompt": "compare",
        "image_url": ["one.png", "two.png"],
    })

    assert single.image_url == "one.png"
    assert multiple.image_url == ["one.png", "two.png"]

    with pytest.raises(ValueError, match="at least 1"):
        UnderstandImage.model_validate({"prompt": "describe", "image_url": []})
    from utils.vision import MAX_PROTOCOL_IMAGE_COUNT

    with pytest.raises(ValueError, match=f"at most {MAX_PROTOCOL_IMAGE_COUNT}"):
        UnderstandImage.model_validate({
            "prompt": "describe",
            "image_url": [
                f"{index}.png" for index in range(MAX_PROTOCOL_IMAGE_COUNT + 1)
            ],
        })
    with pytest.raises(ValueError, match=r"Image 2.*must not be empty"):
        UnderstandImage.model_validate({
            "prompt": "describe",
            "image_url": ["one.png", "   "],
        })


@pytest.mark.anyio
async def test_understand_image_uses_dedicated_client_and_returns_text(png_file):
    client = FakeVisionClient("a tiny png")
    with (
        patch.object(understand_image, "is_understand_image_enabled", return_value=True),
        patch.object(understand_image, "create_image_understanding_llm_client", return_value=client),
        patch.object(understand_image, "close_async_llm_client", return_value=None) as close_client,
        patch.object(understand_image, "post_tui"),
    ):
        output = await understand_image_handler("What is this?", str(png_file))

    assert output == "a tiny png"
    assert client.messages[1]["content"][0] == {
        "type": "image",
        "media_type": "image/png",
        "data": MIN_PNG,
    }
    assert client.messages[1]["content"][1]["text"] == "What is this?"
    close_client.assert_awaited_once()


@pytest.mark.anyio
async def test_understand_image_accepts_image_list_in_one_request(png_file):
    second_data = MIN_PNG + b"second-image"
    second_path = png_file.with_name("second.png")
    second_path.write_bytes(second_data)
    client = FakeVisionClient("two images")
    with (
        patch.object(understand_image, "is_understand_image_enabled", return_value=True),
        patch.object(understand_image, "create_image_understanding_llm_client", return_value=client),
        patch.object(understand_image, "close_async_llm_client", return_value=None) as close_client,
        patch.object(understand_image, "post_tui"),
    ):
        output = await understand_image_handler(
            "Compare these images.",
            [str(png_file), str(second_path)],
        )

    assert output == "two images"
    assert client.messages[1]["content"][:2] == [
        {"type": "image", "media_type": "image/png", "data": MIN_PNG},
        {"type": "image", "media_type": "image/png", "data": second_data},
    ]
    assert client.messages[1]["content"][2] == {
        "type": "text",
        "text": "Compare these images.",
    }
    close_client.assert_awaited_once()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("missing", "Image file not found"),
        ("non-image", "Unsupported image type"),
        ("empty", "Image data is empty"),
    ],
)
async def test_understand_image_reports_failing_image_and_path(png_file, failure, reason):
    second_path = png_file.with_name(f"{failure}.jpg")
    if failure == "non-image":
        second_path.write_text("not an image", encoding="utf-8")
    elif failure == "empty":
        second_path.write_bytes(b"")
    with (
        patch.object(understand_image, "is_understand_image_enabled", return_value=True),
        patch.object(understand_image, "create_image_understanding_llm_client") as create_client,
    ):
        output = await understand_image_handler(
            "Compare these images.", [str(png_file), str(second_path)]
        )

    assert output.startswith(f"Error: Image 2 ({str(second_path)!r}): {reason}")
    create_client.assert_not_called()


@pytest.mark.anyio
async def test_understand_image_reports_remote_failure_and_url(png_file):
    url = "https://example.com/missing.png"
    client = FakeAsyncClient(MIN_PNG, status_code=404)
    with (
        patch.object(understand_image, "is_understand_image_enabled", return_value=True),
        patch.object(understand_image.httpx, "AsyncClient", return_value=client),
        patch.object(understand_image, "create_image_understanding_llm_client") as create_client,
        patch.object(understand_image, "log_error_traceback"),
    ):
        output = await understand_image_handler(
            "Compare these images.", [str(png_file), url]
        )

    assert output == f"Error: Image 2 ({url!r}): HTTP 404"
    create_client.assert_not_called()


@pytest.mark.anyio
async def test_understand_image_allows_images_exceeding_10mb_in_total(png_file):
    image_data = MIN_PNG + b"\x00" * (6 * 1024 * 1024 - len(MIN_PNG))
    png_file.write_bytes(image_data)
    second_path = png_file.with_name("second.png")
    second_path.write_bytes(image_data)
    client = FakeVisionClient("two images")
    with (
        patch.object(understand_image, "is_understand_image_enabled", return_value=True),
        patch.object(understand_image, "create_image_understanding_llm_client", return_value=client),
        patch.object(understand_image, "close_async_llm_client", return_value=None) as close_client,
        patch.object(understand_image, "post_tui"),
    ):
        output = await understand_image_handler(
            "Compare these images.", [str(png_file), str(second_path)]
        )

    assert output == "two images"
    assert [len(block["data"]) for block in client.messages[1]["content"][:2]] == [
        6 * 1024 * 1024, 6 * 1024 * 1024,
    ]
    close_client.assert_awaited_once()


@pytest.mark.anyio
async def test_understand_image_rejects_oversized_individual_image(png_file):
    second_path = png_file.with_name("oversized.png")
    second_path.write_bytes(MIN_PNG + b"\x00\x00")
    with (
        patch.object(understand_image, "is_understand_image_enabled", return_value=True),
        patch.object(
            understand_image,
            "_image_understanding_limits",
            return_value=(100, len(MIN_PNG) + 1, 128 * 1024 * 1024),
        ),
        patch.object(understand_image, "create_image_understanding_llm_client") as create_client,
    ):
        output = await understand_image_handler(
            "Compare these images.", [str(png_file), str(second_path)]
        )

    assert output == f"Error: Image 2 ({str(second_path)!r}): Image exceeds {len(MIN_PNG) + 1} bytes"
    create_client.assert_not_called()


@pytest.mark.anyio
async def test_understand_image_returns_error_when_disabled(png_file):
    with patch.object(understand_image, "is_understand_image_enabled", return_value=False):
        output = await understand_image_handler("What is this?", "sample.png")

    assert "disabled" in output


@pytest.mark.anyio
async def test_understand_image_returns_error_when_no_model_configured(png_file):
    with (
        patch.object(understand_image, "is_understand_image_enabled", return_value=True),
        patch.object(understand_image, "create_image_understanding_llm_client", return_value=None),
    ):
        output = await understand_image_handler("What is this?", str(png_file))

    assert output.startswith("Error: No model configured")


def test_image_understanding_tools_are_hidden_when_disabled():
    import main as main_module

    with (
        patch.object(main_module, "is_understand_image_enabled", return_value=False),
        patch.object(main_module, "format_tools_for_current_model", side_effect=lambda tools: tools),
        patch.object(main_module.GLOBAL_MCP_MANAGER, "get_tools", return_value=[]),
    ):
        names = [
            (tool.get("function") or {}).get("name", tool.get("name"))
            for tool in main_module._get_all_tools_definition()
        ]
    assert "UnderstandImage" not in names

    with (
        patch.object(main_module, "is_understand_image_enabled", return_value=True),
        patch.object(main_module, "get_current_message_format", return_value="openai_chat"),
        patch.object(main_module, "format_tools_for_current_model", side_effect=lambda tools: tools),
        patch.object(main_module.GLOBAL_MCP_MANAGER, "get_tools", return_value=[]),
        patch.object(main_module, "is_plan_mode", return_value=True),
    ):
        names = [
            (tool.get("function") or {}).get("name", tool.get("name"))
            for tool in main_module._get_all_tools_definition()
        ]
        plan_names = [
            (tool.get("function") or {}).get("name", tool.get("name"))
            for tool in main_module.get_current_tools_definition()
        ]
    assert "UnderstandImage" in names
    assert "UnderstandImage" in plan_names
    from utils.plan_mode import PLAN_MODE_BLOCKLIST
    assert "UnderstandImage" not in PLAN_MODE_BLOCKLIST


def test_create_image_understanding_llm_client_uses_configured_model_and_falls_back():
    vision_model = ModelConfig("https://example.com", "key", "vision-model")
    current_model = ModelConfig("https://example.com", "key", "current-model")

    mock_manager = Mock()
    mock_manager.get_current_model.return_value = current_model
    with (
        patch("utils.llm_client.get_understand_image_model", return_value=vision_model),
        patch("utils.llm_client.get_model_manager", return_value=mock_manager),
    ):
        client = create_image_understanding_llm_client()
    assert client.model == "vision-model"

    mock_manager2 = Mock()
    mock_manager2.get_current_model.return_value = current_model
    with (
        patch("utils.llm_client.get_understand_image_model", return_value=None),
        patch("utils.llm_client.get_model_manager", return_value=mock_manager2),
    ):
        fallback_client = create_image_understanding_llm_client()
    assert fallback_client.model == "current-model"

    mock_manager3 = Mock()
    mock_manager3.get_current_model.return_value = None
    with (
        patch("utils.llm_client.get_understand_image_model", return_value=None),
        patch("utils.llm_client.get_model_manager", return_value=mock_manager3),
    ):
        assert create_image_understanding_llm_client() is None


def test_extra_tools_persists_understand_image_config(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.extra_tools.extra_tools_config_file", lambda: tmp_path / "extra_tools.json")
    monkeypatch.setattr("tools.extra_tools.paths.install_makecode_dir", lambda: tmp_path)
    manager = ModelManager(tmp_path)
    models = manager.add_model("https://example.com", "key", ["main", "vision"])
    vision_key = models[1].key

    with patch("tools.extra_tools.get_model_manager", return_value=manager):
        assert is_understand_image_enabled() is True
        assert set_understand_image_config(False, vision_key)
        assert is_understand_image_enabled() is False
        assert set_understand_image_config(True, vision_key)
        assert is_understand_image_enabled() is True
        assert get_understand_image_model().key == vision_key
        assert get_understand_image_model_display_text() == models[1].get_display_text()

    saved = json.loads((tmp_path / "extra_tools.json").read_text(encoding="utf-8"))
    assert saved["ImageInput"]["enabled"] is True
    assert saved["ImageInput"]["model"]["model_id"] == "vision"
    assert "image_understanding" not in json.loads((tmp_path / "model_config.json").read_text(encoding="utf-8"))

    with patch("tools.extra_tools.get_model_manager", return_value=manager):
        assert manager.delete_model_by_key(vision_key)
        assert get_understand_image_model() is None
        assert get_understand_image_model_display_text() == "同主模型"
        assert is_understand_image_enabled() is True


@pytest.mark.parametrize("enabled", [True, False])
def test_extra_tools_migrates_legacy_model_config(tmp_path, monkeypatch, enabled):
    monkeypatch.setattr("tools.extra_tools.extra_tools_config_file", lambda: tmp_path / "extra_tools.json")
    monkeypatch.setattr("tools.extra_tools.paths.install_makecode_dir", lambda: tmp_path)
    (tmp_path / "model_config.json").write_text(json.dumps({
        "version": 2,
        "last_selected": None,
        "memory_recall_model": None,
        "image_understanding": {
            "enabled": enabled,
            "model": {
                "base_url": "https://example.com",
                "api_key": "key",
                "model_id": "vision",
                "message_format": "openai_chat",
            },
        },
        "models": [],
    }), encoding="utf-8")

    assert is_understand_image_enabled() is enabled
    saved = json.loads((tmp_path / "extra_tools.json").read_text(encoding="utf-8"))
    assert saved["ImageInput"]["enabled"] is enabled
    assert saved["ImageInput"]["model"]["model_id"] == "vision"
    model_config = json.loads((tmp_path / "model_config.json").read_text(encoding="utf-8"))
    assert "image_understanding" not in model_config


def test_extra_tools_keeps_legacy_config_if_migration_save_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.extra_tools.extra_tools_config_file", lambda: tmp_path / "extra_tools.json")
    monkeypatch.setattr("tools.extra_tools.paths.install_makecode_dir", lambda: tmp_path)
    (tmp_path / "model_config.json").write_text(json.dumps({
        "version": 2,
        "image_understanding": {"enabled": True, "model": None},
        "models": [],
    }), encoding="utf-8")
    monkeypatch.setattr("tools.extra_tools._save_raw", lambda payload: False)

    assert is_understand_image_enabled() is True
    assert not (tmp_path / "extra_tools.json").exists()
    model_config = json.loads((tmp_path / "model_config.json").read_text(encoding="utf-8"))
    assert model_config["image_understanding"]["enabled"] is True


def test_extra_tools_command_saves_after_choosing_model(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.extra_tools.extra_tools_config_file", lambda: tmp_path / "extra_tools.json")
    monkeypatch.setattr("tools.extra_tools.paths.install_makecode_dir", lambda: tmp_path)
    manager = ModelManager(tmp_path)
    models = manager.add_model("https://example.com", "key", ["main", "vision"])
    handler = CommandHandler(
        Mock(),
        mcp_manager=None,
        skill_loader=None,
        get_system_prompt_fn=lambda: "",
        conversation_store=Mock(active_path=None),
        auto_compact_fn=lambda *args, **kwargs: None,
    )
    config_calls = []

    def fake_config_tui(values):
        config_calls.append(dict(values))
        if len(config_calls) == 1:
            return {"enabled": True, "model_key": None, "model_display": "同主模型", "__action": "choose_model"}
        if values.get("__action") == "choose_model":
            raise AssertionError("stale __action leaked into the next config panel")
        return "<closed>"

    vision_index = next(index for index, model in enumerate(manager.models) if model.model_id == "vision")
    with (
        patch("system.commands.get_model_manager", return_value=manager),
        patch("system.commands.manage_extra_tools_tui", side_effect=fake_config_tui),
        patch("system.commands.choose_image_understanding_model_tui", return_value=f"select:{vision_index + 1}"),
        patch("system.commands.refresh_status"),
        patch("tools.extra_tools.get_model_manager", return_value=manager),
    ):
        handler.handle_extra_tools("/extra-tools")

    assert len(config_calls) == 2
    with patch("tools.extra_tools.get_model_manager", return_value=manager):
        assert is_understand_image_enabled() is True
        assert get_understand_image_model().key == models[1].key


def test_extra_tools_config_rolls_back_when_save_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.extra_tools.extra_tools_config_file", lambda: tmp_path / "extra_tools.json")
    monkeypatch.setattr("tools.extra_tools.paths.install_makecode_dir", lambda: tmp_path)
    (tmp_path / "extra_tools.json").write_text(json.dumps({
        "UnderstandImage": {"enabled": False, "model": None},
    }), encoding="utf-8")
    manager = ModelManager(tmp_path)
    models = manager.add_model("https://example.com", "key", ["main", "vision"])
    with (
        patch("tools.extra_tools.get_model_manager", return_value=manager),
        patch("tools.extra_tools._save_raw", return_value=False),
    ):
        assert set_understand_image_config(True, models[1].key) is False
        assert is_understand_image_enabled() is False
        assert get_understand_image_model() is None


@pytest.mark.parametrize(("config", "enabled"), [
    (None, True),
    ({}, True),
    ({"UnderstandImage": {"model": None}}, True),
    ({"UnderstandImage": {"enabled": False, "model": None}}, False),
    ({"ImageInput": {"model": None}}, True),
    ({"ImageInput": {"enabled": False, "model": None}}, False),
    ({"ImageInput": {"enabled": True}, "UnderstandImage": {"enabled": False}}, True),
])
def test_understand_image_default_and_explicit_disable_in_tool_sets(tmp_path, monkeypatch, config, enabled):
    import main as main_module
    from system.tool_registry import ToolRegistry

    monkeypatch.setattr("tools.extra_tools.paths.install_makecode_dir", lambda: tmp_path)
    if config is not None:
        (tmp_path / "extra_tools.json").write_text(json.dumps(config), encoding="utf-8")

    assert is_understand_image_enabled() is enabled
    with (
        patch.object(main_module, "get_current_message_format", return_value="openai_chat"),
        patch("system.tool_registry.get_current_message_format", return_value="openai_chat"),
    ):
        assert bool(main_module._image_understanding_tools()) is enabled
        registry = ToolRegistry(include_delegate_tasks=False)
        assert ("UnderstandImage" in registry.tool_names([])) is enabled
        assert ("UnderstandImage" in registry.handlers()) is enabled


@pytest.mark.anyio
async def test_extra_tools_toggle_enables_immediately(tmp_path, monkeypatch):
    from textual.app import App, ComposeResult
    from textual.widgets import Button, Label

    monkeypatch.setattr("tools.extra_tools.extra_tools_config_file", lambda: tmp_path / "extra_tools.json")
    monkeypatch.setattr("tools.extra_tools.paths.install_makecode_dir", lambda: tmp_path)

    class Host(App):
        def __init__(self, modal):
            super().__init__()
            self._modal = modal
            self.result = None

        def compose(self) -> ComposeResult:
            yield Label("host")

        def on_mount(self) -> None:
            self.push_screen(self._modal, lambda value: setattr(self, "result", value))

    modal = ExtraToolsModal({
        "enabled": False,
        "model_key": None,
        "model_display": "同主模型",
    })
    app = Host(modal)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal.query_one("#extra-tools-understand-image").collapsed = False
        await pilot.pause()
        modal.query_one("#extra-tools-toggle", Button).press()
        await pilot.pause()

    assert is_understand_image_enabled() is True
    saved = json.loads((tmp_path / "extra_tools.json").read_text(encoding="utf-8"))
    assert saved["ImageInput"]["enabled"] is True
    assert modal._values["enabled"] is True


@pytest.mark.anyio
async def test_extra_tools_understand_image_shows_vision_model_hint():
    from textual.app import App, ComposeResult
    from textual.widgets import Label

    class Host(App):
        def __init__(self, modal):
            super().__init__()
            self._modal = modal

        def compose(self) -> ComposeResult:
            yield Label("host")

        def on_mount(self) -> None:
            self.push_screen(self._modal)

    modal = ExtraToolsModal({
        "enabled": False,
        "model_key": None,
        "model_display": "同主模型",
    })
    app = Host(modal)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal.query_one("#extra-tools-understand-image").collapsed = False
        await pilot.pause()
        hint = modal.query_one("#extra-tools-understand-image-hint", Label)
        assert str(hint.render()) == "需指定支持图片输入模型"


@pytest.mark.anyio
async def test_extra_tools_enter_on_choose_model_opens_picker():
    from textual.app import App, ComposeResult
    from textual.widgets import Button, Label

    class Host(App):
        def __init__(self, modal):
            super().__init__()
            self._modal = modal
            self.result = None

        def compose(self) -> ComposeResult:
            yield Label("host")

        def on_mount(self) -> None:
            self.push_screen(self._modal, lambda value: setattr(self, "result", value))

    modal = ExtraToolsModal({
        "enabled": False,
        "model_key": None,
        "model_display": "同主模型",
    })
    app = Host(modal)
    async with app.run_test() as pilot:
        await pilot.pause()
        modal.query_one("#extra-tools-understand-image").collapsed = False
        await pilot.pause()
        modal.query_one("#extra-tools-choose-model", Button).focus()
        await pilot.press("enter")
        await pilot.pause()

    assert isinstance(app.result, dict)
    assert app.result.get("__action") == "choose_model"
    assert app.result.get("enabled") is False


def test_understand_image_history_projects_to_user_and_assistant_for_other_protocols(
    tmp_path,
):
    image_block = store_image_bytes_attachment(
        tmp_path,
        MIN_PNG,
        "red.png",
        "image/png",
    )
    history = [
        {"role": "user", "content": "看看这张图"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_u",
                    "type": "function",
                    "function": {
                        "name": "UnderstandImage",
                        "arguments": json.dumps({
                            "prompt": "主色是什么？",
                            "image_url": "/workspace/red.png",
                        }, ensure_ascii=False),
                    },
                }
            ],
            "content_blocks": [
                {
                    "type": "tool_call",
                    "id": "call_u",
                    "name": "UnderstandImage",
                    "arguments": json.dumps({
                        "prompt": "主色是什么？",
                        "image_url": "/workspace/red.png",
                    }, ensure_ascii=False),
                }
            ],
            "message_metadata": {
                "source_format": "openai_chat",
                "source_model": "test-model",
            },
        },
        {
            "role": "tool",
            "tool_call_id": "call_u",
            "name": "UnderstandImage",
            "content": "红色",
            "message_metadata": {
                "understand_image_blocks": [image_block],
            },
        },
        {
            "role": "assistant",
            "content": "图片主要是红色。",
            "message_metadata": {
                "source_format": "openai_chat",
                "source_model": "test-model",
            },
        },
        {"role": "user", "content": "继续"},
    ]
    original = copy.deepcopy(history)

    chat = sanitize_openai_messages(history, tmp_path)
    assert chat[1]["tool_calls"][0]["function"]["name"] == "UnderstandImage"
    assert chat[2]["role"] == "tool"
    assert chat[2]["content"] == "红色"

    _, responses = build_openai_responses_request(history, tmp_path)
    assert {
        "type": "function_call",
        "call_id": "call_u",
        "name": "ViewImage",
        "arguments": '{"image_url":"/workspace/red.png"}',
    } in responses
    output = next(
        item
        for item in responses
        if item.get("type") == "function_call_output"
        and item.get("call_id") == "call_u"
    )["output"]
    assert [block["type"] for block in output] == ["input_image"]
    assert output[0]["image_url"].startswith("data:image/png;base64,")

    _, anthropic = build_anthropic_request_messages(history, tmp_path)
    tool_use = next(
        block
        for message in anthropic
        if message.get("role") == "assistant"
        and isinstance(message.get("content"), list)
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "tool_use"
    )
    assert tool_use == {
        "type": "tool_use",
        "id": "call_u",
        "name": "ViewImage",
        "input": {"image_url": "/workspace/red.png"},
    }
    tool_result = next(
        block
        for message in anthropic
        if message.get("role") == "user"
        and isinstance(message.get("content"), list)
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    )
    assert tool_result["tool_use_id"] == "call_u"
    assert [block["type"] for block in tool_result["content"]] == ["image"]
    assert tool_result["content"][0]["source"]["media_type"] == "image/png"
    assert history == original


@pytest.mark.anyio
async def test_understand_image_persists_input_images_for_conversion(
    tmp_path,
    png_file,
):
    conversation_root = tmp_path / "conversation"
    client = FakeVisionClient("红色")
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
            "What is this?",
            str(png_file),
            conversation_root=conversation_root,
        )

    assert output == "红色"
    assert isinstance(output, UnderstandImageResult)
    assert len(output.image_blocks) == 1
    block = output.image_blocks[0]
    assert block["type"] == "image"
    record, data = resolve_image_attachment(conversation_root, block)
    assert record["media_type"] == "image/png"
    assert data == MIN_PNG


def test_conversation_store_accepts_understand_image_metadata(tmp_path):
    from utils.conversations import ConversationStore

    store = ConversationStore(tmp_path / "conversations")
    store.create()
    root = store.active_root
    assert root is not None
    block = store_image_bytes_attachment(root, MIN_PNG, "red.png", "image/png")
    store.save_messages([
        {
            "role": "tool",
            "tool_call_id": "call_u",
            "name": "UnderstandImage",
            "content": "红色",
            "message_metadata": {
                "understand_image_blocks": [block],
            },
        }
    ])

    snapshot = store.load(store.active_path)
    assert snapshot.messages[0]["message_metadata"]["understand_image_blocks"] == [
        block
    ]
