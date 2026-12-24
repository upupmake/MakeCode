import asyncio
import os
import time
from io import StringIO
from types import SimpleNamespace

import pytest
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text

import system.simple_input as simple_input
import system.stream_render as stream_render
import system.tui_app as tui_app
from system import simple_management, simple_prompt, simple_terminal
from system.models import ModelManager
from system.simple_render import SimpleRenderer
from system.stream_render import StreamRenderer
from system.tool_progress import ToolProgressText
from system.tui_types import TuiEvent, TuiRegion


def _make_renderer() -> tuple[SimpleRenderer, StringIO]:
    output = StringIO()
    console = Console(
        file=output,
        force_terminal=False,
        color_system=None,
        width=100,
    )
    return SimpleRenderer(console=console), output


def _feed_inputs(monkeypatch, values: list[str]) -> None:
    iterator = iter(values)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(iterator))


def test_simple_flag_sets_global_mode_and_keeps_load_request():
    from system import cli as cli_module

    assert cli_module.run_external_cli(["--simple"]) is None
    assert cli_module.SIMPLE_MODE is True

    assert (
        cli_module.run_external_cli(
            ["--simple", "--load", "conv_0123456789abcdef0123456789abcdef"]
        )
        is None
    )
    assert cli_module.SIMPLE_MODE is True
    assert cli_module.STARTUP_LOAD_REQUESTED is True
    assert cli_module.STARTUP_LOAD_ID == "conv_0123456789abcdef0123456789abcdef"

    assert cli_module.run_external_cli([]) is None
    assert cli_module.SIMPLE_MODE is False


def test_renderer_prints_blocks_in_order_and_skips_stream_tail():
    renderer, output = _make_renderer()

    renderer.handle(TuiEvent(TuiRegion.CONTENT, "first block"))
    renderer.handle(TuiEvent(TuiRegion.CONTENT, Text("unfinished tail"), tail=True))
    renderer.handle(
        TuiEvent(
            TuiRegion.REASONING,
            None,
            collapsible_title="Reasoning",
            collapsible_open=True,
        )
    )
    renderer.handle(TuiEvent(TuiRegion.REASONING, "thinking block"))

    rendered = output.getvalue()
    assert rendered.index("first block") < rendered.index("Reasoning")
    assert rendered.index("Reasoning") < rendered.index("thinking block")
    assert "unfinished tail" not in rendered


def test_renderer_streams_tool_progress_tail_deltas():
    renderer, output = _make_renderer()

    renderer.handle(
        TuiEvent(
            TuiRegion.CONTENT,
            ToolProgressText("chunk-1\n", delta="chunk-1\n"),
            tail=True,
        )
    )
    renderer.handle(
        TuiEvent(
            TuiRegion.CONTENT,
            ToolProgressText("chunk-1\nchunk-2", delta="chunk-2"),
            tail=True,
        )
    )
    renderer.handle(TuiEvent(TuiRegion.CONTENT, "", tail=True))
    renderer.handle(TuiEvent(TuiRegion.CONTENT, "after tool"))

    rendered = output.getvalue()
    assert rendered.index("chunk-1") < rendered.index("chunk-2")
    assert rendered.index("chunk-2") < rendered.index("after tool")
    assert "\x1b" not in rendered


def test_renderer_skips_tool_progress_tail_while_foreground_input_active():
    renderer, output = _make_renderer()

    renderer._foreground_input_active = True
    renderer.handle(
        TuiEvent(
            TuiRegion.CONTENT,
            ToolProgressText("chunk", delta="chunk"),
            tail=True,
        )
    )

    assert output.getvalue() == ""


def test_prompt_hitl_prints_full_details_before_short_menu(monkeypatch):
    renderer, output = _make_renderer()
    captured = {}

    def fake_choose_impl(title, options, **kwargs):
        captured["title"] = title
        captured["options"] = list(options)
        return options[1]

    monkeypatch.setattr(renderer, "_choose_impl", fake_choose_impl)
    details = (
        "nohup python -m pytest --collect-only -q "
        "> /tmp/mc_collect.log 2>&1 & echo \"PID: $!\" "
        + "very-long-argument " * 40
        + "\x1b[97;;116:101:120:116:117:97:108u"
    )

    result = renderer.prompt_hitl(
        "⚠️ 敏感操作已拦截",
        ["允许本次", "允许本会话", "拒绝并反馈原因"],
        summary="🤖 Agent: #0 - Orchestrator\n🛠️ Action: cmd:nohup",
        details=details,
    )

    rendered = output.getvalue()
    normalized = " ".join(rendered.split())
    assert result == "允许本会话"
    assert "执行内容" in rendered
    assert "Agent: #0 - Orchestrator" in rendered
    assert "nohup python -m pytest" in normalized
    assert "\\x1b[97;;116:101:120:116:117:97:108u" in rendered
    assert "\x1b" not in rendered
    assert captured["title"] == "请选择操作"
    assert details not in captured["title"]


def test_renderer_skips_task_pane_refreshes():
    renderer, output = _make_renderer()

    renderer.handle(TuiEvent(TuiRegion.TASK, Text("task pane content"), clear=True))
    renderer.handle(TuiEvent(TuiRegion.TASK, Text("task pane content")))

    assert output.getvalue() == ""


def test_renderer_prints_status_lines_and_skips_completion_duplicates():
    renderer, output = _make_renderer()

    renderer.handle(TuiEvent(TuiRegion.STATUS, "Awakening Orchestrator..."))
    renderer.handle(TuiEvent(TuiRegion.STATUS, "Awakening Orchestrator..."))
    renderer.handle(TuiEvent(TuiRegion.STATUS, "Orchestrator reasoning"))
    renderer.handle(TuiEvent(TuiRegion.STATUS, "Orchestrator completed in 1.23s"))
    renderer.handle(TuiEvent(TuiRegion.STATUS, "Orchestrator cancelled"))

    rendered = output.getvalue()
    assert rendered.count("Awakening Orchestrator...") == 1
    assert "Orchestrator reasoning" in rendered
    assert "completed in" not in rendered
    assert "cancelled" not in rendered


def test_renderer_skips_status_updates_while_foreground_input_is_active():
    renderer, output = _make_renderer()

    renderer._foreground_input_active = True
    renderer.handle(TuiEvent(TuiRegion.STATUS, "⏳ 运行中… 5s"))
    assert output.getvalue() == ""

    renderer._foreground_input_active = False
    renderer.handle(TuiEvent(TuiRegion.STATUS, "⏳ 运行中… 10s"))
    assert "⏳ 运行中… 10s" in output.getvalue()


def test_update_simple_request_elapsed_title_shows_cumulative_seconds(monkeypatch):
    import main as main_module

    captured = []
    monkeypatch.setattr(main_module.cli_module, "SIMPLE_MODE", True)
    monkeypatch.setattr(
        main_module,
        "_update_terminal_title",
        lambda **kwargs: captured.append(kwargs),
    )
    monkeypatch.setattr(
        main_module,
        "_simple_turn_started_at",
        time.perf_counter() - 12.2,
    )

    main_module._update_simple_request_elapsed_title()
    assert len(captured) == 1
    assert captured[0]["running"] is True
    assert captured[0]["elapsed_seconds"] == 12

    captured.clear()
    monkeypatch.setattr(main_module, "_simple_turn_started_at", None)
    main_module._update_simple_request_elapsed_title()
    monkeypatch.setattr(main_module, "_simple_turn_started_at", time.perf_counter() - 12.2)
    monkeypatch.setattr(main_module.cli_module, "SIMPLE_MODE", False)
    main_module._update_simple_request_elapsed_title()

    assert captured == []


def test_simple_turn_summary_reports_duration_tokens_and_context(monkeypatch):
    import main as main_module

    captured = []
    monkeypatch.setattr(
        main_module,
        "post_tui",
        lambda region, payload=None, **kwargs: captured.append((region, payload)),
    )
    monkeypatch.setattr(main_module, "get_current_tools_definition", list)
    monkeypatch.setattr(main_module, "get_context_token_limit", lambda: 1000)
    monkeypatch.setattr(
        main_module,
        "estimate_token_breakdown",
        lambda *args, **kwargs: {"system": 100, "user": 20},
    )
    history = [
        {"role": "system", "content": "s"},
        {
            "role": "assistant",
            "content": "old",
            "usage": {"input_tokens": 999, "output_tokens": 999},
        },
        {
            "role": "assistant",
            "content": "new",
            "usage": {
                "input_tokens": 100,
                "input_tokens_details": {"cached_tokens": 60},
                "output_tokens": 5,
            },
        },
    ]

    main_module._render_simple_turn_summary(history, 2, 12.34)

    assert len(captured) == 1
    region, payload = captured[0]
    assert region == TuiRegion.CONTENT
    assert "✓ 12.3s" in payload
    assert "输入 100" in payload
    assert "缓存 60, 60%" in payload
    assert "输出 5" in payload
    assert "上下文 12.0%" in payload
    assert "120/1.0k" in payload


def test_simple_turn_summary_reports_current_model_protocol_and_domain(monkeypatch):
    import main as main_module
    from system.models import ModelConfig

    captured = []
    monkeypatch.setattr(
        main_module,
        "post_tui",
        lambda region, payload=None, **kwargs: captured.append((region, payload)),
    )
    monkeypatch.setattr(main_module, "get_current_tools_definition", list)
    monkeypatch.setattr(main_module, "get_context_token_limit", lambda: 0)
    monkeypatch.setattr(
        main_module,
        "get_current_model_config",
        lambda: ModelConfig(
            "https://api.oneapi-comate.baidu-int.com/v1",
            "key",
            "deepseek-v4.1-flash-1214",
            message_format="anthropic",
        ),
    )
    history = [{"role": "assistant", "content": "new"}]

    main_module._render_simple_turn_summary(history, 0, 1.0)

    assert len(captured) == 1
    payload = captured[0][1]
    assert "模型 deepseek-v4.1-flash-1214" in payload
    assert "协议 anthropic" in payload
    assert "api.oneapi-comate.baidu-int.com" in payload


def test_choose_returns_numbered_option(monkeypatch):
    renderer, output = _make_renderer()
    monkeypatch.setattr("builtins.input", lambda prompt="": "2")

    assert renderer.choose("Pick one", ["alpha", "beta"]) == "beta"
    assert "Pick one" in output.getvalue()
    assert "1. alpha" in output.getvalue()
    assert "2. beta" in output.getvalue()


def test_choose_supports_custom_input(monkeypatch):
    renderer, _ = _make_renderer()
    monkeypatch.setattr("builtins.input", lambda prompt="": "custom answer")

    assert renderer.choose("Pick one", ["alpha"], allow_custom=True) == "custom answer"


def test_choose_empty_custom_input(monkeypatch):
    renderer, _ = _make_renderer()
    monkeypatch.setattr("builtins.input", lambda prompt="": "")

    assert renderer.choose("Pick one", ["alpha"], allow_custom=True) == "<empty_input>"


def test_post_tui_routes_to_simple_backend(monkeypatch):
    class FakeBackend:
        def __init__(self) -> None:
            self.events: list[TuiEvent] = []

        def handle(self, event: TuiEvent) -> None:
            self.events.append(event)

    fake = FakeBackend()
    monkeypatch.setattr(tui_app, "_SIMPLE_BACKEND", fake)

    tui_app.post_tui(TuiRegion.CONTENT, "hello", tail_after="tail")

    assert len(fake.events) == 1
    assert fake.events[0].region == TuiRegion.CONTENT
    assert fake.events[0].payload == "hello"
    assert fake.events[0].tail_after == "tail"


def test_choose_tui_routes_to_simple_backend(monkeypatch):
    class FakeBackend:
        def choose(self, title, options, *, allow_custom=False, **kwargs):
            return options[0]

    monkeypatch.setattr(tui_app, "_SIMPLE_BACKEND", FakeBackend())

    assert tui_app.choose_tui("Pick", ["first", "second"]) == "first"


def test_prompt_hitl_tui_routes_to_simple_backend(monkeypatch):
    captured = {}
    backend = SimpleNamespace(
        prompt_hitl=lambda *args, **kwargs: captured.update(
            args=args,
            kwargs=kwargs,
        )
        or "允许本会话"
    )
    monkeypatch.setattr(tui_app, "_SIMPLE_BACKEND", backend)

    result = tui_app.prompt_hitl_tui(
        "⚠️ 敏感操作已拦截",
        ["允许本次", "允许本会话", "拒绝并反馈原因"],
        summary="summary",
        details="details",
    )

    assert result == "允许本会话"
    assert captured["args"] == (
        "⚠️ 敏感操作已拦截",
        ["允许本次", "允许本会话", "拒绝并反馈原因"],
    )
    assert captured["kwargs"] == {"summary": "summary", "details": "details"}


def test_enable_simple_mode_creates_backend(monkeypatch):
    from system.output_bus import OUTPUT_BUS
    from utils import hitl

    monkeypatch.setattr(tui_app, "_SIMPLE_BACKEND", None)
    original_sink = OUTPUT_BUS.get_sink()
    hitl.toggle_hitl(enabled=True)

    try:
        tui_app.enable_simple_mode()

        assert isinstance(tui_app._SIMPLE_BACKEND, SimpleRenderer)
        assert not hitl.get_hitl_status()
    finally:
        OUTPUT_BUS.set_sink(original_sink)
        hitl.toggle_hitl(enabled=True)


def test_enable_simple_mode_passes_image_handlers(monkeypatch):
    from system.output_bus import OUTPUT_BUS
    from utils import hitl

    monkeypatch.setattr(tui_app, "_SIMPLE_BACKEND", None)
    original_sink = OUTPUT_BUS.get_sink()
    hitl.toggle_hitl(enabled=True)

    def image_handler() -> str | None:
        return None

    def image_display_handler(
            text: str,
    ) -> tuple[str, list[tuple[str, str]]]:
        return text, []

    def paste_handler(text: str) -> str | None:
        return None

    try:
        tui_app.enable_simple_mode(
            image_handler=image_handler,
            image_display_handler=image_display_handler,
            paste_handler=paste_handler,
        )

        backend = tui_app._SIMPLE_BACKEND
        assert backend._image_handler is image_handler
        assert backend._image_display_handler is image_display_handler
        assert backend._paste_handler is paste_handler
    finally:
        OUTPUT_BUS.set_sink(original_sink)
        hitl.toggle_hitl(enabled=True)


def test_stream_renderer_outputs_completed_blocks_through_simple_backend(monkeypatch):
    renderer, output = _make_renderer()
    monkeypatch.setattr(tui_app, "_SIMPLE_BACKEND", renderer)
    monkeypatch.setattr(stream_render, "is_cancelled", lambda: False)

    async def stream():
        yield {"type": "reasoning", "content": "thinking"}
        yield {"type": "text", "content": "Hello"}
        yield {"type": "text", "content": "\n\nWorld"}
        yield {
            "type": "done",
            "result": SimpleNamespace(
                text="Hello\n\nWorld",
                tool_calls=[],
                assistant_message={},
            ),
        }

    asyncio.run(StreamRenderer().render_async(stream(), agent_name="Test"))

    rendered = output.getvalue()
    assert "thinking" in rendered
    assert "Hello" in rendered
    assert "World" in rendered


def test_choose_supports_search_and_confirmed_delete(monkeypatch):
    renderer, _ = _make_renderer()
    deleted = []
    _feed_inputs(monkeypatch, ["/beta", "1"])

    assert renderer.choose(
        "Pick",
        ["alpha", "beta"],
        search_texts=["alpha item", "beta item"],
    ) == "beta"

    _feed_inputs(monkeypatch, ["d 1", "y", "1"])
    assert renderer.choose(
        "Pick",
        ["alpha", "beta"],
        search_texts=["alpha item", "beta item"],
        delete_handler=deleted.append,
    ) == "beta"
    assert deleted == ["alpha"]


def test_manage_models_selects_model(tmp_path, monkeypatch):
    renderer, _ = _make_renderer()
    manager = ModelManager(tmp_path)
    manager.add_model(
        "https://api.example.com",
        "secret",
        ["model-a"],
    )
    _feed_inputs(monkeypatch, ["1"])

    result = simple_management.manage_models(renderer, manager)

    assert result.startswith("selected:")
    assert "model-a" in result


def test_manage_models_duplicates_model(tmp_path, monkeypatch):
    renderer, _ = _make_renderer()
    manager = ModelManager(tmp_path)
    manager.add_model(
        "https://api.example.com",
        "secret",
        ["model-a"],
    )
    _feed_inputs(
        monkeypatch,
        ["c 1", "", "", "", "model-b", "", "q"],
    )

    result = simple_management.manage_models(renderer, manager)

    assert result == "exit"
    model_ids = [model.model_id for model in manager.models]
    assert "model-a" in model_ids
    assert "model-b" in model_ids


def test_manage_skills_toggles_and_applies(monkeypatch):
    renderer, _ = _make_renderer()

    class FakeSkillLoader:
        def __init__(self):
            self.applied = None

        def get_skill_entries(self):
            return [
                {"name": "alpha", "description": "first", "enabled": True},
                {"name": "beta", "description": "second", "enabled": False},
            ]

        def apply_skill_enabled_states(self, changes):
            self.applied = changes

    loader = FakeSkillLoader()
    _feed_inputs(monkeypatch, ["1", "a"])

    result = simple_management.manage_skills(renderer, loader)

    assert result == {"action": "applied", "enabled": 0, "disabled": 1}
    assert loader.applied == {"alpha": False}


def test_manage_skills_searches_and_applies(monkeypatch):
    renderer, _ = _make_renderer()

    class FakeSkillLoader:
        def __init__(self):
            self.applied = None

        def get_skill_entries(self):
            return [
                {"name": "alpha", "description": "first", "enabled": True},
                {"name": "beta", "description": "second", "enabled": False},
            ]

        def apply_skill_enabled_states(self, changes):
            self.applied = changes

    loader = FakeSkillLoader()
    _feed_inputs(monkeypatch, ["/beta", "1", "a"])

    result = simple_management.manage_skills(renderer, loader)

    assert result == {"action": "applied", "enabled": 1, "disabled": 0}
    assert loader.applied == {"beta": True}


def test_manage_memories_adds_memory(monkeypatch):
    renderer, _ = _make_renderer()

    class FakeMemoryProvider:
        def __init__(self):
            self.memories = []

        def list_long_term_memories(self):
            return list(self.memories)

        def append_long_term_memory(self, **values):
            record = {
                "id": f"mem_{len(self.memories) + 1}",
                "created_at": "2026-01-01 00:00:00",
                "updated_at": "2026-01-01 00:00:00",
                **values,
            }
            self.memories.append(record)
            return record

    provider = FakeMemoryProvider()
    _feed_inputs(monkeypatch, ["a", "category", "insight", "", "reuse", "q"])

    deleted = simple_management.manage_memories(renderer, provider)

    assert deleted == []
    assert provider.memories[0]["category"] == "category"
    assert provider.memories[0]["reuse_condition"] == "reuse"


def test_manage_memory_config_collects_valid_values(monkeypatch):
    renderer, _ = _make_renderer()
    values = {
        "context_length": 200,
        "memory_size": 30,
        "tool_output_compact_threshold": 60,
        "partial_compact_threshold": 85,
        "tool_output_compact_tokens": 2000,
        "partial_compact_min_percent": 40,
        "memory_recall_window_size": 3,
        "memory_pre_recall": True,
        "memory_recall_model_key": None,
        "memory_recall_model_display": "同主模型",
    }
    _feed_inputs(
        monkeypatch,
        ["100", "20", "50", "80", "1000", "30", "2", "n"],
    )

    result = simple_management.manage_memory_config(renderer, values, None)

    assert result["context_length"] == 100
    assert result["tool_output_compact_threshold"] == 50
    assert result["partial_compact_threshold"] == 80
    assert result["tool_output_compact_tokens"] == 1000
    assert result["partial_compact_min_percent"] == 30
    assert result["memory_pre_recall"] is False


def test_manage_layout_saves_ratios(monkeypatch):
    renderer, _ = _make_renderer()
    saved = {}
    monkeypatch.setattr(
        simple_management,
        "load_layout_ratios",
        lambda: {"task": 3, "background": 4, "sub_agent": 2},
    )
    monkeypatch.setattr(
        simple_management,
        "save_layout_ratios",
        lambda ratios: saved.update(ratios),
    )
    _feed_inputs(monkeypatch, ["5", "6", "7"])

    result = simple_management.manage_layout(renderer)

    assert result == {"task": 5, "background": 6, "sub_agent": 7}
    assert saved == result


def test_choose_mcp_switch_toggles_and_confirms(monkeypatch):
    renderer, _ = _make_renderer()

    class FakeMCPManager:
        def list_server_switches(self):
            return [
                {
                    "name": "demo",
                    "disabled": False,
                    "runtime_state": "loaded",
                    "transport": "stdio",
                    "target": "npx demo",
                    "tool_count": 2,
                }
            ]

    _feed_inputs(monkeypatch, ["1", "y"])

    result = simple_management.choose_mcp_switch(
        renderer,
        [
            {
                "name": "demo",
                "disabled": False,
                "runtime_state": "loaded",
            }
        ],
        FakeMCPManager(),
    )

    assert result["action"] == "confirm"
    assert result["disabled_updates"] == {"demo": True}


def test_update_terminal_title_uses_conversation_title(monkeypatch):
    import main

    monkeypatch.setattr(main, "_get_current_conversation_title", lambda: "Demo")
    monkeypatch.setattr(main, "_terminal_title_supported", lambda: True)
    captured = []
    monkeypatch.setattr(main, "set_terminal_title", captured.append)

    main._update_terminal_title()

    assert captured == ["MakeCode · Demo"]


def test_update_terminal_title_marks_running_state(monkeypatch):
    import main

    monkeypatch.setattr(main, "_get_current_conversation_title", lambda: "Demo")
    monkeypatch.setattr(main, "_terminal_title_supported", lambda: True)
    captured = []
    monkeypatch.setattr(main, "set_terminal_title", captured.append)

    main._update_terminal_title(running=True)
    main._update_terminal_title()

    assert captured == ["⏳ MakeCode · Demo", "MakeCode · Demo"]


def test_update_terminal_title_marks_running_state_without_title(monkeypatch):
    import main

    monkeypatch.setattr(main, "_get_current_conversation_title", lambda: None)
    monkeypatch.setattr(main, "_terminal_title_supported", lambda: True)
    captured = []
    monkeypatch.setattr(main, "set_terminal_title", captured.append)

    main._update_terminal_title(running=True)

    assert captured == ["⏳ MakeCode"]


def test_update_terminal_title_includes_elapsed_seconds_when_running(monkeypatch):
    import main

    monkeypatch.setattr(main, "_get_current_conversation_title", lambda: "Demo")
    monkeypatch.setattr(main, "_terminal_title_supported", lambda: True)
    captured = []
    monkeypatch.setattr(main, "set_terminal_title", captured.append)

    main._update_terminal_title(running=True, elapsed_seconds=12)
    main._update_terminal_title(running=True, elapsed_seconds=0)
    main._update_terminal_title()

    assert captured == [
        "⏳ 12s · MakeCode · Demo",
        "⏳ 0s · MakeCode · Demo",
        "MakeCode · Demo",
    ]


def test_reset_terminal_title_clears_title(monkeypatch):
    import main

    monkeypatch.setattr(main, "_terminal_title_supported", lambda: True)
    captured = []
    monkeypatch.setattr(main, "set_terminal_title", captured.append)

    main._reset_terminal_title()

    assert captured == [""]


def test_reset_terminal_title_skips_unsupported_terminal(monkeypatch):
    import main

    monkeypatch.setattr(main, "_terminal_title_supported", lambda: False)
    captured = []
    monkeypatch.setattr(main, "set_terminal_title", captured.append)

    main._reset_terminal_title()

    assert captured == []


def test_interactive_choose_navigates_with_arrow_keys():
    renderer, _ = _make_renderer()
    with create_pipe_input() as pipe:
        pipe.send_text("\x1b[B\x1b[B\x1b[A\r")
        result = renderer._choose_interactive(
            "Pick",
            ["alpha", "beta", "gamma"],
            delete_handler=None,
            preview_handler=None,
            search_texts=None,
            input=pipe,
            output=DummyOutput(),
        )

    assert result == "beta"


def test_interactive_choose_filters_by_search():
    renderer, _ = _make_renderer()
    with create_pipe_input() as pipe:
        pipe.send_text("/be\r\r")
        result = renderer._choose_interactive(
            "Pick",
            ["alpha", "beta", "gamma"],
            delete_handler=None,
            preview_handler=None,
            search_texts=["alpha", "beta", "gamma"],
            input=pipe,
            output=DummyOutput(),
        )

    assert result == "beta"


def test_interactive_choose_deletes_and_confirms():
    renderer, _ = _make_renderer()
    deleted: list[str] = []
    with create_pipe_input() as pipe:
        pipe.send_text("d 1\ry\r\r")
        result = renderer._choose_interactive(
            "Pick",
            ["alpha", "beta"],
            delete_handler=deleted.append,
            preview_handler=None,
            search_texts=["alpha", "beta"],
            input=pipe,
            output=DummyOutput(),
        )

    assert deleted == ["alpha"]
    assert result == "beta"


def test_image_placeholders_serialize_back_to_attachment_markers():
    text = "看看 [图片：a.png] 和 [图片：b.png]"
    entries = [
        ("[图片：a.png]", "[[image:id=aaa]]"),
        ("[图片：b.png]", "[[image:id=bbb]]"),
    ]

    assert simple_input._serialize_input(text, entries) == (
        "看看 [[image:id=aaa]] 和 [[image:id=bbb]]"
    )


def test_deleted_image_placeholder_is_not_serialized():
    text = "只看 [图片：b.png]"
    entries = [
        ("[图片：a.png]", "[[image:id=aaa]]"),
        ("[图片：b.png]", "[[image:id=bbb]]"),
    ]

    assert simple_input._serialize_input(text, entries) == (
        "只看 [[image:id=bbb]]"
    )


def test_image_placeholder_with_bracketed_filename_is_serialized():
    from utils.vision import image_placeholder_text

    placeholder = image_placeholder_text({"filename": "截图[1].png"})

    assert placeholder == "[图片：截图［1］.png]"
    assert simple_input._serialize_input(
        f"看图 {placeholder}",
        [(placeholder, "[[image:id=aaa]]")],
    ) == "看图 [[image:id=aaa]]"


def test_ctrl_v_repeated_images_serialize_in_order():
    markers = iter(["[[image:id=aaa]]", "[[image:id=bbb]]"])

    def image_handler():
        return next(markers)

    def image_display_handler(marker: str):
        placeholder = "[图片：clipboard.png]"
        return placeholder, [(placeholder, marker)]

    assert _run_prompt_with_timed_keys(
        ["\x16", "\x16", "\r"],
        image_handler=image_handler,
        image_display_handler=image_display_handler,
    ) == "[[image:id=aaa]][[image:id=bbb]]"


def test_deleting_first_repeated_image_keeps_second_attachment():
    markers = iter(["[[image:id=aaa]]", "[[image:id=bbb]]"])

    def image_handler():
        return next(markers)

    def image_display_handler(marker: str):
        placeholder = "[图片：clipboard.png]"
        return placeholder, [(placeholder, marker)]

    assert _run_prompt_with_timed_keys(
        ["\x16", "\x16", "\x1b[D", "\x1b[D", "\x1b[3~", "\r"],
        image_handler=image_handler,
        image_display_handler=image_display_handler,
    ) == "[[image:id=bbb]]"


def test_slash_completer_suggests_commands():
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    from system import simple_prompt

    completer = simple_prompt.SlashCompleter(
        {"/status": "显示状态", "/quit": "退出"}
    )
    document = Document("/sta", cursor_position=4)

    completions = list(completer.get_completions(document, CompleteEvent()))

    assert [completion.text for completion in completions] == ["/status"]
    assert completions[0].display_meta_text == "显示状态"


def test_slash_completer_suggests_cd_directories(tmp_path, monkeypatch):
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    from system import simple_prompt

    (tmp_path / "alpha").mkdir()
    monkeypatch.setattr(
        "system.simple_prompt.paths.workdir",
        lambda: tmp_path,
    )
    completer = simple_prompt.SlashCompleter({})
    document = Document("/cd al", cursor_position=6)

    completions = list(completer.get_completions(document, CompleteEvent()))

    assert [completion.text for completion in completions] == [
        f"alpha{os.sep}"
    ]


def _run_prompt_with_timed_keys(
    keys: list[str],
    *,
    history: list[str] | None = None,
    complete_while_typing: bool = False,
    image_handler=None,
    image_display_handler=None,
) -> str:
    import threading
    import time

    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import InMemoryHistory

    result: list[str] = []
    image_entries: list[tuple[str, str]] = []
    with create_pipe_input() as pipe:
        bindings = simple_prompt._build_key_bindings(
            multiline=True,
            image_handler=image_handler,
            image_display_handler=image_display_handler,
            paste_handler=None,
            ctrl_p_handler=None,
            cancel_on_escape=False,
            image_entries=image_entries,
        )
        session = PromptSession(
            message="You> ",
            history=InMemoryHistory(list(history or [])),
            multiline=True,
            key_bindings=bindings,
            completer=simple_prompt.SlashCompleter(
                {"/status": "显示状态", "/start": "开始"}
            ),
            complete_while_typing=complete_while_typing,
            reserve_space_for_menu=6,
            input=pipe,
            output=DummyOutput(),
        )

        def run_prompt() -> None:
            result.append(session.prompt(handle_sigint=False))

        def feed() -> None:
            time.sleep(0.1)
            for key in keys:
                pipe.send_text(key)
                time.sleep(0.1)

        prompt_thread = threading.Thread(target=run_prompt, daemon=True)
        prompt_thread.start()
        threading.Thread(target=feed, daemon=True).start()
        prompt_thread.join(timeout=5)
        assert not prompt_thread.is_alive()

    return simple_input._serialize_input(result[0], image_entries)


@pytest.mark.parametrize(
    ("arrow", "expected"),
    [
        ("\x1b[A", "/status"),
        ("\x1b[B", "/start"),
    ],
)
def test_slash_completion_arrows_select_candidates(arrow, expected):
    assert _run_prompt_with_timed_keys(
        ["/st" if arrow == "\x1b[A" else "/", "\t", arrow, "\r", "\r"],
        history=["previous message"],
    ) == expected


def test_slash_completion_arrows_with_auto_completion():
    assert _run_prompt_with_timed_keys(
        ["/st", "\x1b[A", "\r", "\r"],
        history=["previous message"],
        complete_while_typing=True,
    ) == "/status"


def test_history_arrow_still_works_without_completions():
    assert _run_prompt_with_timed_keys(
        ["\x1b[A", "\r"],
        history=["previous message"],
    ) == "previous message"


def test_read_prompt_falls_back_to_input(monkeypatch):
    monkeypatch.setattr(
        simple_prompt.simple_terminal,
        "supports_prompt_toolkit",
        lambda: False,
    )
    monkeypatch.setattr("builtins.input", lambda prompt: "hello")

    assert simple_prompt.read_prompt("You> ") == "hello"


def test_terminal_profile_plain_for_dumb_terminal(monkeypatch):
    monkeypatch.setattr(simple_terminal, "is_interactive", lambda: True)
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.delenv("MAKECODE_SIMPLE_PROFILE", raising=False)

    assert simple_terminal.profile() == "plain"
    assert not simple_terminal.supports_prompt_toolkit()
    assert simple_terminal.ascii_ui()


def test_terminal_profile_override_and_full_terminal(monkeypatch):
    monkeypatch.setattr(simple_terminal, "is_interactive", lambda: True)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("MAKECODE_SIMPLE_PROFILE", raising=False)

    assert simple_terminal.profile() == "full"

    monkeypatch.setenv("MAKECODE_SIMPLE_PROFILE", "plain")
    assert simple_terminal.profile() == "plain"


def test_terminal_profile_basic_uses_conservative_features(monkeypatch):
    monkeypatch.setattr(simple_terminal, "is_interactive", lambda: True)
    monkeypatch.setenv("TERM", "vt100")
    monkeypatch.delenv("MAKECODE_SIMPLE_PROFILE", raising=False)
    monkeypatch.delenv("PROMPT_TOOLKIT_NO_CPR", raising=False)

    assert simple_terminal.profile() == "basic"
    assert simple_terminal.supports_prompt_toolkit()
    assert simple_terminal.ascii_ui()
    assert not simple_terminal.live_completion()
    assert not simple_terminal.show_bottom_toolbar()

    try:
        simple_terminal.prepare_prompt_toolkit()
        assert os.environ["PROMPT_TOOLKIT_NO_CPR"] == "1"
    finally:
        os.environ.pop("PROMPT_TOOLKIT_NO_CPR", None)


def test_windows_legacy_console_uses_ascii_icons_and_safe_output(monkeypatch):
    monkeypatch.setattr(simple_terminal.sys, "platform", "win32")
    monkeypatch.setattr(simple_terminal, "is_interactive", lambda: True)
    monkeypatch.setattr(
        simple_terminal, "_windows_conpty_console", lambda: False
    )
    for name in (
        "TERM",
        "TERM_PROGRAM",
        "COLORTERM",
        "WT_SESSION",
        "WT_PROFILE_ID",
        "ConEmuANSI",
        "WEZTERM_EXECUTABLE",
        "WEZTERM_PANE",
        "ALACRITTY_WINDOW_ID",
        "KITTY_WINDOW_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("MAKECODE_SIMPLE_PROFILE", raising=False)
    monkeypatch.delenv("MAKECODE_SIMPLE_UNICODE", raising=False)

    assert simple_terminal.profile() == "basic"
    assert simple_terminal.ascii_ui()
    assert simple_terminal.sanitize_icons(
        "🛠️ Tool ✅ ─╭❯"
    ) == "[tool] Tool [ok] -+>"

    monkeypatch.setenv("MAKECODE_SIMPLE_UNICODE", "1")
    assert not simple_terminal.ascii_ui()
    assert simple_terminal.sanitize_icons("🛠️ Tool") == "🛠️ Tool"
    monkeypatch.delenv("MAKECODE_SIMPLE_UNICODE")

    stream = StringIO()
    output = simple_terminal.safe_output(stream)
    output.write("🧠 Reasoning")
    assert stream.getvalue() == "[reasoning] Reasoning"


def test_windows_conpty_console_without_wt_session_selects_full_profile(
    monkeypatch,
):
    monkeypatch.setattr(simple_terminal.sys, "platform", "win32")
    monkeypatch.setattr(simple_terminal, "is_interactive", lambda: True)
    monkeypatch.setattr(
        simple_terminal, "_windows_conpty_console", lambda: True
    )
    monkeypatch.setattr(
        simple_terminal.sys, "stdout", SimpleNamespace(encoding="utf-8")
    )
    for marker in (
        "TERM",
        "TERM_PROGRAM",
        "COLORTERM",
        "WT_SESSION",
        "WT_PROFILE_ID",
        "ConEmuANSI",
        "WEZTERM_EXECUTABLE",
        "WEZTERM_PANE",
        "ALACRITTY_WINDOW_ID",
        "KITTY_WINDOW_ID",
    ):
        monkeypatch.delenv(marker, raising=False)
    monkeypatch.delenv("MAKECODE_SIMPLE_PROFILE", raising=False)
    monkeypatch.delenv("MAKECODE_SIMPLE_UNICODE", raising=False)

    assert simple_terminal.profile() == "full"
    assert not simple_terminal.ascii_ui()
    assert simple_terminal.live_completion()

    monkeypatch.setenv("MAKECODE_SIMPLE_PROFILE", "plain")
    assert simple_terminal.profile() == "plain"
    assert simple_terminal.ascii_ui()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("WT_SESSION", "session"),
        ("WT_PROFILE_ID", "{profile}"),
        ("ConEmuANSI", "ON"),
        ("TERM_PROGRAM", "vscode"),
        ("COLORTERM", "truecolor"),
        ("WEZTERM_PANE", "1"),
        ("ALACRITTY_WINDOW_ID", "1"),
        ("KITTY_WINDOW_ID", "1"),
    ],
)
def test_modern_windows_terminal_marker_selects_full_profile(
    monkeypatch, name, value
):
    monkeypatch.setattr(simple_terminal.sys, "platform", "win32")
    monkeypatch.setattr(simple_terminal, "is_interactive", lambda: True)
    monkeypatch.setattr(
        simple_terminal.sys, "stdout", SimpleNamespace(encoding="utf-8")
    )
    monkeypatch.setattr(
        simple_terminal, "_windows_conpty_console", lambda: False
    )
    for marker in (
        "TERM",
        "TERM_PROGRAM",
        "COLORTERM",
        "WT_SESSION",
        "WT_PROFILE_ID",
        "ConEmuANSI",
        "WEZTERM_EXECUTABLE",
        "WEZTERM_PANE",
        "ALACRITTY_WINDOW_ID",
        "KITTY_WINDOW_ID",
    ):
        monkeypatch.delenv(marker, raising=False)
    monkeypatch.delenv("MAKECODE_SIMPLE_PROFILE", raising=False)
    monkeypatch.delenv("MAKECODE_SIMPLE_UNICODE", raising=False)
    monkeypatch.setenv(name, value)

    assert simple_terminal.profile() == "full"
    assert not simple_terminal.ascii_ui()


def test_paste_text_normalizes_windows_line_endings():
    assert simple_prompt._normalize_paste_text(
        "first\r\nsecond\rthird\nfourth"
    ) == "first\nsecond\nthird\nfourth"


def test_resume_command_includes_simple_flag():
    import main

    assert main._build_resume_command(
        "MakeCode",
        "conv_123",
        simple=True,
    ) == "MakeCode --simple --load conv_123"
    assert main._build_resume_command(
        "MakeCode",
        "conv_123",
        simple=False,
    ) == "MakeCode --load conv_123"


def test_read_input_uses_restored_pending_input(monkeypatch):
    renderer, _ = _make_renderer()
    captured: dict[str, object] = {}

    def fake_read_prompt(prompt, **kwargs):
        captured.update(kwargs)
        return "ok"

    monkeypatch.setattr(simple_prompt, "read_prompt", fake_read_prompt)
    renderer._pending_input = "pending"

    assert renderer.read_input("You> ") == "ok"
    assert captured["default"] == "pending"

    captured.clear()
    assert renderer.read_input("You> ") == "ok"
    assert captured.get("default") is None


def test_read_prompt_uses_thread_inside_running_event_loop(monkeypatch):
    captured: dict[str, object] = {}

    class FakeSession:
        def __init__(self, **kwargs):
            pass

        def prompt(self, **kwargs):
            captured.update(kwargs)
            return "ok"

    monkeypatch.setattr(
        simple_prompt.simple_terminal,
        "supports_prompt_toolkit",
        lambda: True,
    )
    monkeypatch.setattr(
        simple_prompt,
        "PromptSession",
        lambda **kwargs: FakeSession(**kwargs),
    )

    async def run():
        return simple_prompt.read_prompt("You> ")

    assert asyncio.run(run()) == "ok"
    assert captured["in_thread"] is True
    assert captured["handle_sigint"] is False


def test_choice_menu_disables_prompt_toolkit_sigint_handler(monkeypatch):
    from system.simple_menu import ChoiceMenu

    captured = {}

    class FakeApp:
        def run(self, **kwargs):
            captured.update(kwargs)
            return "ok"

    menu = ChoiceMenu("选择", ["a"])
    monkeypatch.setattr(
        menu,
        "_build_app",
        lambda **kwargs: FakeApp(),
    )
    assert menu.run() == "ok"
    assert captured["handle_sigint"] is False


def test_simple_cbreak_keeps_sigint_enabled():
    if os.name == "nt":
        pytest.skip("POSIX termios only")

    import pty
    import termios

    master_fd, slave_fd = pty.openpty()
    try:
        simple_input._set_cbreak(slave_fd)
        attributes = termios.tcgetattr(slave_fd)
        assert attributes[3] & termios.ISIG
        assert not attributes[3] & termios.ICANON
    finally:
        os.close(master_fd)
        os.close(slave_fd)


def test_temporary_query_ctrl_c_and_escape_cancel_response(monkeypatch):
    renderer, _ = _make_renderer()
    calls = []
    monkeypatch.setattr(
        renderer,
        "_cancel_from_temporary_query_listener",
        lambda: calls.append("cancel"),
    )
    monkeypatch.setattr(
        renderer,
        "_temporary_query_prompt",
        lambda: calls.append("prompt"),
    )

    renderer._handle_temporary_query_key(b"\x03", None)
    renderer._handle_temporary_query_key(b"\x1b", None)
    renderer._handle_temporary_query_key(b"\x07", None)

    assert calls == ["cancel", "cancel", "prompt"]


def test_simple_temporary_query_consume_and_restore():
    renderer, _ = _make_renderer()
    renderer._temporary_query_enabled = True
    renderer._temporary_query = "temp"

    assert renderer.consume_temporary_query() == "temp"
    assert renderer.consume_temporary_query() is None

    renderer._temporary_query_enabled = True
    renderer._temporary_query = "restored"
    renderer.restore_temporary_query_to_input()

    assert renderer.take_restored_input() == "restored"
    assert renderer.take_restored_input() is None


def test_simple_temporary_query_restore_fallback():
    renderer, _ = _make_renderer()

    renderer.restore_temporary_query_to_input("fallback")

    assert renderer.take_restored_input() == "fallback"


def test_temporary_query_prompt_forwards_image_handlers(monkeypatch):
    output = StringIO()
    console = Console(
        file=output,
        force_terminal=False,
        color_system=None,
        width=100,
    )

    def image_handler() -> str | None:
        return "[图片：clipboard.png]"

    def image_display_handler(
            text: str,
    ) -> tuple[str, list[tuple[str, str]]]:
        return text, []

    def paste_handler(text: str) -> str | None:
        return None

    renderer = SimpleRenderer(
        console=console,
        image_handler=image_handler,
        image_display_handler=image_display_handler,
        paste_handler=paste_handler,
    )
    captured: dict[str, object] = {}

    def fake_read_prompt(prompt: str, **kwargs):
        captured["prompt"] = prompt
        captured.update(kwargs)
        return "看看这张图 [图片：clipboard.png]"

    monkeypatch.setattr(simple_prompt, "read_prompt", fake_read_prompt)
    renderer._temporary_query_enabled = True

    renderer._temporary_query_prompt()

    assert captured["image_handler"] is image_handler
    assert captured["image_display_handler"] is image_display_handler
    assert captured["paste_handler"] is paste_handler
    assert (
        renderer.consume_temporary_query()
        == "看看这张图 [图片：clipboard.png]"
    )


def test_choose_add_model_collects_fields(monkeypatch):
    renderer, _ = _make_renderer()
    _feed_inputs(
        monkeypatch,
        ["openai_chat", "https://api.example.com", "secret", "model-a", "alias-a"],
    )

    fields = simple_management.choose_add_model(renderer)

    assert fields == {
        "base_url": "https://api.example.com",
        "api_key": "secret",
        "model_input": "model-a",
        "alias_input": "alias-a",
        "message_format": "openai_chat",
    }


def test_manage_extra_tools_toggles_and_saves(monkeypatch):
    renderer, _ = _make_renderer()
    saved = []
    monkeypatch.setattr(
        "tools.extra_tools.set_understand_image_config",
        lambda enabled, key: saved.append((enabled, key)) or True,
    )
    monkeypatch.setattr("system.models.get_model_manager", lambda: None)
    _feed_inputs(monkeypatch, ["t", "q"])

    result = simple_management.manage_extra_tools(
        renderer,
        {
            "enabled": False,
            "model_key": None,
            "model_display": "同主模型",
        },
    )

    assert result == "<closed>"
    assert saved == [(True, None)]


def test_show_copy_content_copies_all(monkeypatch):
    renderer, _ = _make_renderer()
    copied = []
    monkeypatch.setattr(
        simple_management,
        "copy_to_system_clipboard",
        lambda text: copied.append(text) or True,
    )
    _feed_inputs(monkeypatch, ["c"])

    result = simple_management.show_copy_content(
        renderer,
        [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ],
    )

    assert result == "closed"
    assert "question" in copied[0]
    assert "answer" in copied[0]
