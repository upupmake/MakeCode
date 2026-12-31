"""OneTeam Harness 层兼容改造回归测试。"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

import system.agent_runtime as runtime_module
from system.agent_runtime import AgentRuntime
from system.models import ModelConfig
from system.tool_registry import ToolRegistry
from tools.ask_user import AskUser
from tools.understand_image import UnderstandImage
from tools.view_image import ViewImage
from utils.common import FileCreate, FileEdit, FileRead, RunTerminalCommand
from utils.conversations import ConversationStore
from utils.tasks import CreateTasks, DeleteTasks, TaskManager, UpdateTasks
from utils.tool_aliases import resolve_tool_name
from utils.tool_validation import (
    ToolArgumentValidationError,
    is_tool_error_output,
    normalize_image_url_value,
    validate_builtin_tool_arguments,
)


def test_expanded_tool_name_aliases_and_mcp_case_insensitive_resolution():
    expected = {
        "RunCommand": "RunTerminalCommand",
        "TerminalCommand": "RunTerminalCommand",
        "runTerminalCommand": "RunTerminalCommand",
        "RunToolCommand": "RunTerminalCommand",
        "RunContolCommand": "RunTerminalCommand",
        "RunTerminationCommand": "RunTerminalCommand",
        "RunSystemTime": "GetSystemTime",
        "ReadBlock": "FileRead",
        "PatchFile": "FilePatch",
        "EditBlock": "FileEdit",
        "CreateFile": "FileCreate",
        "ReadSkill": "LoadSkill",
    }
    for alias, canonical in expected.items():
        assert resolve_tool_name(alias) == canonical
    assert resolve_tool_name("RunTool") == "RunTool"
    assert resolve_tool_name("RunContinuation") == "RunContinuation"
    assert (
        resolve_tool_name("Team_list_members", ["team_list_members"])
        == "team_list_members"
    )
    assert (
        resolve_tool_name("Team_mark_done", ["team_mark_done"])
        == "team_mark_done"
    )


def test_terminal_command_alias_normalization_and_strict_unknown_fields():
    assert RunTerminalCommand.model_validate(
        {"CommandLine": "echo hi"}
    ).command == "echo hi"
    assert validate_builtin_tool_arguments(
        "RunTerminalCommand",
        {"CommandLine": "echo hi"},
        RunTerminalCommand,
    ) == {"command": "echo hi"}
    assert validate_builtin_tool_arguments(
        "RunTerminalCommand",
        {"Command": "echo hi", "command_line": "echo hi"},
        RunTerminalCommand,
    ) == {"command": "echo hi"}
    with pytest.raises(ToolArgumentValidationError) as exc_info:
        validate_builtin_tool_arguments(
            "RunTerminalCommand",
            {"Command": "echo a", "command": "echo b"},
            RunTerminalCommand,
        )
    message = str(exc_info.value)
    assert "Invalid arguments for RunTerminalCommand" in message
    assert "command" in message
    with pytest.raises(ToolArgumentValidationError, match="extra_forbidden"):
        validate_builtin_tool_arguments(
            "RunTerminalCommand",
            {"command": "echo hi", "extra": True},
            RunTerminalCommand,
        )


def test_file_tool_path_alias_normalization_and_conflict():
    assert FileCreate.model_validate(
        {"file_path": "b.txt", "content": "body"}
    ).path == "b.txt"
    assert FileRead.model_validate({"filePath": "a.txt"}).path == "a.txt"
    assert validate_builtin_tool_arguments(
        "FileRead",
        {"filePath": "a.txt"},
        FileRead,
    ) == {"path": "a.txt", "regions": None}
    assert validate_builtin_tool_arguments(
        "FileCreate",
        {"file_path": "b.txt", "content": "body"},
        FileCreate,
    ) == {"path": "b.txt", "content": "body"}
    edit = validate_builtin_tool_arguments(
        "FileEdit",
        {
            "file": "c.txt",
            "edits": [{"search_content": "old", "replace_content": "new"}],
        },
        FileEdit,
    )
    assert edit["path"] == "c.txt"
    with pytest.raises(ToolArgumentValidationError) as exc_info:
        validate_builtin_tool_arguments(
            "FileEdit",
            {
                "path": "a.txt",
                "file_path": "b.txt",
                "edits": [{"search_content": "old", "replace_content": "new"}],
            },
            FileEdit,
        )
    assert "Invalid arguments for FileEdit" in str(exc_info.value)
    assert "path" in str(exc_info.value)
    with pytest.raises(ToolArgumentValidationError, match="extra_forbidden"):
        validate_builtin_tool_arguments(
            "FileEdit",
            {
                "path": "a.txt",
                "note": "ignored?",
                "edits": [{"search_content": "old", "replace_content": "new"}],
            },
            FileEdit,
        )


def test_ask_user_options_normalization_preserves_unknown_fields_for_validation():
    assert [
        option.content
        for option in AskUser.model_validate(
            {
                "question": "Pick one",
                "options": ["A", {"title": "B"}],
            }
        ).options
    ] == ["A", "B"]
    validated = validate_builtin_tool_arguments(
        "AskUser",
        {
            "question": "Pick one",
            "options": [
                "A",
                {"title": "B"},
                {"label": "C", "is_recommended": True},
            ],
        },
        AskUser,
    )
    assert validated["options"] == [
        {"content": "A", "is_recommended": False},
        {"content": "B", "is_recommended": False},
        {"content": "C", "is_recommended": True},
    ]
    assert validate_builtin_tool_arguments(
        "AskUser",
        {
            "question": "Pick one",
            "options": json.dumps([{"title": "A"}, "B"]),
        },
        AskUser,
    )["options"] == [
        {"content": "A", "is_recommended": False},
        {"content": "B", "is_recommended": False},
    ]
    with pytest.raises(ToolArgumentValidationError) as exc_info:
        validate_builtin_tool_arguments(
            "AskUser",
            {
                "question": "Pick one",
                "options": [{"title": "A", "content": "B"}],
            },
            AskUser,
        )
    assert "AskUser option content fields" in str(exc_info.value)
    with pytest.raises(ToolArgumentValidationError, match="extra_forbidden"):
        validate_builtin_tool_arguments(
            "AskUser",
            {
                "question": "Pick one",
                "options": [{"title": "A", "extra": True}],
            },
            AskUser,
        )


def test_image_url_json_string_normalization():
    assert normalize_image_url_value('["a.png", "b.png"]') == [
        "a.png",
        "b.png",
    ]
    assert normalize_image_url_value('"/workspace/a.png"') == "/workspace/a.png"
    assert normalize_image_url_value("a.png") == "a.png"
    assert normalize_image_url_value('["not-closed"') == '["not-closed"'
    assert normalize_image_url_value("[1, 2]") == "[1, 2]"
    assert ViewImage.model_validate(
        {"image_url": '["a.png", "b.png"]'}
    ).image_url == ["a.png", "b.png"]
    assert UnderstandImage.model_validate(
        {"prompt": "what", "image_url": '"/workspace/a.png"'}
    ).image_url == "/workspace/a.png"
    assert validate_builtin_tool_arguments(
        "ViewImage",
        {"image_url": '["a.png", "b.png"]'},
        ViewImage,
    )["image_url"] == ["a.png", "b.png"]


def test_is_tool_error_output_recognizes_mcp_and_terminal_error_statuses():
    assert is_tool_error_output(
        "Error executing tool 'team_list_members': event loop is not running"
    )
    assert is_tool_error_output("Status: timed_out\nExit code: -1")
    assert is_tool_error_output("Status: startup_error\nExit code: none")
    assert is_tool_error_output("Status: execution_error\nExit code: none")
    assert not is_tool_error_output("Status: failed\nExit code: 1")
    assert not is_tool_error_output("Status: cancelled\nExit code: -1")
    assert not is_tool_error_output("normal output")


def test_new_task_tools_validate_empty_lists_strictly(tmp_path):
    manager = TaskManager(tmp_path / "conv_test", "conv_test")
    manager.persist = False
    with pytest.raises(ValueError, match=r"CreateTasks: tasks must contain at least one task\."):
        manager.create_tasks([])
    with pytest.raises(ValueError, match=r"UpdateTasks: tasks must contain at least one update\."):
        manager.update_tasks([])
    with pytest.raises(ValueError, match=r"DeleteTasks: task_ids must contain at least one task ID\."):
        manager.delete_tasks([])
    for tool_name, payload, model in (
        ("CreateTasks", {"tasks": []}, CreateTasks),
        ("UpdateTasks", {"tasks": []}, UpdateTasks),
        ("DeleteTasks", {"task_ids": []}, DeleteTasks),
    ):
        with pytest.raises(ToolArgumentValidationError):
            validate_builtin_tool_arguments(tool_name, payload, model)
    with pytest.raises(ToolArgumentValidationError):
        validate_builtin_tool_arguments(
            "UpdateTasks",
            {"tasks": [], "extra": True},
            UpdateTasks,
        )


class _FakeMCPClient:
    def __init__(self):
        self.responses = [
            [
                {
                    "type": "done",
                    "result": SimpleNamespace(
                        text="",
                        tool_calls=[
                            {
                                "id": "call_mcp",
                                "name": "Team_list_members",
                                "arguments": "{}",
                            }
                        ],
                        assistant_message={
                            "role": "assistant",
                            "content": None,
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
                    ),
                }
            ],
        ]

    def format_tools(self, tools):
        return tools

    @staticmethod
    def append_assistant_message(messages, raw_message):
        messages.append(raw_message)

    @staticmethod
    def format_tool_result(tool_id, tool_name, output):
        from utils.llm_client import AsyncBaseLLMClient

        return AsyncBaseLLMClient.format_tool_result(
            None,
            tool_id,
            tool_name,
            output,
        )

    async def generate_stream(self, messages, tools):
        for event in self.responses.pop(0):
            yield event


def test_runtime_resolves_mcp_tool_case_insensitively_and_marks_mcp_error(
    tmp_path,
    monkeypatch,
):
    calls = []

    def mcp_handler(**kwargs):
        calls.append(kwargs)
        return "Error executing tool 'team_list_members': boom"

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
            message_format="openai_responses",
        ),
    )
    events = []
    monkeypatch.setattr(
        runtime_module.GLOBAL_MCP_MANAGER,
        "get_registry_snapshot",
        lambda: ([], {"team_list_members": mcp_handler}),
    )
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=lambda **kwargs: _FakeMCPClient(),
        event_handler=events.append,
        headless=True,
    )

    result = asyncio.run(runtime.run_turn("list members"))

    assert result.is_error is False
    assert calls == [{}]
    tool_message = next(
        message for message in result.messages if message.get("role") == "tool"
    )
    assert tool_message["name"] == "team_list_members"
    tool_use = next(event for event in events if event["type"] == "tool_use")
    assert tool_use["name"] == "team_list_members"
    tool_result = next(
        event for event in events if event["type"] == "tool_result"
    )
    assert tool_result["name"] == "team_list_members"
    assert tool_result["is_error"] is True
    assert "Error executing tool 'team_list_members': boom" in tool_result["content"]
