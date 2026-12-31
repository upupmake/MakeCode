from pathlib import Path

import pytest

import system.agent_runtime as runtime_module
from system.agent_runtime import AgentRuntime
from system.tool_registry import ToolRegistry
from utils import tasks as tasks_module
from utils.conversations import ConversationStore
from utils.llm_client import AsyncChatAPIClient
from utils.tasks import (
    TASK_MANAGER_TOOLS,
    TASK_MANAGER_TOOLS_HANDLERS,
    TOOLS,
    CreateTasks,
    DeleteTasks,
    GetTasks,
    TaskManager,
    UpdateTasks,
)
from utils.tool_validation import (
    ToolArgumentValidationError,
    validate_builtin_tool_arguments,
)

OLD_TOOL_NAMES = {
    "UpdateTasksContent",
    "UpdateTasksStatus",
    "UpdateTasksDependencies",
    "DeleteAllTasks",
    "GetRunnableTasks",
    "GetTaskTable",
}


def make_manager(tmp_path: Path) -> TaskManager:
    manager = TaskManager(tmp_path)
    manager._data["tasks"] = {
        "1": {"id": "1", "subject": "one", "description": "", "status": "pending", "depend_on": []},
        "2": {"id": "2", "subject": "two", "description": "", "status": "pending", "depend_on": []},
        "3": {"id": "3", "subject": "three", "description": "", "status": "pending", "depend_on": []},
    }
    manager._data["next_id"] = 4
    manager._save = lambda: None
    return manager


def snapshot(manager: TaskManager) -> dict:
    return {
        "tasks": {
            task_id: {
                **task,
                "depend_on": list(task.get("depend_on", [])),
            }
            for task_id, task in manager._data["tasks"].items()
        },
        "next_id": manager._data["next_id"],
    }


def test_task_tool_suite_has_only_new_crud_tools() -> None:
    names = {tool["function"]["name"] for tool in TOOLS}

    assert names == {"CreateTasks", "UpdateTasks", "DeleteTasks", "GetTasks"}
    assert set(TASK_MANAGER_TOOLS_HANDLERS) == names
    assert not (names & OLD_TOOL_NAMES)
    assert not (set(TASK_MANAGER_TOOLS_HANDLERS) & OLD_TOOL_NAMES)


def test_task_tool_schemas_are_simple_and_have_no_refs() -> None:
    formatted = AsyncChatAPIClient(None, "test").format_tools(TASK_MANAGER_TOOLS)
    tools = {tool["function"]["name"]: tool["function"] for tool in formatted}

    create = tools["CreateTasks"]
    assert create["parameters"]["required"] == ["tasks"]
    assert create["parameters"]["properties"]["tasks"]["minItems"] == 1
    create_item = create["parameters"]["properties"]["tasks"]["items"]
    assert "subject" in create_item["required"]

    update = tools["UpdateTasks"]
    assert update["parameters"]["required"] == ["tasks"]
    assert update["parameters"]["properties"]["tasks"]["minItems"] == 1
    update_item = update["parameters"]["properties"]["tasks"]["items"]
    assert "task_id" in update_item["required"]
    assert set(update_item["properties"]) == {
        "task_id",
        "subject",
        "description",
        "status",
        "depend_on",
    }

    delete = tools["DeleteTasks"]
    assert delete["parameters"]["required"] == ["task_ids"]
    assert delete["parameters"]["properties"]["task_ids"]["minItems"] == 1

    get = tools["GetTasks"]
    assert get["parameters"]["required"] == []
    assert list(get["parameters"]["properties"]) == ["runnable_only"]
    assert get["parameters"]["properties"]["runnable_only"]["type"] == "boolean"

    for tool in formatted:
        assert "$ref" not in str(tool)
        assert "$defs" not in tool
        assert "definitions" not in tool


def test_create_tasks_description_explains_same_batch_subjects_and_no_guessing() -> None:
    create_tool = next(
        tool["function"] for tool in TOOLS
        if tool["function"]["name"] == "CreateTasks"
    )
    description = create_tool["description"]

    assert "do NOT invent or guess IDs" in description
    assert "existing task ID" in description
    assert "subject" in description
    assert "same CreateTasks batch" in description
    assert "UpdateTasks" in description


def test_create_tasks_maps_existing_ids_and_same_batch_subjects(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)

    created = manager.create_tasks([
        {"subject": " Build ", "depend_on": ["1"]},
        {"subject": "Test", "depend_on": [" Build ", "2"]},
        {"subject": "Deploy", "depend_on": ["Test"]},
    ])

    assert [task["id"] for task in created] == ["4", "5", "6"]
    assert [task["subject"] for task in created] == ["Build", "Test", "Deploy"]
    assert manager._data["tasks"]["4"]["depend_on"] == ["1"]
    assert manager._data["tasks"]["5"]["depend_on"] == ["2", "4"]
    assert manager._data["tasks"]["6"]["depend_on"] == ["5"]
    assert manager._data["next_id"] == 7


def test_create_tasks_supports_forward_same_batch_reference(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)

    created = manager.create_tasks([
        {"subject": "Implement", "depend_on": ["Review"]},
        {"subject": "Review"},
    ])

    assert created[0]["depend_on"] == ["5"]
    assert manager._data["tasks"]["5"]["subject"] == "Review"


@pytest.mark.parametrize(
    ("tasks", "message"),
    [
        (
            [{"subject": "Build", "depend_on": ["ghost"]}],
            "CreateTasks: task 'Build' depends on unknown task 'ghost'",
        ),
        (
            [
                {"subject": "A"},
                {"subject": "A"},
                {"subject": "B", "depend_on": ["A"]},
            ],
            "matches multiple tasks in this batch",
        ),
        (
            [{"subject": "A", "depend_on": ["A"]}],
            "cannot depend on itself",
        ),
        (
            [
                {"subject": "A", "depend_on": ["B"]},
                {"subject": "B", "depend_on": ["A"]},
            ],
            "dependency cycle detected",
        ),
        (
            [{"subject": "A", "depend_on": ["1"], "status": "completed"}],
            "cannot complete task",
        ),
        ([], "CreateTasks: tasks must contain at least one task."),
    ],
)
def test_create_tasks_rejects_invalid_batches_atomically(
    tmp_path: Path,
    tasks: list[dict],
    message: str,
) -> None:
    manager = make_manager(tmp_path)
    original = snapshot(manager)

    with pytest.raises(ValueError, match=message):
        manager.create_tasks(tasks)

    assert snapshot(manager) == original


def test_create_tasks_validation_handles_empty_tasks_via_tool_validation() -> None:
    with pytest.raises(ToolArgumentValidationError):
        validate_builtin_tool_arguments("CreateTasks", {"tasks": []}, CreateTasks)


def test_update_tasks_updates_content_status_and_dependencies(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)

    updated = manager.update_tasks([
        {
            "task_id": "1",
            "subject": " First ",
            "description": "a",
            "status": "completed",
        },
        {
            "task_id": "2",
            "description": "",
            "status": "completed",
            "depend_on": ["1"],
        },
    ])

    assert [task["id"] for task in updated] == ["1", "2"]
    assert manager._data["tasks"]["1"]["subject"] == "First"
    assert manager._data["tasks"]["1"]["description"] == "a"
    assert manager._data["tasks"]["1"]["status"] == "completed"
    assert manager._data["tasks"]["2"]["description"] == ""
    assert manager._data["tasks"]["2"]["status"] == "completed"
    assert manager._data["tasks"]["2"]["depend_on"] == ["1"]


def test_update_tasks_clears_dependencies_with_empty_list(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)
    manager.update_tasks([{"task_id": "2", "depend_on": ["1"]}])

    updated = manager.update_tasks([{"task_id": "2", "depend_on": []}])

    assert updated[0]["depend_on"] == []


@pytest.mark.parametrize(
    ("tasks", "message"),
    [
        ([], "UpdateTasks: tasks must contain at least one update"),
        ([{"task_id": "1"}], "must change at least one"),
        (
            [
                {"task_id": "1", "subject": "a"},
                {"task_id": "1", "description": "b"},
            ],
            "UpdateTasks: task_id '1' appears more than once",
        ),
        (
            [{"task_id": "missing", "subject": "a"}],
            "UpdateTasks: task ID\\(s\\) 'missing' not found. Available task IDs: 1, 2, 3.",
        ),
        (
            [{"task_id": "1", "depend_on": ["missing"]}],
            "UpdateTasks: task '1' depends on unknown task 'missing'",
        ),
        (
            [{"task_id": "1", "depend_on": ["1"]}],
            "UpdateTasks: task '1' cannot depend on itself",
        ),
        (
            [{"task_id": "1", "subject": "   "}],
            "subject must not be empty",
        ),
    ],
)
def test_update_tasks_rejects_invalid_batches_atomically(
    tmp_path: Path,
    tasks: list[dict],
    message: str,
) -> None:
    manager = make_manager(tmp_path)
    original = snapshot(manager)

    with pytest.raises(ValueError, match=message):
        manager.update_tasks(tasks)

    assert snapshot(manager) == original


def test_update_tasks_rejects_incomplete_dependencies_and_rolls_back_cycle(
    tmp_path: Path,
) -> None:
    manager = make_manager(tmp_path)
    manager.update_tasks([{"task_id": "2", "depend_on": ["1"]}])
    original = snapshot(manager)

    with pytest.raises(
        ValueError,
        match="UpdateTasks: cannot complete task '2': dependencies '1' are not completed",
    ):
        manager.update_tasks([{"task_id": "2", "status": "completed"}])
    assert snapshot(manager) == original

    with pytest.raises(ValueError, match="UpdateTasks: dependency cycle detected"):
        manager.update_tasks([
            {"task_id": "1", "depend_on": ["2"]},
            {"task_id": "2", "depend_on": ["1"]},
        ])
    assert snapshot(manager) == original


def test_update_tasks_rejects_reopening_dependency_of_completed_task(
    tmp_path: Path,
) -> None:
    manager = make_manager(tmp_path)
    manager.update_tasks([
        {"task_id": "1", "status": "completed"},
        {"task_id": "2", "status": "completed", "depend_on": ["1"]},
    ])
    original = snapshot(manager)

    with pytest.raises(
        ValueError,
        match="UpdateTasks: cannot complete task '2': dependencies '1' are not completed",
    ):
        manager.update_tasks([{"task_id": "1", "status": "pending"}])

    assert snapshot(manager) == original


def test_delete_tasks_requires_explicit_downstream_cluster_without_cascade(
    tmp_path: Path,
) -> None:
    manager = make_manager(tmp_path)
    manager.update_tasks([
        {"task_id": "2", "depend_on": ["1"]},
        {"task_id": "3", "depend_on": ["2"]},
    ])
    original = snapshot(manager)

    with pytest.raises(ValueError) as exc_info:
        manager.delete_tasks(["1"])

    message = str(exc_info.value)
    assert message.startswith("DeleteTasks: cannot delete task(s) '1'")
    assert "task '2'" in message
    assert "task '3'" in message
    assert "no automatic cascade is performed" in message
    assert snapshot(manager) == original

    result = manager.delete_tasks(["1", "2", "3"])
    assert result == {"deleted_ids": ["1", "2", "3"]}
    assert manager._data["tasks"] == {}
    assert manager._data["next_id"] == 4


def test_delete_tasks_deletes_only_explicit_ids(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)
    manager.update_tasks([{"task_id": "2", "depend_on": ["1"]}])

    result = manager.delete_tasks(["1", "2"])

    assert result == {"deleted_ids": ["1", "2"]}
    assert set(manager._data["tasks"]) == {"3"}


@pytest.mark.parametrize(
    ("task_ids", "message"),
    [
        ([], "DeleteTasks: task_ids must contain at least one task ID."),
        (["9"], "DeleteTasks: task '9' not found. Available task IDs: 1, 2, 3."),
        (["1", "1"], "DeleteTasks: task_id '1' appears more than once"),
        (["1", "9"], "DeleteTasks: task '9' not found"),
    ],
)
def test_delete_tasks_rejects_invalid_batches_atomically(
    tmp_path: Path,
    task_ids: list[str],
    message: str,
) -> None:
    manager = make_manager(tmp_path)
    original = snapshot(manager)

    with pytest.raises(ValueError, match=message):
        manager.delete_tasks(task_ids)

    assert snapshot(manager) == original


def test_get_tasks_returns_full_table_or_runnable_frontier(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)
    manager.update_tasks([
        {"task_id": "1", "status": "completed"},
        {"task_id": "2", "depend_on": ["1"]},
    ])

    table = manager.get_tasks()
    assert table["summary"]["total"] == 3
    assert table["summary"]["pending"] == 2
    assert table["summary"]["completed"] == 1
    assert table["summary"]["runnable_count"] == 2
    assert [row["id"] for row in table["rows"]] == ["1", "2", "3"]

    runnable = manager.get_tasks(runnable_only=True)
    assert [task["id"] for task in runnable] == ["2", "3"]

    assert validate_builtin_tool_arguments("GetTasks", {}, GetTasks) == {
        "runnable_only": False
    }
    assert validate_builtin_tool_arguments(
        "GetTasks", {"runnable_only": True}, GetTasks
    ) == {"runnable_only": True}


def test_task_tool_model_validation_rejects_extra_fields() -> None:
    with pytest.raises(ToolArgumentValidationError, match="extra_forbidden"):
        validate_builtin_tool_arguments(
            "DeleteTasks", {"task_ids": ["1"], "cascade": True}, DeleteTasks
        )
    with pytest.raises(ToolArgumentValidationError, match="extra_forbidden"):
        validate_builtin_tool_arguments(
            "UpdateTasks", {"tasks": [{"task_id": "1", "extra": True}]}, UpdateTasks
        )


def test_in_memory_mode_skips_disk_write(tmp_path: Path) -> None:
    conversation = tmp_path / "conv_test"
    manager = TaskManager(conversation, "conv_test")
    manager.persist = False

    created = manager.create_tasks([
        {"subject": "one", "description": "", "depend_on": []}
    ])

    assert [task["subject"] for task in created] == ["one"]
    assert conversation.joinpath("task_plan.json").exists() is False


def test_runtime_restore_loads_persisted_task_plan(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        runtime_module.SKILL_LOADER,
        "refresh_workspace",
        lambda *args, **kwargs: None,
    )
    store = ConversationStore(tmp_path / "conversations")
    path = store.save_messages(
        [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "previous"},
        ]
    )
    conversation_id = store.active_id
    root = path.parent
    manager = TaskManager(root, conversation_id)
    manager.create_tasks([
        {"subject": "Persisted task", "status": "pending"},
    ])
    snapshot = store.load(path)

    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
    )
    previous_manager = tasks_module.TASK_MANAGER
    previous_team = runtime_module.teams_module.TEAM
    runtime.restore(snapshot)
    try:
        table = tasks_module.TASK_MANAGER.get_tasks()
        assert tasks_module.TASK_MANAGER.conversation_id == conversation_id
        assert table["summary"]["total"] == 1
        assert table["rows"][0]["subject"] == "Persisted task"
    finally:
        tasks_module.TASK_MANAGER = previous_manager
        runtime_module.teams_module.TEAM = previous_team
