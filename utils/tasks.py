import copy
import json
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator
from rich.text import Text

from utils.conversations import SCHEMA_VERSION, TASK_PLAN_FILE
from utils.tool_validation import ToolArgumentsModel, build_tool_definitions

VALID_STATUS = {
    "pending",
    "completed",
}


def _parse_depend_on_value(value: Any) -> Any:
    if isinstance(value, str):
        try:
            value = value.strip()
            if not value:
                return value
            parsed = json.loads(value)
            if isinstance(parsed, list):
                value = parsed
            else:
                return value
        except json.JSONDecodeError:
            pass

    if isinstance(value, list):
        result = []
        for item in value:
            if isinstance(item, str):
                try:
                    item_parsed = json.loads(item.strip())
                    if isinstance(item_parsed, dict):
                        item = item_parsed
                except json.JSONDecodeError:
                    pass
            if isinstance(item, dict):
                if "task_id" in item:
                    result.append(str(item["task_id"]))
                elif "id" in item:
                    result.append(str(item["id"]))
                else:
                    result.append(str(item))
            elif item is not None:
                result.append(str(item))
        return result
    return value


class TaskToCreate(ToolArgumentsModel):
    subject: str = Field(
        ..., min_length=1, description="Task title, concise and action-oriented."
    )
    description: str = Field(
        default="", description="Optional detailed description for the task."
    )
    depend_on: list[str] = Field(
        default_factory=list,
        description=(
            "Dependencies for this task. Use an existing task ID or the subject of "
            "another task in the same CreateTasks batch (mapped to its new ID)."
        ),
    )
    status: Literal["pending", "completed"] = Field(
        default="pending", description="Initial task status."
    )

    @field_validator("subject")
    @classmethod
    def strip_subject(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("subject must not be empty")
        return value

    @field_validator("depend_on", mode="before")
    @classmethod
    def parse_stringified_deps(cls, value: Any) -> Any:
        return _parse_depend_on_value(value)


class CreateTasks(ToolArgumentsModel):
    """
    Create one or more new tasks in the topology plan.

    CONSTRAINTS:
    - `tasks` must contain at least one task.
    - Each `subject` is required and cannot be empty.
    - Tasks created in the same batch do not have IDs yet; do NOT invent or guess IDs
      for them in `depend_on`.
    - `depend_on` may reference an existing task ID, or the `subject` of another task
      in this same CreateTasks batch (mapped to its newly assigned ID).
    - Recommended: create tasks first, then call UpdateTasks to set or adjust dependencies.
    - MUST NOT create tasks that edit the same file without topology ordering.
    """

    tasks: list[TaskToCreate] = Field(
        ..., min_length=1, description="Tasks to create. task_id values are auto-generated."
    )


class TaskUpdate(ToolArgumentsModel):
    task_id: str = Field(..., min_length=1, description="Target task ID.")
    subject: str | None = Field(
        default=None, min_length=1, description="New task title, if changing."
    )
    description: str | None = Field(
        default=None, description="New detailed description, if changing."
    )
    status: Literal["pending", "completed"] | None = Field(
        default=None, description="New status, if changing."
    )
    depend_on: list[str] | None = Field(
        default=None,
        description="New full dependency ID list, if changing.",
    )

    @field_validator("task_id")
    @classmethod
    def strip_task_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("task_id must not be empty")
        return value

    @field_validator("subject")
    @classmethod
    def strip_optional_subject(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("subject must not be empty")
        return value

    @field_validator("depend_on", mode="before")
    @classmethod
    def parse_stringified_deps(cls, value: Any) -> Any:
        if value is None:
            return None
        return _parse_depend_on_value(value)

    @model_validator(mode="after")
    def require_at_least_one_change(self) -> "TaskUpdate":
        if (
            self.subject is None
            and self.description is None
            and self.status is None
            and self.depend_on is None
        ):
            raise ValueError(
                "must change at least one of subject, description, status, depend_on"
            )
        return self


class UpdateTasks(ToolArgumentsModel):
    """
    Update one or more tasks atomically.
    Each item must exist, occur only once, and change at least one of:
    subject, description, status, depend_on.
    """

    tasks: list[TaskUpdate] = Field(
        ..., min_length=1, description="Task updates."
    )


class DeleteTasks(ToolArgumentsModel):
    """
    Delete one or more explicitly listed tasks by ID.

    CONSTRAINTS:
    - `task_ids` must contain at least one existing task ID.
    - No automatic cascade: if a remaining task depends on a deleted task, the
      entire call fails and lists the blocking tasks.
    - Include every dependent task you want to delete in `task_ids` explicitly.
    - To delete all tasks, pass all task IDs from GetTasks explicitly.
    """

    task_ids: list[str] = Field(
        ...,
        min_length=1,
        description=(
            "Task IDs to delete explicitly. If another remaining task depends on any "
            "of them, the call fails; add those dependent task IDs explicitly too."
        ),
    )


class GetTasks(ToolArgumentsModel):
    """
    Read the current task plan.

    - Default (`runnable_only=false`): returns the full task table with summary,
      columns, and all rows.
    - `runnable_only=true`: returns only the current runnable frontier: pending tasks
      whose dependencies are all completed.
    """

    runnable_only: bool = Field(
        default=False,
        description="If true, return only currently runnable tasks.",
    )


class TaskManager:
    """
    Agent-facing topology task manager.
    Write APIs:
      1) create_tasks
      2) update_tasks
      3) delete_tasks
      4) get_task
    Manager APIs:
      5) get_tasks
      6) get_runnable_tasks
      7) get_task_table
    """

    def __init__(
            self,
            conversation_root: Path | None = None,
            conversation_id: str | None = None,
            data: dict[str, Any] | None = None,
    ):
        self.conversation_root = conversation_root
        self.conversation_id = conversation_id
        self.path = conversation_root / TASK_PLAN_FILE if conversation_root is not None else None
        self.persist = True
        if data is not None:
            self._validate_loaded_data(data, conversation_id)
            self._data: dict[str, Any] = data
            self._validate_topology()
            return
        self._data = {
            "schema_version": SCHEMA_VERSION,
            "conversation_id": conversation_id,
            "epic_id": uuid.uuid4().hex[:8],
            "next_id": 1,
            "tasks": {},
        }

    def _save(self) -> None:
        if not self.persist:
            render_task_pane()
            return
        self._validate_storage_path()
        path = self.path
        if path is None:
            raise RuntimeError("No active conversation for TaskManager")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        temporary.replace(path)
        render_task_pane()

    def _validate_storage_path(self) -> None:
        if self.path is None or self.conversation_root is None or self.conversation_id is None:
            raise RuntimeError("No active conversation for TaskManager")
        if (
            self.conversation_root.name != self.conversation_id
            or self.conversation_root.is_symlink()
            or self.path.is_symlink()
            or self.path.parent.resolve() != self.conversation_root.resolve()
        ):
            raise RuntimeError("Invalid TaskManager storage path")

    @classmethod
    def _validate_loaded_data(cls, data: dict[str, Any], conversation_id: str | None) -> None:
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported task plan schema")
        if data.get("conversation_id") != conversation_id:
            raise ValueError("Task plan conversation ID mismatch")
        if not isinstance(data.get("epic_id"), str) or not data["epic_id"]:
            raise ValueError("Invalid task plan epic_id")
        if not isinstance(data.get("next_id"), int) or data["next_id"] < 1:
            raise ValueError("Invalid task plan next_id")
        tasks = data.get("tasks")
        if not isinstance(tasks, dict):
            raise ValueError("Invalid task plan tasks")
        numeric_ids = []
        for task_id, task in tasks.items():
            if (
                not isinstance(task_id, str)
                or not task_id.isdigit()
                or int(task_id) < 1
                or not isinstance(task, dict)
                or task.get("id") != task_id
            ):
                raise ValueError("Invalid task plan task identity")
            numeric_ids.append(int(task_id))
            if not isinstance(task.get("subject"), str) or not task["subject"].strip():
                raise ValueError(f"Invalid task subject: {task_id}")
            if not isinstance(task.get("description"), str):
                raise ValueError(f"Invalid task description: {task_id}")
            if task.get("status") not in VALID_STATUS:
                raise ValueError(f"Invalid task status: {task_id}")
            depend_on = task.get("depend_on")
            if not isinstance(depend_on, list) or not all(isinstance(dep, str) for dep in depend_on):
                raise ValueError(f"Invalid task dependencies: {task_id}")
            if any(dep not in tasks for dep in depend_on):
                raise ValueError(f"Task dependencies not found: {task_id}")
        if numeric_ids and data["next_id"] <= max(numeric_ids):
            raise ValueError("Invalid task plan next_id")

    @staticmethod
    def _id_str(task_id: str | int) -> str:
        return str(task_id)

    @staticmethod
    def _id_sort_key(task_id: str) -> tuple[int, str]:
        return (0, f"{int(task_id):020d}") if task_id.isdigit() else (1, task_id)

    def _ensure_task_exists(self, task_id: str | int) -> str:
        tid = self._id_str(task_id)
        if tid not in self._data["tasks"]:
            raise ValueError(f"Task {task_id} not found")
        return tid

    def _available_ids_text(self) -> str:
        ids = sorted(self._data["tasks"].keys(), key=self._id_sort_key)
        return ", ".join(ids) if ids else "(none)"

    def _task(self, task_id: str | int) -> dict[str, Any]:
        return self._data["tasks"][self._ensure_task_exists(task_id)]

    def _validate_status(self, status: str) -> None:
        if status not in VALID_STATUS:
            raise ValueError(
                f"Invalid status '{status}', must be one of {sorted(VALID_STATUS)}"
            )

    def _active_task_ids(self) -> set[str]:
        return {
            tid
            for tid, task in self._data["tasks"].items()
            if task["status"] != "completed"
        }

    def _validate_topology(self) -> None:
        """
        Validate DAG among active tasks.
        Completed tasks are excluded from topology calculation.
        """
        tasks = self._data["tasks"]
        active = self._active_task_ids()

        # Check for self-dependency
        for tid in active:
            if tid in tasks[tid].get("depend_on", []):
                raise ValueError(f"task '{tid}' cannot depend on itself")

        indegree = dict.fromkeys(active, 0)
        graph: dict[str, list[str]] = defaultdict(list)
        for tid in active:
            for dep in tasks[tid].get("depend_on", []):
                if dep in active:
                    graph[dep].append(tid)
                    indegree[tid] += 1

        q = deque(
            sorted(
                [tid for tid, deg in indegree.items() if deg == 0],
                key=self._id_sort_key,
            )
        )
        visited = 0
        while q:
            cur = q.popleft()
            visited += 1
            for nxt in graph.get(cur, []):
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    q.append(nxt)

        if visited != len(active):
            cycle_nodes = sorted(
                [tid for tid, deg in indegree.items() if deg > 0], key=self._id_sort_key
            )
            raise ValueError(
                f"dependency cycle detected among active tasks: {cycle_nodes}"
            )

    def _validate_completed_dependencies(self) -> None:
        tasks = self._data["tasks"]
        for tid in sorted(tasks.keys(), key=self._id_sort_key):
            task = tasks[tid]
            if task["status"] != "completed":
                continue
            incomplete = [
                dep
                for dep in task.get("depend_on", [])
                if dep in tasks and tasks[dep]["status"] != "completed"
            ]
            if incomplete:
                deps_text = ", ".join(repr(dep) for dep in incomplete)
                raise ValueError(
                    f"cannot complete task '{tid}': dependencies {deps_text} are not completed"
                )

    # -------- Per-task APIs --------
    def create_tasks(self, tasks: Any, **kwargs) -> list[dict[str, Any]]:
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("CreateTasks: tasks must contain at least one task.")
        try:
            validated_tasks = CreateTasks.model_validate({"tasks": tasks}).tasks
        except Exception as exc:
            raise ValueError(f"CreateTasks: invalid arguments: {exc}") from exc

        next_id = self._data["next_id"]
        existing_ids = set(self._data["tasks"].keys())
        batch_ids = [
            str(next_id + offset) for offset in range(len(validated_tasks))
        ]
        batch_subjects: dict[str, list[str]] = defaultdict(list)
        for item, task_id in zip(validated_tasks, batch_ids, strict=True):
            batch_subjects[item.subject].append(task_id)

        prepared_tasks: list[dict[str, Any]] = []
        for item, task_id in zip(validated_tasks, batch_ids, strict=True):
            subject = item.subject.strip()
            dep_ids: list[str] = []
            for raw_dep in item.depend_on:
                dep = str(raw_dep).strip()
                if not dep:
                    raise ValueError(
                        f"CreateTasks: task '{subject}' has an empty dependency ID."
                    )
                if dep in existing_ids:
                    resolved_dep = dep
                elif dep in batch_subjects:
                    matches = batch_subjects[dep]
                    if len(matches) > 1:
                        raise ValueError(
                            f"CreateTasks: depend_on '{dep}' for task '{subject}' "
                            "matches multiple tasks in this batch. Use unique subjects "
                            "or create tasks first, then use UpdateTasks to set dependencies."
                        )
                    resolved_dep = matches[0]
                else:
                    raise ValueError(
                        f"CreateTasks: task '{subject}' depends on unknown task "
                        f"'{dep}'. Use an existing task ID or the subject of another "
                        "task in the same CreateTasks batch; create tasks first and "
                        "use UpdateTasks if unsure."
                    )
                if resolved_dep == task_id:
                    raise ValueError(
                        f"CreateTasks: task '{subject}' cannot depend on itself."
                    )
                dep_ids.append(resolved_dep)
            prepared_tasks.append({
                "id": task_id,
                "subject": subject,
                "description": item.description,
                "status": item.status,
                "depend_on": sorted(set(dep_ids), key=self._id_sort_key),
            })

        for task in prepared_tasks:
            self._data["tasks"][task["id"]] = task
        self._data["next_id"] = next_id + len(prepared_tasks)

        try:
            self._validate_topology()
            self._validate_completed_dependencies()
        except ValueError as exc:
            for task in prepared_tasks:
                self._data["tasks"].pop(task["id"], None)
            self._data["next_id"] = next_id
            raise ValueError(f"CreateTasks: {exc}") from exc

        self._save()
        return [copy.deepcopy(self._data["tasks"][task["id"]]) for task in prepared_tasks]

    def update_tasks(self, tasks: Any, **kwargs) -> list[dict[str, Any]]:
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("UpdateTasks: tasks must contain at least one update.")
        try:
            updates = UpdateTasks.model_validate({"tasks": tasks}).tasks
        except Exception as exc:
            raise ValueError(f"UpdateTasks: invalid arguments: {exc}") from exc

        task_ids = [item.task_id for item in updates]
        seen_ids: set[str] = set()
        for task_id in task_ids:
            if task_id in seen_ids:
                raise ValueError(
                    f"UpdateTasks: task_id '{task_id}' appears more than once in this call."
                )
            seen_ids.add(task_id)
        missing = [tid for tid in task_ids if tid not in self._data["tasks"]]
        if missing:
            missing_text = ", ".join(repr(tid) for tid in missing)
            raise ValueError(
                f"UpdateTasks: task ID(s) {missing_text} not found. "
                f"Available task IDs: {self._available_ids_text()}."
            )

        old_state = {
            task_id: copy.deepcopy(self._data["tasks"][task_id])
            for task_id in task_ids
        }
        try:
            for item, task_id in zip(updates, task_ids, strict=True):
                task = self._data["tasks"][task_id]
                if item.subject is not None:
                    task["subject"] = item.subject.strip()
                if item.description is not None:
                    task["description"] = item.description
                if item.status is not None:
                    self._validate_status(item.status)
                    task["status"] = item.status
                if item.depend_on is not None:
                    dep_ids: list[str] = []
                    for raw_dep in item.depend_on:
                        dep = str(raw_dep).strip()
                        if not dep:
                            raise ValueError(
                                f"UpdateTasks: task '{task_id}' has an empty dependency ID."
                            )
                        if dep not in self._data["tasks"]:
                            raise ValueError(
                                f"UpdateTasks: task '{task_id}' depends on unknown task "
                                f"'{dep}'. Available task IDs: {self._available_ids_text()}."
                            )
                        if dep == task_id:
                            raise ValueError(
                                f"UpdateTasks: task '{task_id}' cannot depend on itself."
                            )
                        dep_ids.append(dep)
                    task["depend_on"] = sorted(
                        set(dep_ids), key=self._id_sort_key
                    )
            self._validate_topology()
            self._validate_completed_dependencies()
        except ValueError as exc:
            for task_id, old_task in old_state.items():
                self._data["tasks"][task_id] = old_task
            message = str(exc)
            if message.startswith("UpdateTasks:"):
                raise
            raise ValueError(f"UpdateTasks: {message}") from exc

        self._save()
        return [
            copy.deepcopy(self._data["tasks"][task_id]) for task_id in task_ids
        ]

    def delete_tasks(self, task_ids: Any, **kwargs) -> dict[str, Any]:
        if not isinstance(task_ids, list) or not task_ids:
            raise ValueError(
                "DeleteTasks: task_ids must contain at least one task ID."
            )
        try:
            validated_ids = DeleteTasks.model_validate(
                {"task_ids": task_ids}
            ).task_ids
        except Exception as exc:
            raise ValueError(f"DeleteTasks: invalid arguments: {exc}") from exc

        normalized: list[str] = []
        seen_ids: set[str] = set()
        for raw_id in validated_ids:
            task_id = str(raw_id).strip()
            if not task_id:
                raise ValueError(
                    "DeleteTasks: task_ids must not contain empty task IDs."
                )
            if task_id in seen_ids:
                raise ValueError(
                    f"DeleteTasks: task_id '{task_id}' appears more than once in this call."
                )
            seen_ids.add(task_id)
            normalized.append(task_id)

        missing = [tid for tid in normalized if tid not in self._data["tasks"]]
        if missing:
            if len(missing) == 1:
                missing_text = f"task '{missing[0]}' not found"
            else:
                missing_text = (
                    "tasks "
                    + ", ".join(repr(tid) for tid in missing)
                    + " not found"
                )
            raise ValueError(
                f"DeleteTasks: {missing_text}. "
                f"Available task IDs: {self._available_ids_text()}."
            )

        deleted_set = set(normalized)
        tasks = self._data["tasks"]
        direct_missing: dict[str, list[str]] = {}
        for tid, task in tasks.items():
            if tid in deleted_set:
                continue
            missing_deps = [
                dep
                for dep in task.get("depend_on", [])
                if dep in deleted_set
            ]
            if missing_deps:
                direct_missing[tid] = missing_deps
        blocking = set(direct_missing)
        changed = True
        while changed:
            changed = False
            for tid, task in tasks.items():
                if tid in deleted_set or tid in blocking:
                    continue
                if any(dep in blocking for dep in task.get("depend_on", [])):
                    blocking.add(tid)
                    changed = True
        if blocking:
            details = []
            for tid in sorted(blocking, key=self._id_sort_key):
                task = tasks[tid]
                deps = [
                    dep
                    for dep in task.get("depend_on", [])
                    if dep in deleted_set or dep in blocking
                ]
                deps_text = ", ".join(repr(dep) for dep in deps)
                details.append(
                    f"task '{tid}' ({task.get('subject', '')}) depends on {deps_text}"
                )
            requested_text = ", ".join(repr(tid) for tid in normalized)
            raise ValueError(
                f"DeleteTasks: cannot delete task(s) {requested_text}; remaining "
                f"task(s) would have missing dependencies: {'; '.join(details)}. "
                "Include all dependent tasks in task_ids explicitly; no automatic "
                "cascade is performed."
            )

        removed = {tid: self._data["tasks"].pop(tid) for tid in normalized}
        try:
            self._validate_topology()
            self._validate_completed_dependencies()
        except ValueError as exc:
            self._data["tasks"].update(removed)
            raise ValueError(f"DeleteTasks: {exc}") from exc

        self._save()
        return {"deleted_ids": normalized}

    def get_task(self, task_id: str | int, **kwargs) -> dict[str, Any]:
        return self._task(task_id)

    # -------- Manager APIs --------
    def get_runnable_tasks(self, **kwargs) -> list[dict[str, Any]]:
        tasks = self._data["tasks"]
        runnable = []
        for _, task in tasks.items():
            if task["status"] != "pending":
                continue
            if all(
                    dep in tasks and tasks[dep]["status"] == "completed"
                    for dep in task.get("depend_on", [])
            ):
                runnable.append(task)
        return sorted(runnable, key=lambda t: self._id_sort_key(t["id"]))

    def get_task_table(self, **kwargs) -> dict[str, Any]:
        tasks = sorted(
            self._data["tasks"].values(), key=lambda t: self._id_sort_key(t["id"])
        )
        runnable_ids = {t["id"] for t in self.get_runnable_tasks()}
        status_count = {"pending": 0, "completed": 0}
        rows = []
        for t in tasks:
            status = t["status"]
            if status in status_count:
                status_count[status] += 1
            rows.append(
                {
                    "id": t["id"],
                    "subject": t["subject"],
                    "status": status,
                    "depend_on": t.get("depend_on", []),
                    "is_runnable": t["id"] in runnable_ids,
                    "description": t.get("description", ""),
                }
            )

        return {
            "summary": {
                "epic_id": self._data["epic_id"],
                "total": len(tasks),
                "pending": status_count["pending"],
                "completed": status_count["completed"],
                "runnable_count": len(runnable_ids),
            },
            "columns": [
                "id",
                "subject",
                "status",
                "depend_on",
                "is_runnable",
                "description",
            ],
            "rows": rows,
        }

    def get_tasks(
        self,
        runnable_only: bool = False,
        **kwargs,
    ) -> list[dict[str, Any]] | dict[str, Any]:
        if runnable_only:
            return self.get_runnable_tasks()
        return self.get_task_table()


def render_task_pane() -> None:
    from system.tui_proxies import post_tui
    from system.tui_types import TuiRegion

    task_table = TASK_MANAGER.get_task_table()
    summary = task_table.get("summary", {})
    rows = task_table.get("rows", [])
    rows_by_id = {row["id"]: row for row in rows}
    post_tui(TuiRegion.TASK, "", clear=True)

    if not rows:
        post_tui(TuiRegion.TASK, Text("当前任务计划为空。", style="bold yellow"))
        return

    completed = summary.get("completed", 0)
    total = summary.get("total", len(rows))
    pending = summary.get("pending", 0)
    runnable = summary.get("runnable_count", 0)
    blocked = max(int(pending) - int(runnable), 0)

    text = Text()
    text.append("当前任务计划\n", style="bold cyan")
    text.append(f"✓ {completed}/{total} completed", style="green")
    text.append(" · ")
    text.append(f"▶ {runnable} runnable", style="yellow")
    text.append(" · ")
    text.append(f"□ {blocked} blocked\n\n", style="#aaaaaa")

    for row in rows:
        if row["status"] == "completed":
            icon = "✓"
            style = "green"
        elif row.get("is_runnable"):
            icon = "▶"
            style = "yellow"
        else:
            icon = "□"
            style = "#aaaaaa"
        text.append(f"{icon} {row['id']} ", style=style)
        text.append(str(row["subject"]))
        text.append("\n")

        depend_on = row.get("depend_on", [])
        if depend_on:
            waiting_deps = [
                dep_id for dep_id in depend_on
                if rows_by_id.get(dep_id, {}).get("status") != "completed"
            ]
            label = "waits" if waiting_deps else "deps"
            text.append(f"  {label}: ", style="#aaaaaa")
            for index, dep_id in enumerate(depend_on):
                if index:
                    text.append(" · ", style="#aaaaaa")
                dep_completed = rows_by_id.get(dep_id, {}).get("status") == "completed"
                dep_icon = "✓" if dep_completed else "□"
                dep_style = "green" if dep_completed else "#aaaaaa"
                text.append(f"{dep_icon} {dep_id}", style=dep_style)
            text.append("\n")

    post_tui(TuiRegion.TASK, text)


TASK_MANAGER = TaskManager()



def activate_conversation(
        conversation_root: Path,
        conversation_id: str,
        data: dict[str, Any] | None = None,
) -> None:
    global TASK_MANAGER
    TASK_MANAGER = TaskManager(conversation_root, conversation_id, data)
    render_task_pane()



def refresh_workspace_paths() -> None:
    global TASK_MANAGER
    TASK_MANAGER = TaskManager()
    render_task_pane()


TOOLS, TASK_MANAGER_TOOL_MODELS = build_tool_definitions(
    CreateTasks,
    UpdateTasks,
    DeleteTasks,
    GetTasks,
)


TASK_MANAGER_NAMESPACE = {
    "type": "namespace",
    "name": "TaskManager",
    "description": (
        "Task topology planning and execution state tools. "
        "Recommended flow: CreateTasks -> UpdateTasks -> GetTasks(runnable_only=true) -> DelegateTasks "
        "(DelegateTasks lives in Team tools and should only receive runnable task IDs). "
        "Use existing task IDs or subjects of tasks in the same CreateTasks batch in depend_on; "
        "never invent IDs for tasks that do not exist yet. "
        "MUST NOT put tasks that edit the same file in the same batch — if multiple tasks need to edit the same file, "
        "establish explicit topology dependencies (via depend_on) so they execute sequentially."
    ),
    "tools": TOOLS,
}

TASK_MANAGER_TOOLS = [
    TASK_MANAGER_NAMESPACE,
]

# Lazy lookup — resolve TASK_MANAGER at call time so that replacing the
# module-level instance (e.g. when a title becomes available) is picked up.
TASK_MANAGER_TOOLS_HANDLERS = {
    "CreateTasks": lambda **kw: TASK_MANAGER.create_tasks(**kw),
    "UpdateTasks": lambda **kw: TASK_MANAGER.update_tasks(**kw),
    "DeleteTasks": lambda **kw: TASK_MANAGER.delete_tasks(**kw),
    "GetTasks": lambda **kw: TASK_MANAGER.get_tasks(**kw),
}
