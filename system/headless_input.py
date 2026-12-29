"""Line-delimited JSON input loop for persistent headless sessions."""

from __future__ import annotations

import asyncio
import contextlib
import json
import mimetypes
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from system.agent_runtime import AgentRuntime, TurnResult
from system.headless_ask import AskUserChannel
from system.models import get_current_message_format
from system.output_sinks import StreamJsonWriter
from system.stream_cancel import (
    cancel_current_response,
    start_cancel_listener,
    stop_cancel_listener,
)
from utils import paths
from utils.skills import SkillInvocationError
from utils.vision import (
    SUPPORTED_IMAGE_TYPES,
    image_input_limits,
    image_media_type_from_bytes,
    store_image_bytes_attachment,
)

_EOF = object()


def _load_stream_image(
    block: dict[str, Any],
    index: int,
    max_image_bytes: int,
) -> dict[str, Any]:
    raw_path = block.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"第 {index} 张图片缺少有效的 path。")
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = paths.workdir() / candidate
    if candidate.is_symlink():
        raise ValueError(f"第 {index} 张图片路径不能是符号链接: {raw_path}")
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError):
        raise ValueError(f"第 {index} 张图片文件不存在: {raw_path}") from None
    if not resolved.is_file():
        raise ValueError(f"第 {index} 张图片路径不是普通文件: {raw_path}")
    try:
        size = resolved.stat().st_size
    except OSError as exc:
        raise ValueError(f"第 {index} 张图片无法读取: {raw_path}") from exc
    if size <= 0:
        raise ValueError(f"第 {index} 张图片文件为空: {raw_path}")
    if size > max_image_bytes:
        raise ValueError(
            f"第 {index} 张图片超过单图上限 {max_image_bytes} 字节: {raw_path}"
        )
    try:
        data = resolved.read_bytes()
    except OSError as exc:
        raise ValueError(f"第 {index} 张图片无法读取: {raw_path}") from exc
    if len(data) > max_image_bytes:
        raise ValueError(
            f"第 {index} 张图片超过单图上限 {max_image_bytes} 字节: {raw_path}"
        )
    actual_media_type = image_media_type_from_bytes(data)
    if actual_media_type not in SUPPORTED_IMAGE_TYPES:
        raise ValueError(
            f"第 {index} 张图片格式不受支持（仅支持 gif/jpeg/png/webp）: {raw_path}"
        )
    declared_media_type = block.get("media_type")
    if declared_media_type is not None:
        if (
            not isinstance(declared_media_type, str)
            or declared_media_type not in SUPPORTED_IMAGE_TYPES
        ):
            raise ValueError(
                f"第 {index} 张图片的 media_type 无效: {declared_media_type!r}"
            )
        if declared_media_type != actual_media_type:
            raise ValueError(
                f"第 {index} 张图片的 media_type 与实际图片类型不一致: {raw_path}"
            )
    raw_filename = block.get("filename")
    if raw_filename is None:
        filename = Path(raw_path).name
    elif isinstance(raw_filename, str):
        filename = raw_filename
    else:
        raise ValueError(f"第 {index} 张图片的 filename 无效: {raw_filename!r}")
    if (
        not filename
        or not filename.strip()
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or Path(filename).name != filename
    ):
        raise ValueError(f"第 {index} 张图片的 filename 无效: {filename!r}")
    guessed_media_type, _ = mimetypes.guess_type(filename)
    if guessed_media_type != actual_media_type:
        raise ValueError(
            f"第 {index} 张图片的文件扩展名与图片类型不一致: {filename}"
        )
    return {
        "filename": filename,
        "media_type": actual_media_type,
        "data": data,
    }


def _parse_user_content(message: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    content = message.get("content")
    if isinstance(content, str):
        return content.strip(), []
    if not isinstance(content, list):
        return "", []
    text_parts: list[str] = []
    images: list[dict[str, Any]] = []
    total_bytes = 0
    max_count, max_image_bytes, max_total_bytes = image_input_limits(
        get_current_message_format()
    )
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text")
            if isinstance(text, str) and text:
                text_parts.append(text)
        elif block_type == "image":
            if len(images) >= max_count:
                raise ValueError(f"单条消息最多支持 {max_count} 张图片。")
            image = _load_stream_image(block, len(images) + 1, max_image_bytes)
            total_bytes += len(image["data"])
            if total_bytes > max_total_bytes:
                raise ValueError(
                    f"单条消息图片总大小超过上限 {max_total_bytes} 字节。"
                )
            images.append(image)
    return "\n".join(text_parts).strip(), images


class StreamJsonInputLoop:
    def __init__(
        self,
        runtime: AgentRuntime,
        writer: StreamJsonWriter | None,
        *,
        replay_user_messages: bool = False,
        stop_event: asyncio.Event | None = None,
        write_result: Callable[[TurnResult], int] | None = None,
        ask_channel: AskUserChannel | None = None,
        status_provider: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.runtime = runtime
        self.writer = writer
        self.replay_user_messages = replay_user_messages
        self.stop_event = stop_event
        self._write_result = write_result
        self.ask_channel = ask_channel
        self.status_provider = status_provider
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None

    async def run(self) -> int:
        self._loop = asyncio.get_running_loop()
        threading.Thread(target=self._read_stdin, daemon=True).start()
        exit_code = 0
        while True:
            message = await self._next_message()
            if message is _EOF or message is None:
                return exit_code
            if self.stop_event is not None and self.stop_event.is_set():
                return exit_code
            raw_message = message
            raw_skill_name = message.get("load_skill")
            skill_name = raw_skill_name if isinstance(raw_skill_name, str) else None
            try:
                query, image_inputs = _parse_user_content(message)
                image_blocks = self._store_user_images(image_inputs)
            except ValueError as exc:
                self._emit_error(str(exc))
                continue
            if not query and not image_blocks and skill_name is None:
                self._emit_error("用户消息没有可用的文本或图片内容。")
                continue
            if self.replay_user_messages and self.writer is not None:
                self.writer.write_user_message(raw_message)
            start_cancel_listener()
            try:
                if self.stop_event is not None and self.stop_event.is_set():
                    return exit_code
                if skill_name is None:
                    result = await self._run_turn(query, images=image_blocks)
                else:
                    try:
                        result = await self._run_turn(
                            query,
                            skill_name=skill_name,
                            images=image_blocks,
                        )
                    except SkillInvocationError:
                        result = await self._run_turn(
                            f"The skill '{skill_name}' was not loaded successfully."
                            f"\n\n{query}",
                            images=image_blocks,
                        )
            finally:
                stop_cancel_listener()
            turn_exit_code = self._emit_result(result)
            if turn_exit_code != 0:
                exit_code = turn_exit_code

    async def _run_turn(
        self,
        query: str,
        *,
        skill_name: str | None = None,
        images: list[dict[str, Any]] | None = None,
    ) -> TurnResult:
        kwargs: dict[str, Any] = {}
        if skill_name is not None:
            kwargs["skill_name"] = skill_name
        if images:
            kwargs["images"] = images
        return await self.runtime.run_turn(query, **kwargs)

    def _store_user_images(
        self,
        images: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not images:
            return []
        store = getattr(self.runtime, "store", None)
        if store is None:
            raise ValueError("当前会话无法保存图片附件。")
        root = getattr(store, "active_root", None)
        if root is None:
            try:
                root = store.ensure_active().parent
            except Exception as exc:
                raise ValueError(f"当前会话无法保存图片附件: {exc}") from exc
        return [
            store_image_bytes_attachment(
                root,
                image["data"],
                image["filename"],
                image["media_type"],
            )
            for image in images
        ]

    def _emit_result(self, result: TurnResult) -> int:
        if self.writer is not None:
            self.writer.write_result(result)
            return 0 if not result.is_error else 1
        if self._write_result is not None:
            return self._write_result(result)
        return 1

    def _emit_error(self, message: str) -> None:
        if self.writer is not None:
            self.writer.write(
                {
                    "type": "error",
                    "error": message,
                    "session_id": self.writer.session_id,
                }
            )
        else:
            print(f"MakeCode: {message}", file=sys.stderr)

    async def _next_message(self) -> Any:
        if self.stop_event is not None and self.stop_event.is_set():
            return None
        queue_task = asyncio.create_task(self._queue.get())
        if self.stop_event is None:
            return await queue_task
        stop_task = asyncio.create_task(self.stop_event.wait())
        done, pending = await asyncio.wait(
            {queue_task, stop_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        if stop_task in done and stop_task.result():
            return None
        return queue_task.result()

    def _read_stdin(self) -> None:
        while True:
            line = sys.stdin.readline()
            if line == "":
                if self.ask_channel is not None:
                    self.ask_channel.close()
                self._put(_EOF)
                return
            if self.ask_channel is not None and self.ask_channel.handle_line(line):
                continue
            line = line.strip()
            if not line:
                continue
            kind, payload = self._parse_line(line)
            if kind == "control":
                if payload == "interrupt":
                    cancel_current_response()
                continue
            if kind == "control_response":
                continue
            if kind == "status":
                self._emit_status(payload)
                continue
            if kind == "notification":
                self._notify(payload)
                continue
            if kind == "error":
                self._emit_error(payload)
                continue
            self._put(payload)

    def _put(self, item: Any) -> None:
        loop = self._loop
        if loop is None:
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._queue.put_nowait, item)

    def _notify(self, notification: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None:
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(
                self.runtime.enqueue_notification, notification
            )

    def _emit_status(self, request_id: str | None) -> None:
        # This runs in the stdin reader thread on purpose: a status query must
        # not wait for the agent turn or the event loop to become idle.
        if self.status_provider is None:
            self._emit_error("status 查询不可用。")
            return
        if self.writer is None:
            self._emit_error("status 查询需要 --output-format stream-json。")
            return
        try:
            status = self.status_provider()
        except Exception as exc:
            self._emit_error(f"读取状态失败: {exc}")
            return
        payload: dict[str, Any] = {
            **status,
            "type": "status",
            "session_id": self.writer.session_id,
        }
        if request_id is not None:
            payload["request_id"] = request_id
        self.writer.write(payload)

    @staticmethod
    def _parse_line(line: str) -> tuple[str, Any]:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            return "error", f"无效的 JSON: {exc}"
        if not isinstance(payload, dict):
            return "error", "输入消息必须是 JSON 对象。"
        message_type = payload.get("type")
        if message_type == "control":
            action = payload.get("action")
            if action == "interrupt":
                return "control", "interrupt"
            if action == "notification":
                notification = payload.get("notification")
                if not isinstance(notification, dict):
                    return "error", "control/notification 缺少有效的 notification 对象。"
                return "notification", notification
            if action == "status":
                request_id = payload.get("request_id")
                return "status", request_id if isinstance(request_id, str) else None
            return "error", f"未知 control action: {action}"
        if message_type == "control_response":
            # Stale/duplicate AskUser responses belong to an already-resolved
            # request; ignore them instead of emitting an error event.
            return "control_response", payload
        if message_type not in (None, "user"):
            return "error", f"未知消息类型: {message_type}"
        message = payload.get("message")
        if not isinstance(message, dict):
            if "content" not in payload:
                return "error", "用户消息缺少 message 或 content。"
            message = {"role": "user", "content": payload["content"]}
        load_skill = payload.get("load_skill")
        if load_skill is None:
            load_skill = message.get("load_skill")
        if load_skill is not None:
            if not isinstance(load_skill, str) or not load_skill.strip():
                return "error", "load_skill 必须是非空字符串。"
            message = {**message, "load_skill": load_skill.strip()}
        return "user", message

    @staticmethod
    def _query_text(message: dict[str, Any]) -> str:
        return _parse_user_content(message)[0]


class TextInputLoop(StreamJsonInputLoop):
    """Persistent multi-turn mode where each stdin line is one user message."""

    def __init__(
        self,
        runtime: AgentRuntime,
        write_result: Callable[[TurnResult], int],
        *,
        stop_event: asyncio.Event | None = None,
        ask_channel: AskUserChannel | None = None,
    ) -> None:
        super().__init__(
            runtime,
            None,
            stop_event=stop_event,
            ask_channel=ask_channel,
        )
        self._write_result = write_result

    async def run(self) -> int:
        self._loop = asyncio.get_running_loop()
        threading.Thread(target=self._read_stdin, daemon=True).start()
        exit_code = 0
        while True:
            message = await self._next_message()
            if message is _EOF or message is None:
                return exit_code
            if self.stop_event is not None and self.stop_event.is_set():
                return exit_code
            query = self._query_text(message)
            if not query:
                continue
            start_cancel_listener()
            try:
                if self.stop_event is not None and self.stop_event.is_set():
                    return exit_code
                result = await self.runtime.run_turn(query)
            finally:
                stop_cancel_listener()
            turn_exit_code = self._write_result(result)
            if turn_exit_code != 0:
                exit_code = turn_exit_code

    def _read_stdin(self) -> None:
        while True:
            line = sys.stdin.readline()
            if line == "":
                if self.ask_channel is not None:
                    self.ask_channel.close()
                self._put(_EOF)
                return
            if self.ask_channel is not None and self.ask_channel.handle_line(line):
                continue
            line = line.strip()
            if not line:
                continue
            self._put({"role": "user", "content": line})
