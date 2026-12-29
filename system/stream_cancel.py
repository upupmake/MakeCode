"""
流式输出取消模块。

在 LLM 流式响应期间，通过 TUI Ctrl+C 或 Escape 设置取消信号，
通知流式生成器中断。
"""

import asyncio
import contextlib
import threading

from system.tui_proxies import post_tui
from system.tui_types import TuiRegion

_cancel_requested = False
_response_active = False
_response_task = None
_response_task_lock = threading.Lock()
_terminal_active_count = 0
_terminal_cancel_event = threading.Event()
_terminal_lock = threading.Lock()
_cancel_available_callbacks: list = []
_active_turn_id: str | None = None
_active_turn_lock = threading.RLock()


def _notify_cancel_available_changed() -> None:
    for callback in list(_cancel_available_callbacks):
        callback()


def add_cancel_available_callback(callback) -> None:
    if callback not in _cancel_available_callbacks:
        _cancel_available_callbacks.append(callback)


def remove_cancel_available_callback(callback) -> None:
    with contextlib.suppress(ValueError):
        _cancel_available_callbacks.remove(callback)


def register_response_task(task: asyncio.Task) -> None:
    """注册当前流式响应任务，便于从其他线程立即取消。"""
    global _response_task
    with _response_task_lock:
        _response_task = task
    if _cancel_requested:
        _request_response_task_cancel()


def unregister_response_task(task: asyncio.Task) -> None:
    global _response_task
    with _response_task_lock:
        if _response_task is task:
            _response_task = None


def _request_response_task_cancel() -> None:
    with _response_task_lock:
        task = _response_task
    if task is None or task.done():
        return
    with contextlib.suppress(RuntimeError):
        task.get_loop().call_soon_threadsafe(task.cancel)


def cancel_current_response():
    global _cancel_requested
    response_active = _response_active
    if response_active:
        _cancel_requested = True
        _request_response_task_cancel()
    with _terminal_lock:
        terminal_active = _terminal_active_count > 0
        if terminal_active:
            _terminal_cancel_event.set()
    if response_active:
        post_tui(TuiRegion.STATUS, "⚠️ 已取消当前响应")
        return True
    if terminal_active:
        post_tui(TuiRegion.STATUS, "⚠️ 已取消当前终端命令")
        return True
    return False


def start_terminal_command() -> None:
    global _terminal_active_count
    with _terminal_lock:
        if _terminal_active_count == 0:
            _terminal_cancel_event.clear()
        _terminal_active_count += 1
    _notify_cancel_available_changed()


def stop_terminal_command() -> None:
    global _terminal_active_count
    with _terminal_lock:
        _terminal_active_count = max(_terminal_active_count - 1, 0)
        if _terminal_active_count == 0:
            _terminal_cancel_event.clear()
    _notify_cancel_available_changed()


def is_terminal_cancelled() -> bool:
    return _terminal_cancel_event.is_set()


def set_active_turn_id(turn_id: str | None) -> None:
    global _active_turn_id
    with _active_turn_lock:
        _active_turn_id = turn_id


def clear_active_turn_id(turn_id: str | None = None) -> None:
    global _active_turn_id
    with _active_turn_lock:
        if turn_id is None or _active_turn_id == turn_id:
            _active_turn_id = None


def get_active_turn_id() -> str | None:
    with _active_turn_lock:
        return _active_turn_id


def start_cancel_listener():
    """启动取消监听。在流式输出前调用。"""
    global _cancel_requested, _response_active, _response_task
    _cancel_requested = False
    _response_active = True
    with _response_task_lock:
        _response_task = None
    _notify_cancel_available_changed()


def stop_cancel_listener():
    """停止取消监听并清除本次响应的取消信号。"""
    global _cancel_requested, _response_active, _response_task
    _response_active = False
    _cancel_requested = False
    with _response_task_lock:
        _response_task = None
    _notify_cancel_available_changed()


def is_cancelled() -> bool:
    """检查是否已被取消。"""
    return _cancel_requested


def is_cancel_available() -> bool:
    """是否存在可以被 Ctrl+C 或 Escape 取消的响应或终端命令。"""
    if _response_active:
        return True
    with _terminal_lock:
        return _terminal_active_count > 0


def reset_cancel():
    """重置取消标志。"""
    global _cancel_requested, _terminal_active_count, _response_active, _response_task
    _cancel_requested = False
    _response_active = False
    clear_active_turn_id()
    with _response_task_lock:
        _response_task = None
    with _terminal_lock:
        _terminal_active_count = 0
        _terminal_cancel_event.clear()
    _notify_cancel_available_changed()
