import asyncio
import inspect
import os
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path

from system import cli as cli_module

if __name__ == "__main__":
    external_cli_exit_code = cli_module.run_external_cli(sys.argv[1:])
    if external_cli_exit_code is not None:
        raise SystemExit(external_cli_exit_code)
    if cli_module.HEADLESS_OPTIONS is not None:
        try:
            from system.headless import run_headless

            headless_exit_code = run_headless(cli_module.HEADLESS_OPTIONS)
        except KeyboardInterrupt:
            headless_exit_code = 130
        raise SystemExit(headless_exit_code)


import contextlib

from pydantic import Field
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape

import utils.tasks as _tasks_module
import utils.teams as _teams_module
from init import (
    STARTUP_TERMINAL_TYPE,
    log_error_traceback,
    resolve_chosen_workdir,
    resolve_startup_workdir,
    set_workdir,
    should_prompt_for_workdir,
)
from prompts import get_orchestrator_system_prompt, get_title_generation_system_prompt
from system.clipboard import (
    clipboard_paste_text_matches_file_items,
    read_clipboard_file_items,
    read_image_from_system_clipboard,
)

# 导入命令模块
from system.commands import (
    CommandAction,
    CommandHandler,
)
from system.console_render import (
    _render_env_customization_hint,
    _render_history,
    _render_startup_banner,
    _render_token_usage,
    console,
    format_runtime_info,
    render_content_user_message,
    render_current_task_plan,
    render_current_workdir,
    render_tool_call_block,
    render_tool_progress_tail,
    render_tool_result_block,
)
from system.models import (
    get_current_message_format,
    get_current_model_config,
    get_model_manager,
)
from system.stream_render import StreamRenderer
from system.tool_progress import tool_progress_scope
from system.tool_render import tool_result_status
from system.ts_validator import init_ts_cache
from system.tui_app import (
    MakeCodeTuiApp,
    TuiRegion,
    clear_temporary_query,
    consume_temporary_query,
    enable_simple_mode,
    post_tui,
    prompt_workdir_tui,
    read_simple_input,
    refresh_status,
    refresh_token_usage,
    restore_temporary_query_to_input,
    scroll_all_panes_to_bottom,
    set_agent_loop_active,
    set_temporary_query_enabled,
)
from system.updater import AUTO_UPDATE_SUPPORTED, check_update, launch_updater
from system.window_attention import notify_turn_completed
from tools.ask_user import ASK_USER_TOOL_MODELS, ASK_USER_TOOLS, ASK_USER_TOOLS_HANDLERS
from tools.extra_tools import is_understand_image_enabled
from tools.understand_image import (
    UNDERSTAND_IMAGE_TOOL_MODELS,
    UNDERSTAND_IMAGE_TOOLS,
    UNDERSTAND_IMAGE_TOOLS_HANDLERS,
)
from tools.view_image import (
    VIEW_IMAGE_TOOL_MODELS,
    VIEW_IMAGE_TOOLS,
    VIEW_IMAGE_TOOLS_HANDLERS,
)
from utils import paths
from utils.common import (
    COMMON_TOOL_MODELS,
    COMMON_TOOLS,
    COMMON_TOOLS_HANDLERS,
    sanitize_title,
)
from utils.conversations import CONVERSATION_STORE
from utils.llm_client import (
    close_async_llm_client,
    create_current_async_llm_client,
    format_tools_for_current_model,
    normalize_usage_tokens,
)
from utils.mcp_manager import GLOBAL_MCP_MANAGER
from utils.memory import (
    MEMORY_RECALL_TOOL_MODELS,
    MEMORY_RECALL_TOOLS,
    MEMORY_RECALL_TOOLS_HANDLERS,
    MEMORY_SELF_MANAGEMENT_TOOL_MODELS,
    MEMORY_SELF_MANAGEMENT_TOOLS,
    ORCHESTRATOR_AGENT_ID,
    auto_compact,
    compact_tool_outputs,
    estimate_token_breakdown,
    estimate_tokens,
    get_active_memory_count,
    get_compaction_thresholds,
    get_context_token_limit,
    get_memory_pre_recall,
    manual_memory_update,
    partial_compact,
    prepend_recalled_memory_to_query,
    recall_long_term_memories,
)
from utils.plan_mode import (
    PLAN_MODE_ALLOWED_COMMANDS,
    PLAN_MODE_BLOCKLIST,
    is_plan_mode,
    is_plan_mode_command_allowed,
    toggle_plan_mode,
)
from utils.project_instructions import inject_project_instructions
from utils.skills import (
    SKILL_LOADER,
    SKILL_TOOL_MODELS,
    SKILL_TOOLS,
    SKILL_TOOLS_HANDLERS,
)
from utils.tasks import (
    TASK_MANAGER_TOOL_MODELS,
    TASK_MANAGER_TOOLS,
    TASK_MANAGER_TOOLS_HANDLERS,
)
from utils.teams import TEAM_TOOL_MODELS, TEAM_TOOLS, TEAM_TOOLS_HANDLERS
from utils.terminal import set_terminal_title
from utils.tool_aliases import resolve_tool_name
from utils.tool_validation import (
    ToolArgumentsModel,
    ToolArgumentValidationError,
    build_tool_definitions,
    format_tool_result_text,
    is_tool_error_output,
    merge_tool_model_registries,
    parse_tool_arguments,
    validate_builtin_tool_arguments,
)
from utils.vision import (
    IMAGE_PLACEHOLDER_PATTERN,
    image_placeholder_text,
    image_reference_marker,
    parse_image_placeholders,
    remove_image_placeholders,
    store_image_bytes_attachment,
)

STARTUP_TERMINAL_LABEL = STARTUP_TERMINAL_TYPE or "unavailable"


TEMPORARY_INSTRUCTION_START = "<makecode-temporary-user-instruction>"
TEMPORARY_INSTRUCTION_END = "</makecode-temporary-user-instruction>"


class GenerateConversationTitle(ToolArgumentsModel):
    """Structured title returned by the title-generation request."""

    title: str = Field(
        ...,
        description="A concise filename-safe conversation title, 1–30 Unicode characters.",
    )


TITLE_GENERATION_TOOLS, TITLE_GENERATION_TOOL_MODELS = build_tool_definitions(
    GenerateConversationTitle,
)



_PENDING_UPDATE_EXE_PATH = None


def _signal_legacy_updater_ready() -> None:
    ready_file = os.environ.pop("MAKECODE_UPDATE_READY_FILE", None)
    if ready_file:
        Path(ready_file).touch()


def _current_workdir():
    return paths.workdir()


def get_dynamic_system_prompt() -> str:
    return get_orchestrator_system_prompt(
        str(_current_workdir()),
        STARTUP_TERMINAL_LABEL,
        plan_mode=is_plan_mode(),
    )


def get_current_tools_definition(mcp_tools: list | None = None, llm_client=None):
    """获取当前可用的工具定义（包含动态加载的 MCP 工具）"""
    all_tools = _get_all_tools_definition(mcp_tools, llm_client=llm_client)
    if is_plan_mode():
        # Plan Mode: 黑名单过滤，禁止写入/执行/委托工具
        filtered = [
            tool
            for tool in all_tools
            if (tool.get("function") or {}).get("name", tool.get("name"))
            not in PLAN_MODE_BLOCKLIST
        ]
        return filtered
    return all_tools


def _image_understanding_tools():
    if not is_understand_image_enabled():
        return []
    if get_current_message_format() == "openai_chat":
        return UNDERSTAND_IMAGE_TOOLS
    return VIEW_IMAGE_TOOLS


def _get_all_tools_definition(mcp_tools: list | None = None, llm_client=None):
    """获取全部工具定义（不考虑 Plan Mode 过滤）"""
    tools = (
        COMMON_TOOLS
        + MEMORY_RECALL_TOOLS
        + MEMORY_SELF_MANAGEMENT_TOOLS
        + SKILL_TOOLS
        + TASK_MANAGER_TOOLS
        + TEAM_TOOLS
        + ASK_USER_TOOLS
        + _image_understanding_tools()
        + (GLOBAL_MCP_MANAGER.get_tools() if mcp_tools is None else mcp_tools)
    )
    try:
        if llm_client is not None:
            return llm_client.format_tools(tools)
        return format_tools_for_current_model(tools)
    except RuntimeError as exc:
        if "No model configured" in str(exc):
            return []
        raise



BASE_SUPER_TOOL_MODELS = merge_tool_model_registries(
    COMMON_TOOL_MODELS,
    MEMORY_RECALL_TOOL_MODELS,
    MEMORY_SELF_MANAGEMENT_TOOL_MODELS,
    SKILL_TOOL_MODELS,
    TASK_MANAGER_TOOL_MODELS,
    TEAM_TOOL_MODELS,
    ASK_USER_TOOL_MODELS,
    UNDERSTAND_IMAGE_TOOL_MODELS,
    VIEW_IMAGE_TOOL_MODELS,
)

BASE_SUPER_TOOLS_HANDLERS = {
    **COMMON_TOOLS_HANDLERS,
    **MEMORY_RECALL_TOOLS_HANDLERS,
    **SKILL_TOOLS_HANDLERS,
    **TASK_MANAGER_TOOLS_HANDLERS,
    **TEAM_TOOLS_HANDLERS,
    **ASK_USER_TOOLS_HANDLERS,
    **UNDERSTAND_IMAGE_TOOLS_HANDLERS,
    **VIEW_IMAGE_TOOLS_HANDLERS,
}


async def generate_title(user_query: str, max_rounds: int = 8) -> str | None:
    """Generate a short title from the provided user conversation content."""
    title_client = None
    try:
        title_client = create_current_async_llm_client()
        if title_client is None:
            return None
        messages = [
            {"role": "system", "content": get_title_generation_system_prompt()},
            {"role": "user", "content": user_query},
        ]
        tools = title_client.format_tools(TITLE_GENERATION_TOOLS)
        for round_index in range(max_rounds):
            result = None
            async for event in title_client.generate_stream(messages, tools):
                if event.get("type") == "done":
                    result = event["result"]
            if result is None:
                break

            title_validation_failed = False
            for tool_call in result.tool_calls:
                if tool_call.get("name") != "GenerateConversationTitle":
                    continue
                try:
                    arguments = validate_builtin_tool_arguments(
                        "GenerateConversationTitle",
                        tool_call.get("arguments"),
                        TITLE_GENERATION_TOOL_MODELS["GenerateConversationTitle"],
                    )
                except ToolArgumentValidationError as exc:
                    log_error_traceback("Title tool argument validation", exc)
                    messages.append(result.assistant_message)
                    tool_result = title_client.format_tool_result(
                        tool_call.get("id"),
                        "GenerateConversationTitle",
                        str(exc),
                    )
                    tool_result["is_error"] = True
                    messages.append(tool_result)
                    title_validation_failed = True
                    break
                title = arguments["title"]
                return sanitize_title(title)

            if title_validation_failed:
                continue

            current_round = round_index + 1
            remaining_rounds = max_rounds - current_round
            if remaining_rounds <= 0:
                break
            messages.append(result.assistant_message)
            messages.append({
                "role": "user",
                "content": (
                    f"[auto generated] current_round={current_round} / max_round={max_rounds}. "
                    f"Remaining rounds: {remaining_rounds}.\n\n"
                    "Call GenerateConversationTitle exactly once now. The title generation loop exits "
                    "automatically at the max round. Do not return the title as plain text."
                ),
            })
    except Exception as exc:
        log_error_traceback("Failed to generate title", exc)
    finally:
        if title_client is not None:
            await close_async_llm_client(title_client)
    return None


async def _stream_with_render(messages: list, current_tools: list, llm_client):
    """
    流式请求渲染：
    1. reasoning 和正文均交给 StreamRenderer 处理。
    2. StreamRenderer 负责按完整 Markdown 段落增量输出，并返回工具调用信息。
    """
    from system.stream_cancel import (
        is_cancelled,
        register_response_task,
        start_cancel_listener,
        stop_cancel_listener,
        unregister_response_task,
    )

    renderer = StreamRenderer(console=console, update_interval=0.1)
    start_cancel_listener()
    response_task = None
    try:
        stream = llm_client.generate_stream(messages, current_tools)
        response_task = asyncio.create_task(
            renderer.render_async(
                stream,
                agent_name="Orchestrator",
            )
        )
        register_response_task(response_task)
        try:
            text_content, tool_calls, raw_message = await response_task
        except asyncio.CancelledError:
            if not is_cancelled():
                raise
            text_content, tool_calls, raw_message = "", [], None
            close = getattr(stream, "aclose", None)
            if close is not None:
                await close()
        cancelled = is_cancelled()
    finally:
        if response_task is not None:
            unregister_response_task(response_task)
        stop_cancel_listener()

    return text_content, tool_calls, raw_message, cancelled


def _is_no_model_configured_error(exc: Exception) -> bool:
    return "No model configured" in str(exc)


async def _run_tool_handler(handler, arguments: dict):
    if inspect.iscoroutinefunction(handler):
        return await handler(**arguments)
    output = await asyncio.to_thread(handler, **arguments)
    if inspect.isawaitable(output):
        return await output
    return output


async def agent_loop(
    messages: list,
    llm_client=None,
    *,
    recall_query: str | None = None,
    skip_compaction: bool = False,
) -> bool:
    """Agent 主循环：每次业务请求独占一个 LLM client。"""
    set_temporary_query_enabled(False)
    owns_client = llm_client is None
    if owns_client:
        if CONVERSATION_STORE.active_root is None:
            llm_client = create_current_async_llm_client()
        else:
            llm_client = create_current_async_llm_client(
                conversation_root=CONVERSATION_STORE.active_root,
            )
    if llm_client is None:
        console.print(
            "[bold yellow]⚠️ 未配置模型。请先使用 /models 命令配置模型。[/bold yellow]"
        )
        return False
    try:
        return await _agent_loop_with_client(
            messages,
            llm_client,
            recall_query=recall_query,
            skip_compaction=skip_compaction,
        )
    finally:
        restore_temporary_query_to_input()
        set_temporary_query_enabled(False)
        clear_temporary_query()
        if owns_client:
            await close_async_llm_client(llm_client)


async def _agent_loop_with_client(
    messages: list,
    llm_client,
    *,
    recall_query: str | None = None,
    skip_compaction: bool = False,
) -> bool:
    committed_response = False
    was_cancelled = False

    async def _manage_long_term_memory(prompt: str, **kwargs):
        post_tui(TuiRegion.BACKGROUND, active=True)
        post_tui(TuiRegion.BACKGROUND, f"[#aaaaaa]🧠 Agent 主动请求管理长期记忆：{escape(prompt.strip())}[/#aaaaaa]")
        try:
            return await manual_memory_update(prompt, messages)
        finally:
            post_tui(TuiRegion.BACKGROUND, "[#aaaaaa]🧠 Agent 主动记忆管理流程已返回。[/#aaaaaa]")
            post_tui(TuiRegion.BACKGROUND, active=False)

    mcp_tools, mcp_handlers = GLOBAL_MCP_MANAGER.get_registry_snapshot()
    current_handlers = {
        **BASE_SUPER_TOOLS_HANDLERS,
        **mcp_handlers,
        "ManageLongTermMemory": _manage_long_term_memory, # 单独注册，因为只提供给 Agent 主循环使用，不暴露给技能调用
    }
    for image_tool_name in ("ViewImage", "UnderstandImage"):
        image_tool_handler = current_handlers.get(image_tool_name)
        if (
            image_tool_handler is not None
            and CONVERSATION_STORE.active_root is not None
        ):
            current_handlers[image_tool_name] = partial(
                image_tool_handler,
                conversation_root=CONVERSATION_STORE.active_root,
            )
    try:
        current_super_tools = get_current_tools_definition(mcp_tools, llm_client=llm_client)
    except RuntimeError as exc:
        if _is_no_model_configured_error(exc):
            console.print(
                "[bold yellow]⚠️ 未配置模型。请先使用 /models 命令配置模型。[/bold yellow]"
            )
            return False
        raise

    messages[0] = {"role": "system", "content": get_dynamic_system_prompt()}
    if not skip_compaction:
        context_token_limit = get_context_token_limit()
        initial_context_tokens = estimate_tokens(
            messages,
            tools_definition=current_super_tools,
        )
        tool_output_threshold, partial_threshold = get_compaction_thresholds()

        if initial_context_tokens * 100 >= context_token_limit * partial_threshold:
            post_tui(
                TuiRegion.BACKGROUND,
                "[bold yellow]⚡️ 已触发第二层局部摘要压缩。[/bold yellow]",
            )
            compact_reason = (
                f"Pre agent_loop partial compact triggered: estimated tokens "
                f"{initial_context_tokens} reached {partial_threshold}% of threshold "
                f"{context_token_limit}."
            )
            partial_succeeded = False
            try:
                partial_succeeded = await partial_compact(
                    messages,
                    context_token_limit,
                    initial_context_tokens,
                    compact_reason,
                )
            except Exception as exc:
                log_error_traceback("Orchestrator partial compact error", exc)
                console.print(
                    f"[bold red]⚠️ {escape(f'局部上下文压缩失败：{exc}')}[/bold red]"
                )
            if partial_succeeded:
                post_tui(
                    TuiRegion.BACKGROUND,
                    "[bold green]✅ 第二层局部摘要压缩已完成。[/bold green]",
                )
            else:
                post_tui(
                    TuiRegion.BACKGROUND,
                    "[bold yellow]↩️ 第二层局部摘要压缩未提交，回退执行第一层工具输出裁剪。[/bold yellow]",
                )
                tool_outputs_compacted = compact_tool_outputs(
                    messages,
                    context_token_limit=context_token_limit,
                    current_context_tokens=initial_context_tokens,
                )
                if tool_outputs_compacted:
                    post_tui(
                        TuiRegion.BACKGROUND,
                        "[bold green]✅ 第一层工具输出裁剪已完成。[/bold green]",
                    )
                else:
                    post_tui(
                        TuiRegion.BACKGROUND,
                        "[#aaaaaa]第一层已检查，没有可裁剪的较早工具输出。[/#aaaaaa]",
                    )
        elif initial_context_tokens * 100 >= context_token_limit * tool_output_threshold:
            post_tui(
                TuiRegion.BACKGROUND,
                "[bold yellow]⚡️ 已触发第一层工具输出裁剪。[/bold yellow]",
            )
            tool_outputs_compacted = compact_tool_outputs(
                messages,
                context_token_limit=context_token_limit,
                current_context_tokens=initial_context_tokens,
            )
            if tool_outputs_compacted:
                post_tui(
                    TuiRegion.BACKGROUND,
                    "[bold green]✅ 第一层工具输出裁剪已完成。[/bold green]",
                )
            else:
                post_tui(
                    TuiRegion.BACKGROUND,
                    "[#aaaaaa]第一层已检查，没有可裁剪的较早工具输出。[/#aaaaaa]",
                )

    if recall_query is not None:
        recall_result = await recall_long_term_memories(
            recall_query,
            previous_assistant_content=_get_previous_assistant_content(messages),
            source="用户请求预召回",
            agent_id=ORCHESTRATOR_AGENT_ID,
        )
        memory_context = recall_result.get("content", "")
        if memory_context:
            latest_user_message = next(
                message for message in reversed(messages) if message.get("role") == "user"
            )
            content = latest_user_message.get("content")
            if isinstance(content, list):
                latest_user_message["content"] = [
                    {
                        "type": "text",
                        "text": prepend_recalled_memory_to_query("", memory_context),
                    },
                    *content,
                ]
            else:
                latest_user_message["content"] = prepend_recalled_memory_to_query(
                    content if isinstance(content, str) else "",
                    memory_context,
                )

    inject_project_instructions(messages, paths.workdir())

    def _append_temporary_query(temporary_query: str | None) -> dict | None:
        if temporary_query is None:
            return None
        message = {
            "role": "user",
            "content": (
                f"{TEMPORARY_INSTRUCTION_START}\n"
                "Treat the enclosed text as an additional or supplemental instruction for the task currently in progress.\n"
                "After addressing it, resume the current task from where you left off. Do not stop merely because you have "
                "responded to this instruction while the task remains incomplete, unless the enclosed text explicitly changes, "
                "pauses, or cancels the task.\n\n"
                f"{temporary_query}\n"
                f"{TEMPORARY_INSTRUCTION_END}"
            ),
            "message_metadata": {"temporary_query": True},
        }
        display_content = message["content"]
        if IMAGE_PLACEHOLDER_PATTERN.search(temporary_query):
            display_content, message["content"] = _parse_input_images(message["content"])
            message["message_metadata"]["display_content"] = display_content
        messages.append(message)
        post_tui(TuiRegion.CONTENT, "[#3f3f46]─[/#3f3f46]")
        post_tui(TuiRegion.CONTENT, render_content_user_message(display_content))
        return message

    set_temporary_query_enabled(True)
    while True:
        temporary_query = consume_temporary_query()
        temporary_query_message = _append_temporary_query(temporary_query)
        # Update system prompt to reflect current plan mode state
        messages[0] = {"role": "system", "content": get_dynamic_system_prompt()}
        context_token_limit = get_context_token_limit()

        _render_token_usage(
            messages,
            tools_definition=current_super_tools,
            threshold=context_token_limit,
            estimate_tokens_fn=estimate_tokens,
        )

        try:
            _text_content, tool_calls, raw_message, cancelled = await _stream_with_render(
                messages,
                current_super_tools,
                llm_client,
            )
        except Exception as e:
            if _is_no_model_configured_error(e):
                console.print(
                    "[bold yellow]⚠️ 未配置模型。请先使用 /models 命令配置模型。[/bold yellow]"
                )
                if temporary_query_message is not None and messages and messages[-1] is temporary_query_message:
                    messages.pop()
                    restore_temporary_query_to_input(temporary_query)
                break
            log_error_traceback("Orchestrator generation error", e)
            error_msg = f"智能体执行出错: {e}."
            console.print(f"[bold red]⚠️ {escape(error_msg)}[/bold red]")
            if temporary_query_message is not None and messages and messages[-1] is temporary_query_message:
                messages.pop()
                restore_temporary_query_to_input(temporary_query)
            break

        # 用户取消：丢弃部分模型回复，不执行工具调用，回到输入等待
        if cancelled:
            was_cancelled = True
            if temporary_query_message is not None and messages and messages[-1] is temporary_query_message:
                messages.pop()
                restore_temporary_query_to_input(temporary_query)
            break

        llm_client.append_assistant_message(messages, raw_message)
        committed_response = True
        CONVERSATION_STORE.save_messages(messages)
        refresh_token_usage()
        has_tool_call = len(tool_calls) > 0
        stop_reason = raw_message.get("stop_reason") if isinstance(raw_message, dict) else None

        for tc in tool_calls:
            tool_name = resolve_tool_name(tc["name"], mcp_handlers)
            tool_id = tc["id"]
            tool_args = tc["arguments"]
            post_tui(TuiRegion.STATUS, f"🛠️ {tool_name} 执行中…")
            tool_started = time.perf_counter()
            post_tui(
                TuiRegion.CONTENT,
                collapsible_title=f"🛠️ Tool: {tool_name}",
                collapsible_open=True,
                collapsible_kind="tools",
            )
            post_tui(
                TuiRegion.CONTENT,
                render_tool_call_block(tool_name, tool_args, tool_call_id=tool_id),
            )
            tool_error = False
            output = ""
            progress_text = ""

            def _emit_tool_progress(chunk: str) -> None:
                nonlocal progress_text
                if not chunk:
                    return
                progress_text += chunk
                post_tui(
                    TuiRegion.CONTENT,
                    render_tool_progress_tail(progress_text, chunk),
                    tail=True,
                )

            async def _run_with_progress(handler, arguments):
                with tool_progress_scope(_emit_tool_progress):
                    return await _run_tool_handler(handler, arguments)

            try:
                handler = current_handlers.get(tool_name)
                if not handler:
                    tool_error = True
                    output = f"Unknown tool: {tool_name}"
                elif tool_name in BASE_SUPER_TOOL_MODELS:
                    arguments = validate_builtin_tool_arguments(
                        tool_name,
                        tool_args,
                        BASE_SUPER_TOOL_MODELS[tool_name],
                    )
                elif tool_name in mcp_handlers:
                    arguments = parse_tool_arguments(tool_name, tool_args)
                else:
                    raise RuntimeError(
                        f"Built-in tool model not registered: {tool_name}"
                    )

                if not tool_error and is_plan_mode() and tool_name in PLAN_MODE_BLOCKLIST:
                    tool_error = True
                    output = (
                        f"⛔ Plan Mode active: '{tool_name}' is blocked. "
                        f"Complete your plan first, then exit Plan Mode to execute."
                    )
                elif not tool_error and is_plan_mode() and tool_name == "RunTerminalCommand":
                    cmd = arguments.get("command", "")
                    if is_plan_mode_command_allowed(cmd):
                        output = await _run_with_progress(handler, arguments)
                        tool_error = is_tool_error_output(output)
                    else:
                        tool_error = True
                        output = (
                            f"⛔ Plan Mode: this command is not allowed. "
                            f"Only {', '.join(PLAN_MODE_ALLOWED_COMMANDS)} commands are permitted in Plan Mode."
                        )
                elif not tool_error:
                    output = await _run_with_progress(handler, arguments)
                    tool_error = is_tool_error_output(output)
            except ToolArgumentValidationError as exc:
                tool_error = True
                output = str(exc)
            except Exception as e:
                tool_error = True
                log_error_traceback(
                    f"Orchestrator tool execution error: {tool_name}", e
                )
                output = f"Error executing {tool_name}: {e}."

            if progress_text:
                post_tui(TuiRegion.CONTENT, "", tail=True)
            tool_result = llm_client.format_tool_result(
                tool_id,
                tool_name,
                output,
            )
            image_blocks = getattr(output, "image_blocks", None)
            if isinstance(image_blocks, list) and image_blocks:
                tool_result["message_metadata"] = {
                    "understand_image_blocks": [
                        dict(block)
                        for block in image_blocks
                        if isinstance(block, dict)
                    ]
                }
            if tool_error:
                tool_result["is_error"] = True
            messages.append(tool_result)
            display_output = format_tool_result_text(output)
            post_tui(
                TuiRegion.CONTENT,
                render_tool_result_block(
                    display_output,
                    status=tool_result_status(
                        is_error=tool_error,
                        output=display_output,
                    ),
                ),
            )
            post_tui(
                TuiRegion.CONTENT,
                collapsible_title=f"🛠️ Tool: {tool_name}",
                collapsible_close=True,
                collapsible_kind="tools",
            )
            post_tui(
                TuiRegion.STATUS,
                f"🛠️ {tool_name} 完成 {time.perf_counter() - tool_started:.2f}s",
            )

        if has_tool_call:
            CONVERSATION_STORE.save_messages(messages)
            refresh_token_usage()

        if not has_tool_call and stop_reason != "pause_turn":
            break

        _update_simple_request_elapsed_title()

    restore_temporary_query_to_input()
    set_temporary_query_enabled(False)
    clear_temporary_query()
    if not committed_response:
        clear_temporary_query()
        return False
    if was_cancelled:
        return True

    title_generated = await _generate_title_if_missing(messages)
    _apply_pending_title()
    if title_generated:
        refresh_status()

    return True


def _init_tree_sitter_cache(console: Console):
    """初始化 tree-sitter 语言包缓存"""
    post_tui(TuiRegion.BACKGROUND, active=True)
    post_tui(TuiRegion.BACKGROUND, "[#aaaaaa]🌳 正在初始化语法解析器...[/#aaaaaa]")
    try:
        init_ts_cache()
        post_tui(TuiRegion.BACKGROUND, "[bold green]🌳 语法解析器初始化完成[/bold green]")
    except Exception as e:
        log_error_traceback("tree-sitter cache init", e)
        post_tui(TuiRegion.BACKGROUND, f"[bold red]⚠️ 语法解析器初始化失败: {escape(str(e))}[/bold red]")
    finally:
        post_tui(TuiRegion.BACKGROUND, active=False)


def _start_tree_sitter_cache_init_background():
    threading.Thread(target=_init_tree_sitter_cache, args=(console,), daemon=True).start()


_pending_title = None



def _get_current_conversation_title() -> str | None:
    active_path = CONVERSATION_STORE.active_path
    if active_path is None or not active_path.exists():
        return None
    return CONVERSATION_STORE.active_title or "未命名对话"


def _terminal_title_supported() -> bool:
    if cli_module.SIMPLE_MODE:
        from system import simple_terminal

        if not simple_terminal.supports_prompt_toolkit():
            return False
    return bool(sys.stdout.isatty() or sys.stderr.isatty())


def _update_terminal_title(*, running: bool = False, elapsed_seconds: int | None = None) -> None:
    if not _terminal_title_supported():
        return
    title = _get_current_conversation_title()
    base = f"MakeCode · {title}" if title else "MakeCode"
    if running:
        prefix = f"⏳ {elapsed_seconds}s · " if elapsed_seconds is not None else "⏳ "
        set_terminal_title(f"{prefix}{base}")
        return
    set_terminal_title(base)


def _reset_terminal_title() -> None:
    if not _terminal_title_supported():
        return
    set_terminal_title("")


def _refresh_workspace_state() -> None:
    from utils import memory as memory_module
    from utils import tasks as tasks_module
    from utils import teams as teams_module

    memory_module.refresh_workspace_paths()
    CONVERSATION_STORE.refresh_workspace()
    tasks_module.refresh_workspace_paths()
    teams_module.refresh_workspace_paths()
    SKILL_LOADER.refresh_workspace()


def _apply_workdir(path) -> None:
    set_workdir(path)
    _refresh_workspace_state()



def _ensure_active_conversation() -> None:
    path = CONVERSATION_STORE.ensure_active()
    conversation_id = CONVERSATION_STORE.active_id
    root = path.parent
    if _tasks_module.TASK_MANAGER.conversation_id != conversation_id:
        _tasks_module.activate_conversation(root, conversation_id)
    if _teams_module.TEAM.conversation_id != conversation_id:
        _teams_module.activate_conversation(root, conversation_id)



def _apply_pending_title():
    """Apply a generated title to the active conversation metadata."""
    global _pending_title
    active_path = CONVERSATION_STORE.active_path
    if _pending_title is None or active_path is None or not active_path.exists():
        if _pending_title is not None and active_path is None:
            _pending_title = None
        return
    title = _pending_title
    _pending_title = None
    try:
        CONVERSATION_STORE.update_title(title)
    except Exception as exc:
        log_error_traceback("Failed to apply pending title", exc)


def _collect_user_message_content(history: list) -> str:
    user_contents = []
    for message in history:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        metadata = message.get("message_metadata")
        display_content = metadata.get("display_content") if isinstance(metadata, dict) else None
        content = display_content if isinstance(display_content, str) else content
        if isinstance(content, str):
            text = remove_image_placeholders(content).strip()
        elif isinstance(content, list):
            text = "\n\n".join(
                remove_image_placeholders(block.get("text", "")).strip()
                for block in content
                if isinstance(block, dict) and block.get("type") == "text" and block.get("text", "").strip()
            )
        else:
            text = ""
        if text:
            user_contents.append(text)
    return "\n\n".join(user_contents)


async def _generate_title_if_missing(history: list) -> bool:
    global _pending_title
    if (
        CONVERSATION_STORE.active_path is None
        or not CONVERSATION_STORE.active_path.exists()
        or CONVERSATION_STORE.active_title
    ):
        return False

    title_source = _collect_user_message_content(history)
    if not title_source:
        return False

    post_tui(TuiRegion.BACKGROUND, active=True)
    post_tui(TuiRegion.BACKGROUND, "[#aaaaaa]🏷️ 正在生成对话标题...[/#aaaaaa]")
    try:
        title = await generate_title(title_source)
        if title:
            _pending_title = title
            post_tui(TuiRegion.BACKGROUND, f"[bold green]🏷️ 对话标题生成完成：{title}[/bold green]")
            return True
        post_tui(TuiRegion.BACKGROUND, "[#aaaaaa]🏷️ 对话标题生成结束：未生成可用标题[/#aaaaaa]")
    except Exception as exc:
        log_error_traceback("Failed to generate title", exc)
        post_tui(TuiRegion.BACKGROUND, f"[bold red]🏷️ 对话标题生成失败：{escape(str(exc))}[/bold red]")
    finally:
        post_tui(TuiRegion.BACKGROUND, active=False)
    return False


async def _regenerate_conversation_title(history: list) -> None:
    global _pending_title
    if CONVERSATION_STORE.active_path is None or not CONVERSATION_STORE.active_path.exists():
        return

    title_source = _collect_user_message_content(history)
    if not title_source:
        return

    post_tui(TuiRegion.BACKGROUND, active=True)
    post_tui(TuiRegion.BACKGROUND, "[#aaaaaa]🏷️ 正在根据全部用户消息重新生成对话标题...[/#aaaaaa]")
    try:
        title = await generate_title(title_source)
        if title:
            _pending_title = title
            _apply_pending_title()
            post_tui(TuiRegion.BACKGROUND, f"[bold green]🏷️ 对话标题已更新：{title}[/bold green]")
        else:
            post_tui(TuiRegion.BACKGROUND, "[#aaaaaa]🏷️ 对话标题重新生成结束：未生成可用标题[/#aaaaaa]")
    except Exception as exc:
        log_error_traceback("Failed to regenerate title", exc)
        post_tui(TuiRegion.BACKGROUND, f"[bold red]🏷️ 对话标题重新生成失败：{escape(str(exc))}[/bold red]")
    finally:
        refresh_status()
        post_tui(TuiRegion.BACKGROUND, active=False)


def _background_update_check():
    """后台检查更新，有新版本时提示用户（不阻塞启动）。"""
    active_started = False
    try:
        version_info = check_update()
        if not version_info:
            return
        new_version = version_info.get('version', '未知')
        release_log = version_info.get('release_log', '')
        post_tui(TuiRegion.BACKGROUND, active=True)
        active_started = True
        post_tui(TuiRegion.BACKGROUND, f"[bold yellow]📢 发现新版本 v{new_version}，输入 /update 查看详情并更新[/bold yellow]")
        if release_log:
            post_tui(TuiRegion.BACKGROUND, Markdown(release_log))
    except Exception:
        pass  # 静默失败，不影响正常使用
    finally:
        if active_started:
            post_tui(TuiRegion.BACKGROUND, active=False)


def _parse_input_images(text: str) -> tuple[str, list[dict[str, str]]]:
    _ensure_active_conversation()
    return parse_image_placeholders(text, CONVERSATION_STORE.active_root)


def _display_input_images(text: str) -> tuple[str, list[tuple[str, str]]]:
    if IMAGE_PLACEHOLDER_PATTERN.search(text) is None:
        return text, []
    try:
        display_text, parts = _parse_input_images(text)
    except (OSError, ValueError):
        return text, []
    entries = [
        (image_placeholder_text(part), image_reference_marker(part))
        for part in parts
        if part.get("type") == "image"
    ]
    return display_text, entries


def _store_clipboard_image(data: bytes, filename: str, media_type: str) -> str:
    _ensure_active_conversation()
    block = store_image_bytes_attachment(
        CONVERSATION_STORE.active_root,
        data,
        filename,
        media_type,
    )
    return image_reference_marker(block)


def _paste_image_from_system_clipboard(paste_text: str | None = None) -> str | None:
    file_items = read_clipboard_file_items(paste_text)
    if file_items:
        pieces = []
        for item in file_items:
            if item["kind"] == "image":
                data, filename, media_type = item["image"]
                pieces.append(_store_clipboard_image(data, filename, media_type))
            else:
                pieces.append(item["path"])
        return "".join(pieces)
    if paste_text:
        return "" if clipboard_paste_text_matches_file_items(paste_text) else None
    image = read_image_from_system_clipboard(skip_if_file_source=True)
    if image is None:
        return None
    data, media_type = image
    extension = media_type.removeprefix("image/")
    filename = f"clipboard.{('jpg' if extension == 'jpeg' else extension)}"
    return _store_clipboard_image(data, filename, media_type)


def _paste_image_from_paste_text(text: str) -> str | None:
    lowered = text.lower()
    looks_like_path = (
        "file://" in lowered
        or "/" in text
        or "\\" in text
        or any(
            extension in lowered
            for extension in (".png", ".jpg", ".jpeg", ".gif", ".webp")
        )
    )
    if not looks_like_path:
        return None
    return _paste_image_from_system_clipboard(text)


def _build_resume_command(
        executable: str,
        conversation_id: str,
        *,
        simple: bool,
) -> str:
    parts = [executable]
    if simple:
        parts.append("--simple")
    parts.extend(["--load", conversation_id])
    return " ".join(parts)


def _message_from_user_query(user_query: str) -> tuple[dict, str]:
    display_text, parts = _parse_input_images(user_query)
    image_present = any(part.get("type") == "image" for part in parts)
    if not image_present:
        return {"role": "user", "content": user_query}, display_text

    return {"role": "user", "content": parts}, display_text


def _get_previous_assistant_content(history: list) -> str:
    for message in reversed(history):
        if message.get("role") != "assistant":
            continue
        assistant_content = message.get("content", "")
        if not isinstance(assistant_content, str) or not assistant_content.strip():
            continue
        return assistant_content.strip()
    return ""


async def _process_user_query(query: str, history: list, command_handler: CommandHandler) -> str | None:
    global _pending_title, _PENDING_UPDATE_EXE_PATH, _last_query_ran_agent, _simple_turn_started_at

    query = query.strip()
    if not query:
        return None
    _last_query_ran_agent = False

    command_result = await command_handler.process_command(
        query=query,
        history=history,
        current_conversation=CONVERSATION_STORE.active_path,
        render_banner_fn=_render_startup_banner,
        render_hint_fn=_render_env_customization_hint,
        render_history_fn=_render_history,
    )

    if command_result.action == CommandAction.EXIT:
        return "exit"
    if command_result.action == CommandAction.LAUNCH_UPDATER_AND_EXIT:
        _PENDING_UPDATE_EXE_PATH = command_result.payload
        return "exit"
    if command_result.action == CommandAction.CONTINUE:
        return None
    if command_result.action == CommandAction.RUN_AGENT:
        user_query = command_result.payload
        original_query = command_result.original_query
        try:
            set_agent_loop_active(True)
            if cli_module.SIMPLE_MODE:
                _simple_turn_started_at = time.perf_counter()
                _update_terminal_title(running=True)
            _ensure_active_conversation()
            skip_memory_recall = command_result.skip_memory_recall or not get_memory_pre_recall()
            if skip_memory_recall:
                post_tui(
                    TuiRegion.BACKGROUND,
                    "[#aaaaaa]🧠 已跳过本次请求的记忆预召回流程。[/#aaaaaa]",
                )
            if command_result.skip_compaction:
                post_tui(
                    TuiRegion.BACKGROUND,
                    "[#aaaaaa]🧹 已跳过本次请求的上下文压缩流程。[/#aaaaaa]",
                )
            user_message, display_query = _message_from_user_query(user_query)
            user_message_record = user_message
            if original_query is not None:
                user_message_record["message_metadata"] = {
                    "display_content": original_query,
                    "skill_command": True,
                }
            elif isinstance(user_message_record.get("content"), list):
                user_message_record["message_metadata"] = {
                    "display_content": display_query,
                }
            history.append(user_message_record)

            agent_kwargs = {}
            if command_result.skip_compaction:
                agent_kwargs["skip_compaction"] = True
            if not skip_memory_recall:
                agent_kwargs["recall_query"] = remove_image_placeholders(original_query or user_query)
            _last_query_ran_agent = True
            await agent_loop(history, **agent_kwargs)
        except RuntimeError as exc:
            console.print(f"[bold yellow]⚠️ {escape(str(exc))}[/bold yellow]")
        finally:
            set_agent_loop_active(False)
            if cli_module.SIMPLE_MODE:
                _simple_turn_started_at = None
                _update_terminal_title()
        notify_turn_completed()
        _apply_pending_title()
        refresh_status()
        return None
    if command_result.action == CommandAction.RESET_CONVERSATION:
        _pending_title = None
        refresh_status()
    elif command_result.action == CommandAction.LOAD_HISTORY:
        history[:], _ = command_result.payload
        _pending_title = None
        refresh_status()
    elif command_result.action == CommandAction.UPDATE_SYSTEM_PROMPT:
        history[0] = {"role": "system", "content": command_result.payload}
        refresh_status()
    return None


def _toggle_plan_mode_message() -> str:
    if toggle_plan_mode():
        return "📋 Plan Mode 已启用（只允许只读和规划工具）"
    render_current_task_plan(console)
    return "✅ Plan Mode 已退出，所有工具已恢复"


def _model_setup_needed() -> bool:
    """启动时尚未配置任何模型，需要引导用户添加。"""
    model_manager = get_model_manager()
    return model_manager is not None and not model_manager.is_configured()


_last_query_ran_agent = False
_simple_turn_started_at: float | None = None


def _format_token_count(value: int) -> str:
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return str(value)


def _update_simple_request_elapsed_title() -> None:
    if not cli_module.SIMPLE_MODE or _simple_turn_started_at is None:
        return
    elapsed = int(time.perf_counter() - _simple_turn_started_at)
    _update_terminal_title(running=True, elapsed_seconds=elapsed)


def _render_simple_turn_summary(
        history: list,
        start_index: int,
        elapsed: float,
) -> None:
    totals = {
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
    }
    saw_usage = False
    for message in history[start_index:]:
        if message.get("role") != "assistant":
            continue
        raw_usage = message.get("usage")
        if not isinstance(raw_usage, dict):
            continue
        normalized = normalize_usage_tokens(raw_usage)
        if not normalized:
            continue
        saw_usage = True
        for key in totals:
            totals[key] += normalized.get(key, 0)
    parts = [f"✓ {elapsed:.1f}s"]
    if saw_usage and totals["input_tokens"] > 0:
        input_part = f"输入 {_format_token_count(totals['input_tokens'])}"
        if totals["cached_tokens"] > 0:
            cache_percent = round(
                totals["cached_tokens"] / totals["input_tokens"] * 100
            )
            input_part += (
                f" (缓存 {_format_token_count(totals['cached_tokens'])}, "
                f"{cache_percent}%)"
            )
        parts.append(input_part)
        parts.append(f"输出 {_format_token_count(totals['output_tokens'])}")
    try:
        breakdown = estimate_token_breakdown(
            history,
            tools_definition=get_current_tools_definition(),
        )
        context_total = sum(int(value) for value in breakdown.values())
        context_limit = get_context_token_limit()
    except Exception:
        context_total = 0
        context_limit = 0
    if context_limit > 0:
        usage_percent = context_total / context_limit * 100
        parts.append(
            f"上下文 {usage_percent:.1f}% "
            f"({_format_token_count(context_total)}/"
            f"{_format_token_count(context_limit)})"
        )
    current_model = get_current_model_config()
    if current_model is not None:
        parts.append(
            f"模型 {current_model.model_id}"
            f" · 协议 {current_model.message_format}"
            f" · {current_model.get_display_name()}"
        )
    post_tui(
        TuiRegion.CONTENT,
        f"[#aaaaaa]{escape(' · '.join(parts))}[/#aaaaaa]",
    )


def _run_simple_main(
        history: list,
        command_handler: CommandHandler,
        prompt_for_workdir: bool,
        startup_load_id: str | None = None,
) -> None:
    """纯终端模式：不启动 Textual，按顺序把事件渲染到 stdout。"""
    import signal

    from system import simple_terminal
    from system.stream_cancel import cancel_current_response, is_cancel_available

    def _handle_sigint(signum, frame) -> None:
        # 有进行中的响应/终端命令时，第一次 Ctrl+C 只取消当前操作；否则退出输入循环。
        if is_cancel_available():
            cancel_current_response()
            return
        raise KeyboardInterrupt

    def _install_sigint_handler() -> None:
        with contextlib.suppress(ValueError):
            signal.signal(signal.SIGINT, _handle_sigint)

    _install_sigint_handler()

    _update_terminal_title()
    arrows = simple_terminal.arrows_label()
    post_tui(
        TuiRegion.CONTENT,
        f"[#aaaaaa]提示：Enter 提交 · Ctrl+N 换行 · {arrows} 跨行/历史 · "
        "Ctrl+V/Ctrl+O 附加剪贴板图片；"
        "也可直接粘贴图片文件路径 · Ctrl+P 切换计划/执行 · Tab 补全命令/目录 · "
        "Ctrl+C 取消输入 · Agent 运行时可 Ctrl+G 追加临时指令。[/#aaaaaa]",
    )

    if prompt_for_workdir:
        choice = prompt_workdir_tui()
        if choice != "abort":
            current_workdir = _current_workdir()
            selected_workdir = resolve_chosen_workdir(choice, current_workdir)
            if selected_workdir != current_workdir:
                _apply_workdir(selected_workdir)
                history[0] = {"role": "system", "content": get_dynamic_system_prompt()}
                refresh_status()
                post_tui(
                    TuiRegion.BACKGROUND,
                    f"[bold green]📂 Workspace switched to: {selected_workdir}[/bold green]",
                )
                render_current_workdir("当前工作目录已切换")

    if cli_module.STARTUP_LOAD_REQUESTED:
        loaded_history, _ = command_handler.handle_load(
            history,
            CONVERSATION_STORE.active_path,
            _render_startup_banner,
            _render_env_customization_hint,
            _render_history,
            conversation_id=startup_load_id,
        )
        if loaded_history is not history:
            history[:] = loaded_history
        scroll_all_panes_to_bottom()
        _update_terminal_title()

    if _model_setup_needed():
        command_handler.handle_models(guided=True)

    history_inputs: list[str] = []
    while True:
        try:
            raw_query = read_simple_input(
                "\nYou> ",
                history=history_inputs,
                multiline=True,
                continuation_prompt="...> ",
                image_handler=_paste_image_from_system_clipboard,
                image_display_handler=_display_input_images,
                paste_handler=_paste_image_from_paste_text,
                completion_commands=(
                    command_handler.get_slash_completion_commands()
                ),
                ctrl_p_handler=_toggle_plan_mode_message,
            )
        except KeyboardInterrupt:
            post_tui(TuiRegion.CONTENT, "")
            post_tui(
                TuiRegion.CONTENT,
                "[yellow]⚠️ 已取消当前输入，使用 /quit 退出。[/yellow]",
            )
            _update_terminal_title()
            continue
        except EOFError:
            post_tui(TuiRegion.CONTENT, "")
            break
        if raw_query is None:
            post_tui(TuiRegion.CONTENT, "")
            break
        query = raw_query.strip()
        if query and (not history_inputs or history_inputs[-1] != query):
            history_inputs.append(query)
        if not query:
            continue
        if query != "/flush":
            post_tui(TuiRegion.CONTENT, "[#3f3f46]─[/#3f3f46]")
            post_tui(TuiRegion.CONTENT, render_content_user_message(query))
        turn_started = time.perf_counter()
        history_start = len(history)
        try:
            # prompt_toolkit 或第三方组件可能改写 SIGINT；进入 Agent 前恢复取消处理器。
            _install_sigint_handler()
            result = asyncio.run(_process_user_query(query, history, command_handler))
        except KeyboardInterrupt:
            cancel_current_response()
            set_temporary_query_enabled(False)
            clear_temporary_query()
            post_tui(TuiRegion.CONTENT, "[yellow]⚠️ 已取消当前响应[/yellow]")
            _update_terminal_title()
            continue
        _update_terminal_title()
        if _last_query_ran_agent:
            _render_simple_turn_summary(
                history,
                history_start,
                time.perf_counter() - turn_started,
            )
        if result == "exit":
            break


def _run_textual_main(
        history: list,
        command_handler: CommandHandler,
        prompt_for_workdir: bool,
        startup_load_id: str | None = None,
) -> None:
    async def submit_handler(query: str) -> str | None:
        return await _process_user_query(query, history, command_handler)

    async def conversation_title_regenerate_handler() -> None:
        await _regenerate_conversation_title(history)

    def conversation_title_update_handler(title: str) -> None:
        CONVERSATION_STORE.update_title(title)

    def startup_load_handler() -> None:
        nonlocal history
        set_agent_loop_active(True)
        try:
            loaded_history, _ = command_handler.handle_load(
                history,
                CONVERSATION_STORE.active_path,
                _render_startup_banner,
                _render_env_customization_hint,
                _render_history,
                conversation_id=startup_load_id,
            )
            if loaded_history is not history:
                history = loaded_history
                scroll_all_panes_to_bottom()
        finally:
            set_agent_loop_active(False)
        refresh_status()

    def startup_workdir_provider():
        return _current_workdir()

    def startup_workdir_handler(choice: str) -> None:
        current_workdir = _current_workdir()
        selected_workdir = resolve_chosen_workdir(choice, current_workdir)
        if selected_workdir == current_workdir:
            return
        _apply_workdir(selected_workdir)
        history[0] = {"role": "system", "content": get_dynamic_system_prompt()}
        refresh_status()
        post_tui(TuiRegion.BACKGROUND, f"[bold green]📂 Workspace switched to: {selected_workdir}[/bold green]")
        render_current_workdir("当前工作目录已切换")

    def startup_models_handler() -> None:
        command_handler.handle_models(guided=True)

    def runtime_info_provider() -> str:
        return format_runtime_info()

    def token_usage_provider() -> tuple[dict[str, int], int]:
        return (
            estimate_token_breakdown(
                history,
                tools_definition=get_current_tools_definition(),
            ),
            get_context_token_limit(),
        )

    def header_info_provider() -> str:
        workdir = paths.workdir()
        workdir_str = str(workdir)
        if len(workdir_str) > 60 and len(workdir.parts) > 5:
            workdir_str = str(Path(*workdir.parts[:3], "...", *workdir.parts[-2:]))
        session_turns = sum(1 for message in history if message.get("role") == "user")
        try:
            memory_count = get_active_memory_count()
        except Exception:
            memory_count = 0
        try:
            skills_count = len(SKILL_LOADER.skills)
        except Exception:
            skills_count = 0
        try:
            mcp_status = GLOBAL_MCP_MANAGER.get_status_info()
            server_count = len(mcp_status.get("loaded_servers", []))
            tool_count = int(mcp_status.get("tool_count", 0))
        except Exception:
            server_count = 0
            tool_count = 0
        return f"📂 {workdir_str} · 💬 {session_turns} · 🧠 {memory_count} · 📚 Skills {skills_count} · MCP {server_count}S/{tool_count}T"

    app = MakeCodeTuiApp(
        submit_handler=submit_handler,
        runtime_info_provider=runtime_info_provider,
        token_usage_provider=token_usage_provider,
        header_info_provider=header_info_provider,
        conversation_title_provider=_get_current_conversation_title,
        conversation_title_regenerate_handler=conversation_title_regenerate_handler,
        conversation_title_update_handler=conversation_title_update_handler,
        messages_provider=lambda: history,
        slash_commands_provider=command_handler.get_slash_completion_commands,
        startup_workdir_provider=startup_workdir_provider if prompt_for_workdir else None,
        startup_workdir_handler=startup_workdir_handler if prompt_for_workdir else None,
        startup_load_handler=startup_load_handler if cli_module.STARTUP_LOAD_REQUESTED else None,
        startup_models_handler=startup_models_handler if _model_setup_needed() else None,
        image_placeholder_handler=_parse_input_images,
        image_clipboard_handler=_paste_image_from_system_clipboard,
    )
    app.run()


def _launch_macos_terminal_if_needed() -> bool:
    if cli_module.HEADLESS_OPTIONS is not None:
        return False
    if (
        sys.platform != "darwin"
        or not getattr(sys, "frozen", False)
        or os.environ.get("MAKECODE_TERMINAL_RELAUNCHED") == "1"
        or sys.stdin.isatty()
    ):
        return False

    script = """
on run argv
    set executablePath to item 1 of argv
    set commandLine to "env MAKECODE_TERMINAL_RELAUNCHED=1 " & quoted form of executablePath
    set argumentCount to count of argv
    if argumentCount > 1 then
        repeat with index from 2 to argumentCount
            set commandLine to commandLine & " " & quoted form of (item index of argv)
        end repeat
    end if
    tell application "Terminal"
        activate
        do script commandLine
    end tell
end run
"""
    subprocess.run(
        ["/usr/bin/osascript", "-e", script, sys.executable, *sys.argv[1:]],
        check=True,
    )
    return True


if __name__ == "__main__":
    if _launch_macos_terminal_if_needed():
        raise SystemExit(0)

    if cli_module.SIMPLE_MODE:
        enable_simple_mode(
            image_handler=_paste_image_from_system_clipboard,
            image_display_handler=_display_input_images,
            paste_handler=_paste_image_from_paste_text,
        )

    startup_workdir = resolve_startup_workdir()
    _apply_workdir(startup_workdir)
    _signal_legacy_updater_ready()
    prompt_for_workdir = should_prompt_for_workdir() and not cli_module.STARTUP_LOAD_REQUESTED

    _render_startup_banner()
    _render_env_customization_hint()
    render_current_workdir()

    # 后台检查更新（仅支持自动更新的打包环境）
    if getattr(sys, 'frozen', False) and AUTO_UPDATE_SUPPORTED:
        threading.Thread(target=_background_update_check, daemon=True).start()

    # 后台初始化 tree-sitter 语言包缓存
    _start_tree_sitter_cache_init_background()

    GLOBAL_MCP_MANAGER.initialize(console=console)
    GLOBAL_MCP_MANAGER.start_background()

    history = [{"role": "system", "content": get_dynamic_system_prompt()}]

    command_handler = CommandHandler(
        console=console,
        mcp_manager=GLOBAL_MCP_MANAGER,
        skill_loader=SKILL_LOADER,
        get_system_prompt_fn=get_dynamic_system_prompt,
        conversation_store=CONVERSATION_STORE,
        auto_compact_fn=auto_compact,
        apply_workdir_fn=_apply_workdir,
        conversation_title_regenerate_fn=lambda: _regenerate_conversation_title(history),
        conversation_title_update_fn=CONVERSATION_STORE.update_title,
        token_usage_provider=lambda: (
            estimate_token_breakdown(
                history,
                tools_definition=get_current_tools_definition(),
            ),
            get_context_token_limit(),
        ),
    )

    try:
        if cli_module.SIMPLE_MODE:
            _run_simple_main(
                history,
                command_handler,
                prompt_for_workdir,
                startup_load_id=cli_module.STARTUP_LOAD_ID,
            )
        else:
            _run_textual_main(
                history,
                command_handler,
                prompt_for_workdir,
                startup_load_id=cli_module.STARTUP_LOAD_ID,
            )
    finally:
        _reset_terminal_title()
        GLOBAL_MCP_MANAGER.stop()

    if CONVERSATION_STORE.active_id:
        executable = (
            "MakeCode"
            if getattr(sys, "frozen", False)
            else f'python "{Path(__file__).resolve()}"'
        )
        print(
            _build_resume_command(
                executable,
                CONVERSATION_STORE.active_id,
                simple=cli_module.SIMPLE_MODE,
            )
        )

    if _PENDING_UPDATE_EXE_PATH is not None:
        launch_updater(_PENDING_UPDATE_EXE_PATH)
