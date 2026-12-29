"""
控制台渲染模块：提供所有与控制台输出相关的渲染函数。
"""
import json
import re
import threading
from collections.abc import Callable
from typing import Any

from markdown_it import MarkdownIt
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.style import Style
from rich.text import Span, Text
from rich.theme import Theme

from init import STARTUP_TERMINAL_SOURCE, STARTUP_TERMINAL_TYPE
from system.tool_progress import ToolProgressText
from system.tool_render import (
    format_tool_arguments,
    format_tool_call_block,
    format_tool_result_block,
    format_tool_value,
    tool_result_status,
)
from system.tui_proxies import is_simple_mode, post_tui
from system.tui_types import TuiRegion
from utils import paths
from utils.tool_validation import format_tool_result_text


def render_current_workdir(label: str = "当前工作目录") -> None:
    workdir = escape(str(paths.workdir()))
    post_tui(TuiRegion.CONTENT, f"[bold cyan]📂 {label}: {workdir}[/bold cyan]")


def render_current_task_plan(target_console: Console) -> None:
    from utils.tasks import render_task_pane

    render_task_pane()

# 自定义主题：覆盖默认深色调，h1 金色醒目、h2-4 蓝青色系层次分明
_custom_theme = Theme({
    "markdown.block_quote": "bright_black",
    "markdown.h1": "bold yellow",
    "markdown.h2": "cyan underline",
    "markdown.h3": "deep_sky_blue1 bold",
    "markdown.h4": "steel_blue1 italic",
})

class TuiConsole(Console):
    def print(self, *objects: Any, **kwargs: Any) -> None:
        region = kwargs.pop("tui_region", TuiRegion.CONTENT)
        end = kwargs.get("end", "\n")
        if not objects:
            post_tui(region, "")
            return
        post_tui(region, active=True)
        try:
            for obj in objects:
                post_tui(region, obj)
            if end and end != "\n":
                post_tui(region, end.rstrip("\n"))
        finally:
            post_tui(region, active=False)

    def rule(self, title: str = "", **kwargs: Any) -> None:
        text = f"[bold]{title}[/bold]" if title else "─" * 24
        post_tui(TuiRegion.CONTENT, active=True)
        try:
            post_tui(TuiRegion.CONTENT, Text.from_markup(text))
        finally:
            post_tui(TuiRegion.CONTENT, active=False)

    def clear(self) -> None:
        post_tui(TuiRegion.CONTENT, "", clear=True)


console = TuiConsole(force_terminal=True, theme=_custom_theme)

# 线程锁：用于多子智能体并发输出时保护控制台，防止输出交错
console_lock = threading.Lock()

# =============================================================================
# Sub-Agent 输出控制全局变量
# =============================================================================
# 控制 Sub-Agent 是否输出到主控制台
# True  = 正常输出（默认）
# False = 静默模式，Sub-Agent 的输出不会显示在控制台（但仍会写入日志文件）
SHOW_SUB_AGENT_CONSOLE = True


def toggle_sub_agent_console() -> bool:
    """切换 Sub-Agent 控制台输出状态，返回切换后的状态值"""
    global SHOW_SUB_AGENT_CONSOLE
    SHOW_SUB_AGENT_CONSOLE = not SHOW_SUB_AGENT_CONSOLE
    return SHOW_SUB_AGENT_CONSOLE


def get_sub_agent_console():
    """获取当前 Sub-Agent 控制台输出状态"""
    return SHOW_SUB_AGENT_CONSOLE


class CopyablePanel(Panel):
    """携带原始文本的面板，供 TUI 选区复制时提取内容"""

    def __init__(self, *args: Any, copy_text: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.copy_text = copy_text


def _content_panel(body: Any, title: str, border_style: str, copy_text: str = "") -> CopyablePanel:
    return CopyablePanel(
        body,
        title=title,
        title_align="left",
        border_style=border_style,
        box=box.ROUNDED,
        padding=(0, 1),
        expand=True,
        copy_text=copy_text,
    )


def render_content_user_message(text: str) -> CopyablePanel:
    return _content_panel(
        Text(text, style="white"),
        "[bold #22c55e]You[/bold #22c55e]",
        "#22c55e",
        copy_text=text,
    )


def render_preview_user_message(text: str) -> CopyablePanel:
    return _content_panel(
        render_model_markdown(text),
        "[bold #22c55e]You[/bold #22c55e]",
        "#22c55e",
        copy_text=text,
    )


def _parse_model_markdown(text: str):
    return (
        MarkdownIt()
        .disable(["html_block", "html_inline"])
        .enable("strikethrough")
        .enable("table")
        .parse(text)
    )


def render_model_markdown(text: str) -> Markdown:
    markdown = Markdown(text)
    markdown.parsed = _parse_model_markdown(text)
    return markdown


class CopyableMarkdown(Markdown):
    """携带原始文本的 Markdown 渲染对象，供 TUI 的透明父容器累积正文"""

    def __init__(self, text: str, copy_text: str | None = None) -> None:
        super().__init__(text)
        self.copy_text = text if copy_text is None else copy_text
        self.group_stream_blocks = True
        self.parsed = _parse_model_markdown(text)


def render_copyable_markdown(text: str, copy_text: str | None = None) -> CopyableMarkdown:
    return CopyableMarkdown(text, copy_text=copy_text)


def render_content_assistant_message(text: str, identity: str = "Assistant") -> CopyablePanel:
    return _content_panel(
        render_model_markdown(text),
        f"[bold #a78bfa]{identity}[/bold #a78bfa]",
        "#a78bfa",
        copy_text=text,
    )


MAKECODE_ASCII = r"""
███╗   ███╗ █████╗ ██╗  ██╗███████╗ ██████╗ ██████╗ ██████╗ ███████╗
████╗ ████║██╔══██╗██║ ██╔╝██╔════╝██╔════╝██╔═══██╗██╔══██╗██╔════╝
██╔████╔██║███████║█████╔╝ █████╗  ██║     ██║   ██║██║  ██║█████╗
██║╚██╔╝██║██╔══██║██╔═██╗ ██╔══╝  ██║     ██║   ██║██║  ██║██╔══╝
██║ ╚═╝ ██║██║  ██║██║  ██╗███████╗╚██████╗╚██████╔╝██████╔╝███████╗
╚═╝     ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝ ╚═════╝ ╚═════╝ ╚═════╝ ╚══════╝
"""

MAKECODE_ASCII_FALLBACK = r"""
#     #    ###    #   #   #####    ####    ####   ####    #####
##   ##   #   #   #  #    #       #       #    #  #   #   #
# # # #   #####   ###     ####    #       #    #  #   #   ####
#  #  #   #   #   #  #    #       #       #    #  #   #   #
#     #   #   #   #   #   #####    ####    ####   ####    #####
"""


def _stringify_output(output: Any) -> str:
    """将输出转换为字符串，如果是可序列化的对象则格式化为 JSON"""
    if isinstance(output, str):
        return output
    return json.dumps(output, ensure_ascii=False, indent=2)


_TERMINAL_CONTROL_TRANSLATION = dict.fromkeys(
    code for code in (*range(0x20), *range(0x7F, 0xA0)) if code not in {0x09, 0x0A}
)


def _terminal_output_text(value: Any, style: str = "") -> Text:
    terminal_text = str(value).replace("\r\n", "\n")
    terminal_text = re.sub(
        r"\r(?=(?:\x1b\[[0-?]*[ -/]*[@-~])*\n)",
        "",
        terminal_text,
    ).replace("\r", "\n")
    decoded = Text.from_ansi(terminal_text, style=style)
    # OSC 超链接元数据也可能包含控制码，只保留颜色和文字样式。
    decoded.spans = [
        Span(span.start, span.end, span.style.update_link(None))
        if isinstance(span.style, Style) and span.style.link else span
        for span in decoded.spans
    ]
    plain = decoded.plain
    cleaned_plain = plain.translate(_TERMINAL_CONTROL_TRANSLATION)
    if cleaned_plain == plain:
        return decoded

    # 删除控制字符时同步移动样式区间，避免颜色错位。
    offsets = [0]
    for character in plain:
        offsets.append(
            offsets[-1] + (0 if ord(character) in _TERMINAL_CONTROL_TRANSLATION else 1)
        )
    decoded.spans = [
        Span(offsets[span.start], offsets[span.end], span.style)
        for span in decoded.spans
        if offsets[span.start] < offsets[span.end]
    ]
    decoded.plain = cleaned_plain
    return decoded


def _extract_message_text(msg: dict) -> str:
    """从消息字典中提取文本内容"""
    metadata = msg.get("message_metadata")
    display_content = metadata.get("display_content") if isinstance(metadata, dict) else None
    content = display_content if isinstance(display_content, str) else msg.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    chunks = [
        part["text"] for part in content if isinstance(part, dict) and part.get("text")
    ]
    return "\n\n".join(chunks).strip()


def _message_tool_calls(message: dict) -> list[dict[str, Any]]:
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        return [tool_call for tool_call in tool_calls if isinstance(tool_call, dict)]
    return [
        {
            "id": block.get("id", ""),
            "name": block.get("name", ""),
            "arguments": block.get("arguments", block.get("input", {})),
        }
        for block in message.get("content_blocks") or []
        if isinstance(block, dict) and block.get("type") == "tool_call"
    ]


def _tool_call_parts(tool_call: dict) -> tuple[str, str, Any]:
    function = tool_call.get("function")
    if isinstance(function, dict):
        return (
            str(tool_call.get("id") or ""),
            str(function.get("name") or tool_call.get("name") or ""),
            function.get("arguments", tool_call.get("arguments", "")),
        )
    return (
        str(tool_call.get("id") or tool_call.get("call_id") or ""),
        str(tool_call.get("name") or ""),
        tool_call.get("arguments", ""),
    )


def _tool_results_after(messages: list[dict], assistant_index: int) -> dict[str, dict]:
    results = {}
    for message in messages[assistant_index + 1:]:
        role = message.get("role")
        if role not in {"tool", "function"} and message.get("type") != "function_call_output":
            break
        call_id = str(message.get("tool_call_id") or message.get("call_id") or "")
        if call_id:
            results[call_id] = message
    return results


def _render_tool_round(messages: list[dict], assistant_index: int) -> None:
    tool_calls = _message_tool_calls(messages[assistant_index])
    if not tool_calls:
        return
    results = _tool_results_after(messages, assistant_index)
    for tool_call in tool_calls:
        call_id, tool_name, arguments = _tool_call_parts(tool_call)
        post_tui(
            TuiRegion.CONTENT,
            collapsible_title=f"🛠️ Tool: {tool_name}",
            collapsible_open=True,
            collapsible_kind="tools",
        )
        post_tui(
            TuiRegion.CONTENT,
            render_tool_call_block(tool_name, arguments, tool_call_id=call_id),
        )
        result_message = results.get(call_id)
        result = None
        is_error = False
        if result_message is not None:
            result = result_message.get("content", result_message.get("output"))
            is_error = result_message.get("is_error") is True
        display_result = format_tool_result_text(result)
        post_tui(
            TuiRegion.CONTENT,
            render_tool_result_block(
                display_result,
                status=tool_result_status(
                    is_error=is_error,
                    output=display_result,
                )
                if result_message is not None
                else "incomplete",
            ),
        )
        post_tui(
            TuiRegion.CONTENT,
            collapsible_title=f"🛠️ Tool: {tool_name}",
            collapsible_close=True,
            collapsible_kind="tools",
        )


def _render_agent_response_message(
        text: str,
        identity: str = "Assistant",
        response_time: float | None = None,
        tui_region: TuiRegion = TuiRegion.CONTENT,
):
    """渲染 Agent 的消息"""
    if not text:
        return

    console.print(render_content_assistant_message(text, identity), tui_region=tui_region)


def render_tool_call_block(
        name: str,
        arguments: Any,
        tool_call_id: str = "",
) -> Text:
    return Text(
        format_tool_call_block(name, arguments, tool_call_id=tool_call_id),
        style="white",
    )


def render_tool_result_block(
        output: Any,
        status: str = "",
        error: str = "",
) -> Text:
    return _terminal_output_text(
        format_tool_result_block(output, status=status, error=error),
        style="white",
    )


_TOOL_PROGRESS_TAIL_LINES = 8
_TOOL_PROGRESS_TAIL_CHARS = 2000


def render_tool_progress_tail(text: str, delta_text: str) -> ToolProgressText:
    """Build the live tool-output tail payload for TUI rendering and simple streaming."""
    lines = text.splitlines()
    tail = "\n".join(lines[-_TOOL_PROGRESS_TAIL_LINES:])[-_TOOL_PROGRESS_TAIL_CHARS:]
    decoded = _terminal_output_text(tail, style="dim")
    delta = _terminal_output_text(delta_text).plain
    return ToolProgressText(
        decoded.plain,
        delta=delta,
        spans=decoded.spans,
        style=decoded.style,
    )


def _render_tool_call(
        name: str,
        arguments: Any,
        tui_region: TuiRegion,
        identity: str = "🧠 Orchestrator",
):
    """渲染工具调用"""
    body = Text(format_tool_arguments(arguments), style="white")

    console.print(
        Panel(
            body,
            title=f"[bold cyan]🛠️ Action: {name} <- {identity} [/bold cyan]",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(1, 2),
            expand=True,
        ),
        tui_region=tui_region,
    )


def _render_tool_output(
        name: str,
        output: Any,
        tui_region: TuiRegion,
        identity: str = "🧠 Orchestrator",
):
    """渲染工具输出"""
    text = _stringify_output(output).strip()
    body = _terminal_output_text(format_tool_value(text), style="white")

    console.print(
        Panel(
            body,
            title=f"[bold green]✅ Result: {name} <- {identity} [/bold green]",
            border_style="green",
            box=box.ROUNDED,
            padding=(1, 2),
            expand=True,
        ),
        tui_region=tui_region,
    )


def _render_user_message(text: str):
    """渲染用户消息"""
    if not text:
        return
    console.print(render_content_user_message(text), tui_region=TuiRegion.CONTENT)


def _render_history(messages: list):
    """渲染历史消息"""
    for index, msg in enumerate(messages):
        role = msg.get("role")
        if role == "system":
            continue
        if role == "user":
            _render_user_message(_extract_message_text(msg))
        elif role == "assistant":
            content = _extract_message_text(msg)
            if content:
                _render_agent_response_message(content)
            if _message_tool_calls(msg):
                _render_tool_round(messages, index)


def format_runtime_info(tokens: int | None = None, threshold: int = 80000) -> str:
    from system.models import get_current_model_config
    from utils.plan_mode import is_plan_mode

    mode_text = "📋 Plan" if is_plan_mode() else "🎬 Act"
    current_model = get_current_model_config()
    if current_model:
        domain_parts = current_model.get_display_name().split(".")
        status_domain = ".".join(domain_parts[-3:])
        model_text = (
            f"{current_model.model_id} ({status_domain})"
            f" · {current_model.message_format}"
            f" · {current_model.reasoning_effort}"
        )
    else:
        model_text = "未选择"
    return f"{mode_text} | 🤖 Model: {model_text}"


def _render_runtime_info(tokens: int | None = None, threshold: int = 80000) -> None:
    post_tui(TuiRegion.RUNTIME_INFO, format_runtime_info(tokens, threshold))


def _render_token_usage(
        messages: list,
        tools_definition: Any = None,
        threshold: int = 80000,
        estimate_tokens_fn: Callable[..., int] | None = None,
):
    """
    渲染 token 使用情况。
    注意：此函数需要外部提供 estimate_tokens 函数，以避免循环导入。
    如果未提供 estimate_tokens_fn，则无法显示 token 使用情况。
    """
    if estimate_tokens_fn is None:
        # 如果没有提供 estimate_tokens_fn，则无法显示 token 使用情况。
        return

    return


def _render_startup_banner():
    """渲染启动横幅"""
    STARTUP_TERMINAL_LABEL = STARTUP_TERMINAL_TYPE or "unavailable"
    subtitle = f"Terminal Environment: [bold]{STARTUP_TERMINAL_LABEL}[/bold] (source={STARTUP_TERMINAL_SOURCE})"
    logo = MAKECODE_ASCII
    if is_simple_mode():
        from system import simple_terminal

        if simple_terminal.ascii_ui():
            logo = MAKECODE_ASCII_FALLBACK
    console.print(
        Panel(
            Text(logo.strip("\n"), style="bold bright_blue"),
            title="[bold white]MakeCode CLI[/bold white]",
            border_style="bright_blue",
            box=box.DOUBLE_EDGE,
            subtitle=subtitle,
            subtitle_align="center",
            padding=(1, 4),
            expand=True,
        ),
        tui_region=TuiRegion.CONTENT,
    )


def _render_env_customization_hint():
    """渲染模型配置提示"""
    hint_text = (
        "💡 模型配置已迁移到 MakeCode 配置面板：\n"
        "使用 /models 添加、删除、标记常用或切换当前模型。"
    )
    console.print(
        Panel(
            Text(hint_text, style="bold yellow"),
            title="[bold yellow]模型配置提示[/bold yellow]",
            border_style="yellow",
            box=box.ROUNDED,
            padding=(1, 2),
            expand=True,
        ),
        tui_region=TuiRegion.CONTENT,
    )
