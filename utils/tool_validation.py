import copy
import json
from collections.abc import Mapping
from typing import Any

from openai import pydantic_function_tool
from openai.types.chat import ChatCompletionFunctionToolParam
from pydantic import BaseModel, ConfigDict, ValidationError

from utils.vision import image_placeholder_text


class ToolArgumentsModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolArgumentValidationError(ValueError):
    def __init__(self, tool_name: str, message: str):
        self.tool_name = tool_name
        super().__init__(message)


# HITL declines return this prefix instead of raising, so classification must recognise it.
TOOL_DENIAL_MARKER = "User Denied Execution."


def is_tool_error_output(output: Any) -> bool:
    """Classify a tool handler's return value for ``is_error`` reporting.

    Handlers signal failure without raising in three ways: an ``Error:`` prefixed string, the
    HITL denial string, or an error-shaped mapping. Exceptions are flagged by the callers.
    """
    if isinstance(output, str):
        return output.startswith(("Error:", TOOL_DENIAL_MARKER))
    if isinstance(output, Mapping):
        return output.get("status") == "error" or "error" in output
    return False


def format_tool_content(output: Any) -> str:
    if output is None:
        return ""
    return str(output) if isinstance(output, str) else json.dumps(output, ensure_ascii=False)


def is_tool_result_content_blocks(value: Any) -> bool:
    """Whether a tool result carries native text/image content blocks."""
    if not isinstance(value, list) or not value:
        return False
    has_image = False
    for block in value:
        if not isinstance(block, dict):
            return False
        block_type = block.get("type")
        if block_type == "image":
            has_image = True
        elif block_type != "text":
            return False
    return has_image


def format_tool_result_text(output: Any) -> str:
    """Render a tool result for display/events while keeping structured blocks intact."""
    if not is_tool_result_content_blocks(output):
        return format_tool_content(output)
    parts = []
    for block in output:
        if block.get("type") == "text":
            text = block.get("text", "")
            if isinstance(text, str) and text:
                parts.append(text)
        elif block.get("type") == "image":
            parts.append(image_placeholder_text(block))
    return "\n".join(parts)


def normalize_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project complete tool-result pairs without changing live execution history."""
    normalized: list[dict[str, Any]] = []
    pending: dict[str, dict[str, Any]] = {}
    for message in messages:
        role = message.get("role")
        if role != "tool":
            normalized.extend(pending.values())
            pending = {}

        if role == "assistant":
            raw_tool_calls = message.get("tool_calls")
            if not isinstance(raw_tool_calls, list) or not raw_tool_calls:
                content_blocks = message.get("content_blocks")
                raw_tool_calls = [
                    block
                    for block in content_blocks
                    if isinstance(block, dict) and block.get("type") == "tool_call"
                ] if isinstance(content_blocks, list) else []
            for tool_call in raw_tool_calls:
                if not isinstance(tool_call, dict):
                    continue
                call_id = tool_call.get("id") or tool_call.get("call_id")
                if not call_id:
                    continue
                function = tool_call.get("function")
                if not isinstance(function, dict):
                    function = {}
                pending[call_id] = {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_call.get("name") or function.get("name", ""),
                    "content": "",
                }
        elif role == "tool":
            pending.pop(message.get("tool_call_id") or "", None)
            content = message.get("content")
            if is_tool_result_content_blocks(content):
                content = copy.deepcopy(content)
            else:
                content = format_tool_content(content)
            message = {**message, "content": content}
        normalized.append(message)

    normalized.extend(pending.values())
    return normalized


def _format_location(location: tuple[Any, ...]) -> str:
    if not location:
        return "$"

    result = ""
    for item in location:
        if isinstance(item, int):
            result += f"[{item}]"
        elif result:
            result += f".{item}"
        else:
            result = str(item)
    return result


def _format_validation_error(
        tool_name: str,
        model: type[ToolArgumentsModel],
        errors: list[Any],
) -> str:
    lines = [f"Error: Invalid arguments for {tool_name}."]
    for error in errors:
        location = _format_location(tuple(error.get("loc", ())))
        message = str(error.get("msg", "Invalid value"))
        error_type = error.get("type", "validation_error")
        input_value = "<missing>" if error_type == "missing" else repr(error.get("input"))
        lines.append(
            f"- {location}: {message} [{error_type}]\n"
            f"  Input value: {input_value}"
        )

    expected_fields = tuple(model.model_fields)
    if expected_fields:
        lines.append(f"Expected fields: {', '.join(expected_fields)}.")
    return "\n".join(lines)


def parse_tool_arguments(tool_name: str, raw_arguments: Any) -> dict[str, Any]:
    if isinstance(raw_arguments, Mapping):
        return dict(raw_arguments)

    if raw_arguments is None:
        return {}

    if isinstance(raw_arguments, str):
        payload = raw_arguments.strip()
        if not payload:
            return {}
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as exc:
            json_error_message = exc.msg
        else:
            if isinstance(parsed, dict):
                return parsed
            raise ToolArgumentValidationError(
                tool_name,
                f"Error: Invalid arguments for {tool_name}.\n"
                f"- $: Arguments must be a JSON object, got {type(parsed).__name__} [object_required]\n"
                f"  Input value: {parsed!r}",
            )
        raise ToolArgumentValidationError(
            tool_name,
            f"Error: Invalid arguments for {tool_name}.\n"
            f"- $: Invalid JSON: {json_error_message} [json_invalid]\n"
            f"  Input value: {raw_arguments!r}",
        )

    raise ToolArgumentValidationError(
        tool_name,
        f"Error: Invalid arguments for {tool_name}.\n"
        f"- $: Arguments must be a JSON object, got {type(raw_arguments).__name__} [object_required]\n"
        f"  Input value: {raw_arguments!r}",
    )


def validate_builtin_tool_arguments(
        tool_name: str,
        raw_arguments: Any,
        model: type[ToolArgumentsModel],
) -> dict[str, Any]:
    arguments = parse_tool_arguments(tool_name, raw_arguments)
    try:
        validated = model.model_validate(arguments)
    except ValidationError as exc:
        validation_message = _format_validation_error(tool_name, model, exc.errors())
    else:
        return validated.model_dump(mode="python")
    raise ToolArgumentValidationError(tool_name, validation_message)


def build_tool_model_registry(
        *models: type[ToolArgumentsModel],
) -> dict[str, type[ToolArgumentsModel]]:
    registry: dict[str, type[ToolArgumentsModel]] = {}
    for model in models:
        if not isinstance(model, type) or not issubclass(model, ToolArgumentsModel):
            raise TypeError(f"Tool model must inherit ToolArgumentsModel: {model!r}")
        tool_name = model.__name__
        if tool_name in registry:
            raise ValueError(f"Duplicate built-in tool model: {tool_name}")
        registry[tool_name] = model
    return registry


def build_tool_definitions(
        *models: type[ToolArgumentsModel],
) -> tuple[list[ChatCompletionFunctionToolParam], dict[str, type[ToolArgumentsModel]]]:
    registry = build_tool_model_registry(*models)
    tools = []
    for model in models:
        tool = pydantic_function_tool(model)
        # SDK 的 strict 模式强制所有字段必填。允许省略顶层参数时保留模型的必填列表。
        required = [name for name, field in model.model_fields.items() if field.is_required()]
        if len(required) < len(model.model_fields):
            tool["function"]["strict"] = False
            tool["function"]["parameters"]["required"] = required
        tools.append(tool)
    return tools, registry


def merge_tool_model_registries(
        *registries: Mapping[str, type[ToolArgumentsModel]],
) -> dict[str, type[ToolArgumentsModel]]:
    merged: dict[str, type[ToolArgumentsModel]] = {}
    for registry in registries:
        for tool_name, model in registry.items():
            if tool_name in merged:
                raise ValueError(f"Duplicate built-in tool model: {tool_name}")
            if not isinstance(model, type) or not issubclass(model, ToolArgumentsModel):
                raise TypeError(f"Tool model must inherit ToolArgumentsModel: {model!r}")
            merged[tool_name] = model
    return merged
