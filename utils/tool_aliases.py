"""Code-level compatibility aliases for tool names."""

from collections.abc import Iterable

TOOL_NAME_ALIASES = {
    "Read": "FileRead",
    "ReadFile": "FileRead",
    "ReadBlock": "FileRead",
    "PatchFile": "FilePatch",
    "EditBlock": "FileEdit",
    "CreateFile": "FileCreate",
    # Claude Code tool names, so existing scripts and prompts keep working.
    "Write": "FileCreate",
    "Edit": "FileEdit",
    "MultiEdit": "FileEdit",
    "Bash": "RunTerminalCommand",
    "RunCommand": "RunTerminalCommand",
    "TerminalCommand": "RunTerminalCommand",
    "runTerminalCommand": "RunTerminalCommand",
    "RunToolCommand": "RunTerminalCommand",
    "RunContolCommand": "RunTerminalCommand",
    "RunTerminationCommand": "RunTerminalCommand",
    "RunSystemTime": "GetSystemTime",
    "Skill": "LoadSkill",
    "ReadSkill": "LoadSkill",
    "Task": "DelegateTasks",
}


def resolve_tool_name(
    tool_name: str,
    available_names: Iterable[str] | None = None,
) -> str:
    resolved = TOOL_NAME_ALIASES.get(tool_name, tool_name)
    if available_names is None:
        return resolved
    names = list(available_names)
    if resolved in names:
        return resolved
    folded = resolved.casefold()
    matches = [name for name in names if name.casefold() == folded]
    if len(matches) == 1:
        return matches[0]
    return resolved
