import json
from pathlib import Path

from pydantic import Field
from rich.markup import escape

from system.tui_proxies import post_tui
from system.tui_types import TuiRegion
from utils import paths
from utils.skill_catalog import (
    discover_skills,
    is_model_invocation_disabled,
    read_disabled_skill_names,
    skill_directories,
    write_disabled_skill_names,
)
from utils.tool_validation import ToolArgumentsModel, build_tool_definitions


def _skills_dirs() -> list[Path]:
    return skill_directories()


def print_formatted_text(value):
    post_tui(TuiRegion.STATUS, str(value))

DEFAULT_SKILLS_PROMPT_ENABLED = True


def _skill_top_level_entries(skill_dir: Path) -> tuple[list[str], list[str]]:
    try:
        entries = list(skill_dir.iterdir())
    except OSError:
        return [], []
    directories: list[str] = []
    files: list[str] = []
    for entry in entries:
        if entry.name in {"SKILL.md", ".DS_Store"}:
            continue
        try:
            if entry.is_dir():
                directories.append(f"{entry.name}/")
            elif entry.is_file():
                files.append(entry.name)
        except OSError:
            continue
    return (
        sorted(directories, key=str.casefold),
        sorted(files, key=str.casefold),
    )


def _skill_directory_layout(skill_dir: Path) -> str:
    directories, files = _skill_top_level_entries(skill_dir)
    if not directories and not files:
        return ""
    lines = ["> Top-level entries in this skill directory (one level only, not expanded):"]
    if directories:
        lines.append("> - Directories: " + ", ".join(f"`{name}`" for name in directories))
    if files:
        lines.append("> - Files: " + ", ".join(f"`{name}`" for name in files))
    return "\n".join(lines) + "\n"


def get_skill_system_note(skill_dir: str, meta_json: str) -> str:
    """Generate the system note for skill loading, providing workspace context."""
    layout = _skill_directory_layout(Path(skill_dir))
    return (
        f"> **[SYSTEM NOTE]**\n"
        f"> The absolute workspace path for this skill is: `{skill_dir}`\n"
        f"> Whenever you need to execute commands, read files, or access any directories (e.g., `scripts/`, `example/`, `output/`) mentioned in this skill document, "
        f"you MUST resolve them relative to this absolute path (e.g., `{skill_dir}/<relative_path>`).\n"
        f"{layout}\n"
        f"**Skill Metadata:**\n```json\n{meta_json}\n```\n\n"
    )


class LoadSkill(ToolArgumentsModel):
    """
    Load a specialized skill module by name to get its full instructions and context.

    WHEN TO USE:
    - When a task requires domain-specific knowledge or methodology
    - When the system prompt lists available skills relevant to the current task

    WORKFLOW:
    1. Check system prompt's "Skills Catalog" section for available skills
    2. Call LoadSkill with the exact skill name
    3. Follow the returned instructions to complete the task

    RETURNS: Full skill content including instructions, metadata, and file paths.
    """

    name: str = Field(
        ...,
        description="Exact skill name (case-sensitive). Available skills are listed in the system prompt under 'Skills Catalog'.",
    )


class SkillInvocationError(ValueError):
    """Raised when an explicit user invocation cannot load the requested skill."""


class SkillLoader:
    def __init__(
        self,
        skills_dir: Path | None = None,
        disabled_skills_file: Path | None = None,
    ):
        self.skills_dirs = [skills_dir] if skills_dir else _skills_dirs()
        if disabled_skills_file is not None:
            self.disabled_skills_file = disabled_skills_file
        elif skills_dir is not None:
            self.disabled_skills_file = skills_dir / "disabled_skills.json"
        else:
            self.disabled_skills_file = paths.workspace_disabled_skills_file()
        self.all_skills: dict[str, dict] = {}
        self.skills: dict[str, dict] = {}
        self.disabled_skill_names: set[str] = set()
        self.is_enabled = DEFAULT_SKILLS_PROMPT_ENABLED
        self._load_all()

    def refresh_workspace(self) -> None:
        self.skills_dirs = _skills_dirs()
        self.disabled_skills_file = paths.workspace_disabled_skills_file()
        self._load_all()

    def toggle(self) -> str:
        self.is_enabled = not self.is_enabled
        return "skills已加载" if self.is_enabled else "skills已关闭"

    def _load_all(self):
        def report_parse_error(skill_file: Path, exc: Exception) -> None:
            print_formatted_text(
                f"[yellow]Warning: Failed to parse frontmatter in {escape(str(skill_file))}: "
                f"{escape(str(exc))}[/yellow]"
            )

        self.all_skills = discover_skills(self.skills_dirs, report_parse_error)
        try:
            self.disabled_skill_names = read_disabled_skill_names(self.disabled_skills_file)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            self.disabled_skill_names = set()
            print_formatted_text(
                f"[yellow]Warning: Failed to read disabled Skills config "
                f"{escape(str(self.disabled_skills_file))}: {escape(str(exc))}[/yellow]"
            )
        self.skills = {
            name: skill
            for name, skill in self.all_skills.items()
            if name not in self.disabled_skill_names
        }

    def get_skill_entries(self) -> list[dict]:
        self._load_all()
        return [
            {
                "name": name,
                "description": str(skill["meta"]["description"]).strip(),
                "enabled": name not in self.disabled_skill_names,
                "path": skill["path"],
            }
            for name, skill in self.all_skills.items()
        ]

    def set_skill_enabled(self, name: str, enabled: bool) -> None:
        self.apply_skill_enabled_states({name: enabled})

    def apply_skill_enabled_states(self, states: dict[str, bool]) -> None:
        self._load_all()
        unknown_names = set(states) - set(self.all_skills)
        if unknown_names:
            raise ValueError(f"Unknown skill '{sorted(unknown_names)[0]}'")
        disabled_names = set(self.disabled_skill_names)
        for name, enabled in states.items():
            if enabled:
                disabled_names.discard(name)
            else:
                disabled_names.add(name)
        if disabled_names == self.disabled_skill_names:
            return
        write_disabled_skill_names(disabled_names, self.disabled_skills_file)
        self._load_all()

    def get_descriptions(self) -> str:
        """Short descriptions for model-facing catalog injection."""
        self._load_all()
        skills = self._model_invocable_skills()
        if not skills:
            return "(no skills available)"

        grouped: dict[str, list[tuple[str, dict]]] = {}
        for name, skill in skills.items():
            root = skill.get("root")
            root_path = (
                Path(root).absolute()
                if isinstance(root, str) and root
                else Path(skill["path"]).parent.absolute()
            )
            grouped.setdefault(root_path.as_posix(), []).append((name, skill))

        lines: list[str] = []
        index = 0
        for root, entries in grouped.items():
            if lines:
                lines.append("")
            lines.append(f"Directory `{root}`:")
            for name, skill in entries:
                index += 1
                meta = skill["meta"]
                desc = str(meta.get("description", "No description provided.")).strip()
                desc = desc.replace("\n", " ").replace("\r", "")
                tags = meta.get("tags", "")
                tags_text = ""
                if isinstance(tags, list):
                    tags_text = ", ".join(str(tag).strip() for tag in tags if str(tag).strip())
                elif tags:
                    tags_text = str(tags).strip()

                line = f"{index}. **{name}**"
                if tags_text:
                    line += f" [{tags_text}]"
                line += f"\n   - Description: {desc}"
                lines.append(line)
        return "\n".join(lines)

    def _model_invocable_skills(self) -> dict[str, dict]:
        return {
            name: skill
            for name, skill in self.skills.items()
            if not is_model_invocation_disabled(skill["meta"])
        }

    def get_slash_commands(self, reserved_commands: set[str] | None = None) -> dict[str, str]:
        """Return enabled Skills that can be addressed as slash commands."""
        reserved = reserved_commands or set()
        return {
            f"/{name}": str(skill["meta"]["description"]).strip().replace("\n", " ").replace("\r", "")
            for name, skill in self.skills.items()
            if name
            and all(char.isprintable() and char != "/" and not char.isspace() for char in name)
            and f"/{name}" not in reserved
        }

    def expand_slash_command(
        self,
        query: str,
        reserved_commands: set[str] | None = None,
    ) -> str | None:
        """Expand an enabled Skill slash command and keep only its argument text."""
        skill_commands = self.get_slash_commands(reserved_commands)
        command = next(
            (
                candidate
                for candidate in sorted(skill_commands, key=len, reverse=True)
                if query == candidate
                or (query.startswith(candidate) and query[len(candidate)].isspace())
            ),
            None,
        )
        if command is None:
            return None
        skill_name = command.removeprefix("/")
        skill = self.skills[skill_name]
        rendered = self._render_skill_content(skill_name, skill)
        argument = query[len(command):].strip()
        if not argument:
            return rendered
        return f"{rendered}\n\nUser: {argument}"

    def render_user_invocation(self, name: str) -> str:
        """Render an enabled Skill for an explicit user or upstream invocation."""
        skill = self.skills.get(name)
        if skill is None:
            available = ", ".join(sorted(self.skills)) or "(none)"
            raise SkillInvocationError(
                f"Unknown or disabled skill '{name}'. "
                f"Available enabled skills: {available}"
            )
        return self._render_skill_content(name, skill)

    def render_prompt_block(self) -> str:
        """Render a system-prompt block describing currently available skills."""
        if not self.is_enabled:
            return (
                "\n\n# Skills Catalog Status\n"
                "- Status: OFF\n"
                "- Skills catalog injection into the system prompt is currently disabled.\n"
                "- You may still use `LoadSkill` if the exact skill name is already known from prior context."
            )

        self._load_all()
        skills_paths = "\n".join(
            f"  - `{skills_dir.absolute().as_posix()}`" for skills_dir in self.skills_dirs
        )
        override_dirs = paths.skills_dirs_override()
        if override_dirs is not None:
            if not override_dirs:
                return (
                    "\n\n# Skills Catalog Status\n"
                    "- Status: ON\n"
                    "- Skills scanning is disabled: MAKECODE_SKILLS_DIRS is empty.\n"
                )
            default_path_line = ""
            installation_hint = (
                "- Skill discovery is restricted to the explicit MAKECODE_SKILLS_DIRS list above; "
                "install skills into one of those directories.\n"
                "- To install one skill, move the complete directory containing its `SKILL.md`; for a skill group, "
                "move the complete collection directory, according to the user's requested scope.\n"
            )
        else:
            default_install_path = paths.install_skills_dir().absolute().as_posix()
            default_path_line = (
                f"- Default installation directory for user skills: `{default_install_path}`\n"
            )
            installation_hint = (
                "- Unless the user explicitly requests a workspace-local installation, use the software-level default directory above. "
                "Use the workspace `.makecode/skills/` directory only when explicitly requested by the user.\n"
                "- To install one skill, move the complete directory containing its `SKILL.md`; for a skill group, "
                "move the complete collection directory, according to the user's requested scope.\n"
            )
        if not self._model_invocable_skills():
            return (
                "\n\n# Skills Catalog Status\n"
                "- Status: ON\n"
                f"- Source directories (highest priority first):\n{skills_paths}\n"
                f"{default_path_line}"
                f"{installation_hint}"
                "- No skills are currently available in this workspace."
            )

        return (
            "\n\n# Skills Catalog Status\n"
            "- Status: ON\n"
            f"- Source directories (highest priority first):\n{skills_paths}\n"
            f"{default_path_line}"
            f"{installation_hint}"
            "- The following skills are preloaded into context. When relevant, call `LoadSkill` directly using the exact skill name below.\n\n"
            "- Skill content, directory location, and relative resource paths are authoritative in the `LoadSkill` result; do not infer a skill directory path from its name.\n\n"
            "## Available Skills\n"
            f"{self.get_descriptions()}"
        )

    def get_content(self, name: str) -> str:
        """Return the full skill body for model invocation."""
        self._load_all()
        skill = self.skills.get(name)
        if not skill:
            return (
                f"Error: Unknown or disabled skill '{name}'. "
                f"Available enabled skills: {', '.join(self.skills.keys())}"
            )
        if is_model_invocation_disabled(skill["meta"]):
            return (
                f"Error: Skill '{name}' is user-invocable only and cannot be loaded by the model. "
                f"Ask the user to run '/{name} <query>' instead."
            )
        return self._render_skill_content(name, skill)

    @staticmethod
    def _render_skill_content(name: str, skill: dict) -> str:
        skill_dir = Path(skill["path"]).parent.absolute().as_posix()
        meta_json = json.dumps(skill["meta"], ensure_ascii=False, indent=2)
        system_note = get_skill_system_note(skill_dir, meta_json)
        return f'<skill name="{name}">\n{system_note}{skill["body"]}\n</skill>'


SKILL_LOADER = SkillLoader()

TOOLS, SKILL_TOOL_MODELS = build_tool_definitions(LoadSkill)

SKILL_NAMESPACE = {
    "type": "namespace",
    "name": "Skills",
    "description": (
        "Tool for loading specialized skill modules by exact name. "
        "Available skills are injected into the system prompt when the skills catalog toggle is on. "
        "Only load a skill when it is relevant to the user's request."
    ),
    "tools": TOOLS,
}

SKILL_TOOLS = [
    SKILL_NAMESPACE,
]

SKILL_TOOLS_HANDLERS = {
    "LoadSkill": SKILL_LOADER.get_content,
}
