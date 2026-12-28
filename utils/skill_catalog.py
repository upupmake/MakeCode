import json
import uuid
from collections.abc import Callable
from pathlib import Path

import frontmatter

from utils import paths


def is_model_invocation_disabled(meta: dict) -> bool:
    value = meta.get("disable-model-invocation")
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value == 1
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "on", "1"}
    return False


def skill_directories(*, create: bool = True) -> list[Path]:
    override = paths.skills_dirs_override()
    if override is not None:
        return list(dict.fromkeys(override))
    directories = [
        paths.install_skills_dir(create=create),
        paths.workspace_skills_dir(create=create),
        paths.workspace_legacy_skills_dir(),
    ]
    return list(dict.fromkeys(directories))


def discover_skills(
    directories: list[Path] | None = None,
    on_parse_error: Callable[[Path, Exception], None] | None = None,
) -> dict[str, dict]:
    skills = {}
    source_directories = directories if directories is not None else skill_directories()
    for skills_dir in source_directories:
        if not skills_dir.exists():
            continue
        for skill_file in sorted(skills_dir.rglob("SKILL.md")):
            text = skill_file.read_text(encoding="utf-8")
            try:
                post = frontmatter.loads(text)
                metadata = post.metadata
                body = post.content
            except Exception as exc:
                if on_parse_error is not None:
                    on_parse_error(skill_file, exc)
                continue
            name = metadata.get("name")
            description = metadata.get("description")
            if not isinstance(name, str) or not name.strip():
                continue
            if not isinstance(description, str) or not description.strip():
                continue
            if name.strip() in skills:
                continue
            skills[name.strip()] = {
                "meta": metadata,
                "body": body,
                "path": str(skill_file),
                "root": str(skills_dir),
            }
    return skills


def read_disabled_skill_names(config_file: Path | None = None) -> set[str]:
    path = config_file or paths.workspace_disabled_skills_file()
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or any(not isinstance(name, str) for name in data):
        raise ValueError("disabled Skills 配置必须是字符串数组")
    return {name.strip() for name in data if name.strip()}


def write_disabled_skill_names(names: set[str], config_file: Path | None = None) -> None:
    path = config_file or paths.workspace_disabled_skills_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(sorted(names), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)
